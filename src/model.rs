//! Loading of glTF / GLB scenes: meshes, node hierarchy, PBR materials and textures.

use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{atomic::AtomicU8, Arc},
};

use glam::{Mat4, Quat, Vec3};
use wgpu::util::DeviceExt;

use crate::texture::{self, MipmapGenerator};

type Error = Box<dyn std::error::Error>;

/// Primitives available in the editor's context menu.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum PrimitiveKind {
    Plane,
    Cube,
    Sphere,
    Cylinder,
    Cone,
}

/// Resource type needed to rebuild an object when opening a scene or duplicating it.
#[derive(Clone, Debug)]
pub enum SceneSource {
    Gltf(PathBuf),
    Primitive(PrimitiveKind),
    Ground,
    Sphere,
    Empty,
}

impl PrimitiveKind {
    pub fn label(self) -> &'static str {
        match self {
            Self::Plane => "Plane",
            Self::Cube => "Cube",
            Self::Sphere => "Sphere",
            Self::Cylinder => "Cylinder",
            Self::Cone => "Cone",
        }
    }
}

// ------------------------------------------------------------------ vertices

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
pub struct Vertex {
    position: [f32; 3],
    normal: [f32; 3],
    uv: [f32; 2],
}

impl Vertex {
    const ATTRIBS: [wgpu::VertexAttribute; 3] =
        wgpu::vertex_attr_array![0 => Float32x3, 1 => Float32x3, 2 => Float32x2];

    pub fn layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Vertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &Self::ATTRIBS,
        }
    }
}

/// Per-instance data for GPU instancing: the object's model (world) matrix.
/// The normal matrix is derived in the shader (`vs_instanced`), so it is not uploaded.
#[repr(C)]
#[derive(Clone, Copy, Default, bytemuck::Pod, bytemuck::Zeroable)]
pub struct InstanceRaw {
    pub model: [[f32; 4]; 4],
}

impl InstanceRaw {
    const ATTRIBS: [wgpu::VertexAttribute; 4] =
        wgpu::vertex_attr_array![3 => Float32x4, 4 => Float32x4, 5 => Float32x4, 6 => Float32x4];

    pub fn layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<InstanceRaw>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Instance,
            attributes: &Self::ATTRIBS,
        }
    }
}

// ------------------------------------------------------------------ uniforms

/// Everything in vec4 to avoid alignment problems. 240 bytes.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MaterialUniform {
    base_color: [f32; 4],
    emissive: [f32; 4],
    /// KHR_materials_specular: factor, RGB color and padding.
    specular: [f32; 4],
    /// x = transmission, y = IOR (KHR_materials_transmission / KHR_materials_ior).
    surface: [f32; 4],
    /// metallic, roughness, normal scale, alpha cutoff
    params: [f32; 4],
    /// alpha mode (0 opaque, 1 mask, 2 blend), occlusion strength
    flags: [f32; 4],
    /// KHR_texture_transform per texture: offset.xy + scale.xy; cos(rotation), sin(rotation).
    base_uv: [f32; 4],
    base_uv_rot: [f32; 4],
    mr_uv: [f32; 4],
    mr_uv_rot: [f32; 4],
    normal_uv: [f32; 4],
    normal_uv_rot: [f32; 4],
    occlusion_uv: [f32; 4],
    occlusion_uv_rot: [f32; 4],
    emissive_uv: [f32; 4],
    emissive_uv_rot: [f32; 4],
}

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ObjectUniform {
    model: [[f32; 4]; 4],
    /// Inverse-transpose of the model: the correct matrix for transforming normals.
    normal_matrix: [[f32; 4]; 4],
}

// ------------------------------------------------------------------ layouts

fn texture_entry(binding: u32) -> wgpu::BindGroupLayoutEntry {
    wgpu::BindGroupLayoutEntry {
        binding,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Texture {
            sample_type: wgpu::TextureSampleType::Float { filterable: true },
            view_dimension: wgpu::TextureViewDimension::D2,
            multisampled: false,
        },
        count: None,
    }
}

/// group(1): material uniform + 5 textures + sampler.
pub fn material_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    let mut entries = vec![wgpu::BindGroupLayoutEntry {
        binding: 0,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Buffer {
            ty: wgpu::BufferBindingType::Uniform,
            has_dynamic_offset: false,
            min_binding_size: None,
        },
        count: None,
    }];
    // 1 base color, 2 metal/rough, 3 normal, 4 occlusion, 5 emissive
    entries.extend((1..=5).map(texture_entry));
    entries.push(wgpu::BindGroupLayoutEntry {
        binding: 6,
        visibility: wgpu::ShaderStages::FRAGMENT,
        ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
        count: None,
    });
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("material layout"),
        entries: &entries,
    })
}

/// Bytes that each object takes up inside the model's single uniform buffer.
/// 256 = guaranteed minimum alignment for a uniform buffer offset in wgpu.
const OBJECT_SLOT_BYTES: usize = 256;

/// `ObjectUniform` (128 bytes) padded up to `OBJECT_SLOT_BYTES`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ObjectSlot {
    object: ObjectUniform,
    _pad: [f32; 32],
}

impl ObjectSlot {
    fn new(model: Mat4) -> Self {
        Self {
            object: ObjectUniform {
                model: model.to_cols_array_2d(),
                normal_matrix: model.inverse().transpose().to_cols_array_2d(),
            },
            _pad: [0.0; 32],
        }
    }
}

/// Creates ONE buffer with the uniform of all of a model's objects and one bind group per object
/// (each one points to its slice). This way, moving the model rewrites everything with a single `write_buffer`
/// instead of one per object (with thousands of objects that was what sank the FPS).
fn create_object_slots(
    device: &wgpu::Device,
    object_layout: &wgpu::BindGroupLayout,
    slots: &[ObjectSlot],
) -> (Option<wgpu::Buffer>, Vec<wgpu::BindGroup>) {
    if slots.is_empty() {
        return (None, Vec::new());
    }
    let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("object uniforms (all the model's objects)"),
        contents: bytemuck::cast_slice(slots),
        usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
    });
    let groups = (0..slots.len())
        .map(|i| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("object bind group"),
                layout: object_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::Buffer(wgpu::BufferBinding {
                        buffer: &buffer,
                        offset: (i * OBJECT_SLOT_BYTES) as u64,
                        size: wgpu::BufferSize::new(std::mem::size_of::<ObjectUniform>() as u64),
                    }),
                }],
            })
        })
        .collect();
    (Some(buffer), groups)
}

/// group(2): object transformation.
pub fn object_layout(device: &wgpu::Device) -> wgpu::BindGroupLayout {
    device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
        label: Some("object layout"),
        entries: &[wgpu::BindGroupLayoutEntry {
            binding: 0,
            visibility: wgpu::ShaderStages::VERTEX,
            ty: wgpu::BindingType::Buffer {
                ty: wgpu::BufferBindingType::Uniform,
                has_dynamic_offset: false,
                min_binding_size: None,
            },
            count: None,
        }],
    })
}

// ------------------------------------------------------------------ scene

/// The 8 corners of a box. Bit 0 of the index picks x, bit 1 y, bit 2 z
/// (min if 0, max if 1): the edges are the pairs that differ in a single bit.
pub fn aabb_corners(min: Vec3, max: Vec3) -> [Vec3; 8] {
    std::array::from_fn(|i| {
        Vec3::new(
            if i & 1 == 0 { min.x } else { max.x },
            if i & 2 == 0 { min.y } else { max.y },
            if i & 4 == 0 { min.z } else { max.z },
        )
    })
}

/// Distance (in units of `dir`) at which the ray enters the box, or `None`.
fn ray_aabb(origin: Vec3, dir: Vec3, min: Vec3, max: Vec3) -> Option<f32> {
    // Robust slab test also for flat meshes (an axis with min == max)
    // and nearly parallel rays. Avoids 0 * infinity -> NaN in the vector computation.
    let mut t_near = 0.0_f32;
    let mut t_far = f32::INFINITY;
    for axis in 0..3 {
        let o = origin[axis];
        let d = dir[axis];
        let lo = min[axis];
        let hi = max[axis];
        if d.abs() < 1.0e-8 {
            if o < lo || o > hi {
                return None;
            }
            continue;
        }
        let inv_d = 1.0 / d;
        let mut t0 = (lo - o) * inv_d;
        let mut t1 = (hi - o) * inv_d;
        if t0 > t1 {
            std::mem::swap(&mut t0, &mut t1);
        }
        t_near = t_near.max(t0);
        t_far = t_far.min(t1);
        if t_far < t_near {
            return None;
        }
    }
    (t_far >= 0.0).then_some(t_near.max(0.0))
}

/// Position, rotation and scale (per axis) of a whole model in the world.
/// Applied ON TOP of the load normalization (centered and radius 1), so
/// `Transform::default()` leaves the model centered at the origin with radius 1.
/// Scale is per axis and goes on the model's LOCAL axes (applied before rotating).
#[derive(Clone, Copy, Debug)]
pub struct Transform {
    pub position: Vec3,
    pub rotation: Quat,
    pub scale: Vec3,
}

impl Default for Transform {
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            scale: Vec3::ONE,
        }
    }
}

impl Transform {
    pub fn matrix(&self) -> Mat4 {
        Mat4::from_scale_rotation_translation(self.scale, self.rotation, self.position)
    }
}

pub struct MaterialGpu {
    pub bind_group: Arc<wgpu::BindGroup>,
    pub blend: bool,
    pub double_sided: bool,
    /// Pipeline with the minimum depth bias. Transparent ones and
    /// materials that came as BLEND and are drawn opaque carry it: they are often almost coplanar
    /// with another surface (a rug on the floor) and without the bias they z-fight.
    pub depth_bias: bool,
    /// `alphaMode: MASK`: the shadow pass needs a fragment shader (for the `discard`).
    /// Opaque ones use a pipeline without a fragment shader (fixed-function depth-only, faster).
    pub alpha_mask: bool,
}

impl MaterialGpu {
    /// Index of the shadow pass pipeline: `mask * 2 + double_sided`.
    pub fn shadow_pipeline_index(&self) -> usize {
        (self.alpha_mask as usize) * 2 + self.double_sided as usize
    }

    /// Index of the pipeline this material needs (see `create_scene_pipeline`).
    /// Order: `blend * 4 + double_sided * 2 + depth_bias`.
    pub fn pipeline_index(&self) -> usize {
        (self.blend as usize) * 4 + (self.double_sided as usize) * 2 + self.depth_bias as usize
    }
}

pub struct Draw {
    pub vertex_buffer: Arc<wgpu::Buffer>,
    pub index_buffer: Arc<wgpu::Buffer>,
    pub num_indices: u32,
    /// Vertices of the full mesh's buffer (level 0), for the statistics.
    pub num_vertices: u32,
    pub material: usize,
    pub object_bind_group: wgpu::BindGroup,
    /// Position of this object inside the model's uniform buffer (`Scene::object_buffer`).
    object_slot: u32,
    /// Object matrix inside the model (already normalized), without the user transformation.
    pub(crate) local: Mat4,
    /// Bounding box of the mesh in object space.
    pub(crate) local_min: Vec3,
    pub(crate) local_max: Vec3,
    /// Center of the object in the world (to sort the transparent ones).
    pub center: Vec3,
    /// LOD levels: coarser index lists over the same vertex buffer.
    pub lods: Arc<Vec<LodLevel>>,
    /// LOD level chosen for the current frame (0 = full mesh).
    pub lod: AtomicU8,
}

/// A reduced level of detail of a mesh.
pub struct LodLevel {
    pub index_buffer: wgpu::Buffer,
    pub num_indices: u32,
    /// Distinct vertices this level references (the ones the GPU processes).
    pub num_vertices: u32,
    /// Geometric error of the level in mesh units (cell size of the clustering).
    pub error: f32,
}

impl Draw {
    /// (vertices, indices) drawn with an LOD level (0 = full mesh).
    pub fn counts_for_lod(&self, level: u8) -> (u32, u32) {
        match level.checked_sub(1).and_then(|i| self.lods.get(i as usize)) {
            Some(lod) => (lod.num_vertices, lod.num_indices),
            None => (self.num_vertices, self.num_indices),
        }
    }

    /// Index buffer and index count for an LOD level (0 = full mesh).
    pub fn index_for_lod(&self, level: u8) -> (&wgpu::Buffer, u32) {
        match level.checked_sub(1).and_then(|i| self.lods.get(i as usize)) {
            Some(lod) => (&lod.index_buffer, lod.num_indices),
            None => (self.index_buffer.as_ref(), self.num_indices),
        }
    }

    /// Picks the coarsest LOD level whose geometric error, projected onto the screen,
    /// does not exceed `tolerance_px` pixels. This way quality depends on what is noticeable
    /// (how much the vertices move on screen) and not on how many triangles the mesh has.
    /// `current` provides hysteresis so the level doesn't flicker when right at the threshold.
    ///
    /// Density-based LOD (if `min_tri_px > 0`): besides the error, it looks at how many screen
    /// pixels each triangle covers. Triangles of 1-2 px² add no visible detail and the GPU
    /// rasterizes them very badly (they cost the same as a large one), so the level is raised until the
    /// average triangle measures at least `min_tri_px` px², without exceeding `max_error_px` pixels of error.
    pub fn select_lod(
        &self,
        scene_world: Mat4,
        view_proj: Mat4,
        focal_px: f32,
        tolerance_px: f32,
        min_tri_px: f32,
        max_error_px: f32,
        current: u8,
    ) -> u8 {
        if self.lods.is_empty() {
            return 0;
        }
        let world = scene_world * self.local;
        let center = world.transform_point3((self.local_min + self.local_max) * 0.5);
        let half = (self.local_max - self.local_min) * 0.5;
        let sx = world.x_axis.truncate().length();
        let sy = world.y_axis.truncate().length();
        let sz = world.z_axis.truncate().length();
        let radius = Vec3::new(half.x * sx, half.y * sy, half.z * sz).length();
        let depth = (view_proj * center.extend(1.0)).w;
        if depth <= radius {
            // The camera is inside (or very close to) the box: always maximum detail.
            return 0;
        }
        // Distance is measured toward the closest part of the object, not toward its center.
        let near_depth = (depth - radius * 0.5).max(1.0e-4);
        let scale = sx.max(sy).max(sz);
        let px_per_unit = scale / near_depth * focal_px;

        // Level by geometric error: the coarsest one that isn't noticeable (original criterion).
        let mut error_level = 0usize;
        for level in (1..=self.lods.len()).rev() {
            let tol = if level as u8 == current { tolerance_px * 1.25 } else { tolerance_px };
            if self.lods[level - 1].error * px_per_unit <= tol {
                error_level = level;
                break;
            }
        }
        if min_tri_px <= 0.0 {
            return error_level as u8;
        }

        // Level by density: approximate on-screen area of the object (bounding sphere reduced
        // by a fill factor) divided by the triangles of each level.
        let radius_px = radius / depth.max(1.0e-4) * focal_px;
        let area_px = std::f32::consts::PI * radius_px * radius_px * LOD_FOOTPRINT_FILL;
        let tris_of = |level: usize| -> f32 {
            let indices = if level == 0 { self.num_indices } else { self.lods[level - 1].num_indices };
            (indices / 3).max(1) as f32
        };
        let mut density_level = self.lods.len();
        for level in 0..=self.lods.len() {
            // Hysteresis: the current level is kept with a bit less area per triangle.
            let min = if level as u8 == current { min_tri_px * 0.8 } else { min_tri_px };
            if area_px / tris_of(level) >= min {
                density_level = level;
                break;
            }
        }
        // Never coarser than the maximum error allows (so the shape doesn't fall apart).
        let mut cap = 0usize;
        for level in (1..=self.lods.len()).rev() {
            if self.lods[level - 1].error * px_per_unit <= max_error_px {
                cap = level;
                break;
            }
        }
        error_level.max(density_level.min(cap)) as u8
    }
}

/// What fraction of an object's bounding circle its on-screen silhouette really covers, on average.
/// It is a rough estimate (a grass tuft is between 0.2 and 0.6 depending on where you look from).
const LOD_FOOTPRINT_FILL: f32 = 0.3;

impl Draw {
    /// LOD for the shadow map. The light is orthographic and fixed, so there is no distance:
    /// the level's geometric error, converted to shadow map texels, is compared
    /// with `tolerance_texels`. Picks the coarsest level that doesn't exceed that tolerance.
    pub fn select_shadow_lod(&self, scene_world: Mat4, texels_per_unit: f32, tolerance_texels: f32) -> u8 {
        if self.lods.is_empty() {
            return 0;
        }
        let world = scene_world * self.local;
        let sx = world.x_axis.truncate().length();
        let sy = world.y_axis.truncate().length();
        let sz = world.z_axis.truncate().length();
        let scale = sx.max(sy).max(sz);
        for level in (1..=self.lods.len()).rev() {
            if self.lods[level - 1].error * scale * texels_per_unit <= tolerance_texels {
                return level as u8;
            }
        }
        0
    }
}

pub struct Scene {
    pub materials: Vec<MaterialGpu>,
    /// Sorted: first the opaque ones (grouped by pipeline and material),
    /// then the transparent ones from `first_blend`.
    pub draws: Vec<Draw>,
    pub first_blend: usize,
    /// Current transformation of the whole model (see `set_transform`).
    pub transform: Transform,
    /// File name, to show it in the window.
    pub name: String,
    /// Source for scene duplication and persistence.
    pub source: SceneSource,
    /// Bounding box of the whole model (already normalized, without `transform`): (min, max).
    pub bounds: (Vec3, Vec3),
    /// Allows hiding an object without destroying its GPU buffers.
    pub visible: bool,
    /// The ground receives shadows, but doesn't take part as a caster nor extend the light's frustum.
    pub is_ground: bool,
    /// Index of the parent in `Gfx::scenes`; the own transformation is local to the parent.
    pub parent: Option<usize>,
    /// Last world matrix applied to the GPU uniforms.
    last_world: Mat4,
    /// Uniforms of all the model's objects in a single buffer (`None` if it has no objects).
    object_buffer: Option<wgpu::Buffer>,
}

#[derive(Clone)]
struct GpuMesh {
    vertex_buffer: Arc<wgpu::Buffer>,
    index_buffer: Arc<wgpu::Buffer>,
    num_indices: u32,
    num_vertices: u32,
    lods: Arc<Vec<LodLevel>>,
    min: Vec3,
    max: Vec3,
}

struct Instance {
    mesh: GpuMesh,
    material: usize,
    world: Mat4,
}

/// Number of distinct vertices referenced by an index list.
fn count_used_vertices(indices: &[u32], vertex_count: usize) -> u32 {
    let mut used = vec![false; vertex_count];
    let mut count = 0u32;
    for &index in indices {
        if let Some(slot) = used.get_mut(index as usize) {
            if !*slot {
                *slot = true;
                count += 1;
            }
        }
    }
    count
}

fn upload_mesh(device: &wgpu::Device, vertices: &[Vertex], indices: &[u32]) -> GpuMesh {
    let (min, max) = vertices.iter().fold(
        (Vec3::INFINITY, Vec3::NEG_INFINITY),
        |(min, max), v| {
            let p = Vec3::from(v.position);
            (min.min(p), max.max(p))
        },
    );
    // Heavy meshes: reorder for the vertex cache and generate the LOD chain.
    let started = std::time::Instant::now();
    let optimized: Option<(Vec<Vertex>, Vec<u32>)> = if indices.len() / 3 >= crate::lod::LOD_MIN_BASE_TRIS {
        let mut ordered = crate::lod::optimize_vertex_cache(indices, vertices.len())
            .unwrap_or_else(|| indices.to_vec());
        let reordered = crate::lod::optimize_vertex_fetch(vertices, &mut ordered);
        Some((reordered, ordered))
    } else {
        None
    };
    let (vertices, indices): (&[Vertex], &[u32]) = match &optimized {
        Some((v, i)) => (v.as_slice(), i.as_slice()),
        None => (vertices, indices),
    };
    let mut lods: Vec<LodLevel> = Vec::new();
    if optimized.is_some() {
        let positions: Vec<[f32; 3]> = vertices.iter().map(|v| v.position).collect();
        for (mut level, error) in crate::lod::build_lod_chain(&positions, indices) {
            if let Some(better) = crate::lod::optimize_vertex_cache(&level, vertices.len()) {
                level = better;
            }
            let buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
                label: Some("lod index buffer"),
                contents: bytemuck::cast_slice(&level),
                usage: wgpu::BufferUsages::INDEX,
            });
            let used_vertices = count_used_vertices(&level, vertices.len());
            lods.push(LodLevel { index_buffer: buffer, num_indices: level.len() as u32, num_vertices: used_vertices, error });
        }
        let lod_tris: Vec<u32> = lods.iter().map(|l| l.num_indices / 3).collect();
        println!(
            "Heavy mesh optimized: {} triangles, LOD levels {:?}, {} ms",
            indices.len() / 3,
            lod_tris,
            started.elapsed().as_millis()
        );
    }
    let vertex_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("vertex buffer"),
        contents: bytemuck::cast_slice(vertices),
        usage: wgpu::BufferUsages::VERTEX,
    });
    let index_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
        label: Some("index buffer"),
        contents: bytemuck::cast_slice(indices),
        usage: wgpu::BufferUsages::INDEX,
    });
    GpuMesh {
        vertex_buffer: Arc::new(vertex_buffer),
        index_buffer: Arc::new(index_buffer),
        num_indices: indices.len() as u32,
        num_vertices: vertices.len() as u32,
        lods: Arc::new(lods),
        min,
        max,
    }
}

/// glTF: a primitive without NORMAL is flat shaded. Each triangle
/// gets 3 vertices of its own with its face's normal; sharing vertices between
/// faces would give smoothed normals (a cube would look like a sphere).
/// Returns the new vertices and the corresponding indices (0, 1, 2, ...).
fn flat_shaded(
    positions: &[[f32; 3]],
    uvs: Option<&[[f32; 2]]>,
    indices: &[u32],
) -> (Vec<Vertex>, Vec<u32>) {
    let mut vertices = Vec::with_capacity(indices.len());
    for tri in indices.chunks_exact(3) {
        let p = |k: usize| Vec3::from(positions[tri[k] as usize]);
        // Counterclockwise = front face, same as in glTF and in the pipeline's cull_mode.
        let normal = (p(1) - p(0)).cross(p(2) - p(0)).normalize_or_zero().to_array();
        for &i in tri {
            vertices.push(Vertex {
                position: positions[i as usize],
                normal,
                uv: uvs.map_or([0.0; 2], |t| t[i as usize]),
            });
        }
    }
    let new_indices = (0..vertices.len() as u32).collect();
    (vertices, new_indices)
}

fn uv_sphere(stacks: u32, slices: u32) -> (Vec<Vertex>, Vec<u32>) {
    let mut vertices = Vec::new();
    for i in 0..=stacks {
        let v = i as f32 / stacks as f32;
        let theta = v * std::f32::consts::PI;
        // `sin(PI)` in f32 is not 0 (-8.7e-8): the poles ended up as `slices + 1` points
        // almost equal but NOT identical. They are set by hand so they are exact.
        let (ring_radius, y) = if i == 0 {
            (0.0, 1.0)
        } else if i == stacks {
            (0.0, -1.0)
        } else {
            (theta.sin(), theta.cos())
        };
        for j in 0..=slices {
            let u = j as f32 / slices as f32;
            // The `slices` column (seam) repeats the position of column 0, but with
            // `phi = TAU` the sine gave 1.7e-7 instead of 0: a gap of ~1e-7 that the
            // shadow map rasterizer lets through as threads of light inside the shadow.
            // The position uses the angle of column 0; only the UV keeps u = 1.
            let phi = (j % slices) as f32 / slices as f32 * std::f32::consts::TAU;
            let p = [ring_radius * phi.cos(), y, ring_radius * phi.sin()];
            vertices.push(Vertex {
                position: p,
                normal: p,
                uv: [u, v],
            });
        }
    }
    let mut indices = Vec::new();
    for i in 0..stacks {
        for j in 0..slices {
            let a = i * (slices + 1) + j;
            let b = a + slices + 1;
            indices.extend_from_slice(&[a, a + 1, b, a + 1, b + 1, b]);
        }
    }
    (vertices, indices)
}

fn plane_mesh() -> (Vec<Vertex>, Vec<u32>) {
    let vertices = vec![
        Vertex { position: [-0.5, 0.0, -0.5], normal: [0.0, 1.0, 0.0], uv: [0.0, 0.0] },
        Vertex { position: [-0.5, 0.0,  0.5], normal: [0.0, 1.0, 0.0], uv: [0.0, 1.0] },
        Vertex { position: [ 0.5, 0.0, -0.5], normal: [0.0, 1.0, 0.0], uv: [1.0, 0.0] },
        Vertex { position: [ 0.5, 0.0,  0.5], normal: [0.0, 1.0, 0.0], uv: [1.0, 1.0] },
    ];
    (vertices, vec![0, 1, 2, 2, 1, 3])
}

/// Editor grid as a single mesh of thin quads, not hundreds of objects.
/// The lines sit slightly above the plane to avoid z-fighting.
fn grid_mesh() -> (Vec<Vertex>, Vec<u32>) {
    let mut vertices = Vec::with_capacity(21 * 2 * 4);
    let mut indices = Vec::with_capacity(21 * 2 * 6);
    let half_width = 0.0006_f32;
    let y = 0.0008_f32;

    let mut add_quad = |corners: [[f32; 3]; 4]| {
        let base = vertices.len() as u32;
        for (i, position) in corners.into_iter().enumerate() {
            let uv = match i {
                0 => [0.0, 1.0],
                1 => [0.0, 0.0],
                2 => [1.0, 1.0],
                _ => [1.0, 0.0],
            };
            vertices.push(Vertex {
                position,
                normal: [0.0, 1.0, 0.0],
                uv,
            });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base + 2, base + 1, base + 3]);
    };

    // 21 lines on each axis: local spacing 0.05 (approx. 0.7 world units).
    for i in -10..=10 {
        let coordinate = i as f32 * 0.05;
        add_quad([
            [coordinate - half_width, y, -0.5],
            [coordinate - half_width, y,  0.5],
            [coordinate + half_width, y, -0.5],
            [coordinate + half_width, y,  0.5],
        ]);
        add_quad([
            [-0.5, y, coordinate - half_width],
            [-0.5, y, coordinate + half_width],
            [ 0.5, y, coordinate - half_width],
            [ 0.5, y, coordinate + half_width],
        ]);
    }
    drop(add_quad);
    (vertices, indices)
}

fn cube_mesh() -> (Vec<Vertex>, Vec<u32>) {
    let mut vertices = Vec::with_capacity(24);
    let mut indices = Vec::with_capacity(36);
    let faces: [([[f32; 3]; 4], [f32; 3]); 6] = [
        ([[-0.5,-0.5, 0.5],[ 0.5,-0.5, 0.5],[ 0.5, 0.5, 0.5],[-0.5, 0.5, 0.5]], [ 0.0, 0.0, 1.0]),
        ([[ 0.5,-0.5,-0.5],[-0.5,-0.5,-0.5],[-0.5, 0.5,-0.5],[ 0.5, 0.5,-0.5]], [ 0.0, 0.0,-1.0]),
        ([[ 0.5,-0.5, 0.5],[ 0.5,-0.5,-0.5],[ 0.5, 0.5,-0.5],[ 0.5, 0.5, 0.5]], [ 1.0, 0.0, 0.0]),
        ([[-0.5,-0.5,-0.5],[-0.5,-0.5, 0.5],[-0.5, 0.5, 0.5],[-0.5, 0.5,-0.5]], [-1.0, 0.0, 0.0]),
        ([[-0.5, 0.5, 0.5],[ 0.5, 0.5, 0.5],[ 0.5, 0.5,-0.5],[-0.5, 0.5,-0.5]], [ 0.0, 1.0, 0.0]),
        ([[-0.5,-0.5,-0.5],[ 0.5,-0.5,-0.5],[ 0.5,-0.5, 0.5],[-0.5,-0.5, 0.5]], [ 0.0,-1.0, 0.0]),
    ];
    for (corners, normal) in faces {
        let base = vertices.len() as u32;
        for (i, position) in corners.into_iter().enumerate() {
            let uv = match i { 0 => [0.0, 1.0], 1 => [1.0, 1.0], 2 => [1.0, 0.0], _ => [0.0, 0.0] };
            vertices.push(Vertex { position, normal, uv });
        }
        indices.extend_from_slice(&[base, base + 1, base + 2, base, base + 2, base + 3]);
    }
    (vertices, indices)
}

fn cylinder_mesh(segments: u32) -> (Vec<Vertex>, Vec<u32>) {
    let segments = segments.max(3);
    let mut vertices = Vec::with_capacity((segments as usize + 1) * 4 + 2);
    let mut indices = Vec::with_capacity(segments as usize * 12);

    // Side: duplicated vertices at the seam for correct UVs and normals.
    for j in 0..=segments {
        let u = j as f32 / segments as f32;
        // The seam (j == segments) uses the angle of j == 0: this way the position is identical
        // and no gap of ~1e-7 remains (sin(TAU) in f32 is not 0).
        let a = (j % segments) as f32 / segments as f32 * std::f32::consts::TAU;
        let (sin, cos) = a.sin_cos();
        let normal = [cos, 0.0, sin];
        vertices.push(Vertex { position: [0.5 * cos, -0.5, 0.5 * sin], normal, uv: [u, 1.0] });
        vertices.push(Vertex { position: [0.5 * cos,  0.5, 0.5 * sin], normal, uv: [u, 0.0] });
    }
    for j in 0..segments {
        let b = j * 2;
        let next = b + 2;
        indices.extend_from_slice(&[b, b + 1, next + 1, b, next + 1, next]);
    }

    // Flat caps, with normals separate from the side surface.
    let top_center = vertices.len() as u32;
    vertices.push(Vertex { position: [0.0, 0.5, 0.0], normal: [0.0, 1.0, 0.0], uv: [0.5, 0.5] });
    let top_ring = vertices.len() as u32;
    for j in 0..segments {
        let a = j as f32 / segments as f32 * std::f32::consts::TAU;
        let (sin, cos) = a.sin_cos();
        vertices.push(Vertex { position: [0.5 * cos, 0.5, 0.5 * sin], normal: [0.0, 1.0, 0.0], uv: [0.5 + cos * 0.5, 0.5 + sin * 0.5] });
    }
    let bottom_center = vertices.len() as u32;
    vertices.push(Vertex { position: [0.0, -0.5, 0.0], normal: [0.0, -1.0, 0.0], uv: [0.5, 0.5] });
    let bottom_ring = vertices.len() as u32;
    for j in 0..segments {
        let a = j as f32 / segments as f32 * std::f32::consts::TAU;
        let (sin, cos) = a.sin_cos();
        vertices.push(Vertex { position: [0.5 * cos, -0.5, 0.5 * sin], normal: [0.0, -1.0, 0.0], uv: [0.5 + cos * 0.5, 0.5 + sin * 0.5] });
    }
    for j in 0..segments {
        let next = (j + 1) % segments;
        indices.extend_from_slice(&[top_center, top_ring + next, top_ring + j]);
        indices.extend_from_slice(&[bottom_center, bottom_ring + j, bottom_ring + next]);
    }
    (vertices, indices)
}

fn cone_mesh(segments: u32) -> (Vec<Vertex>, Vec<u32>) {
    let segments = segments.max(3);
    let mut vertices = Vec::with_capacity(segments as usize * 6 + 1);
    let mut indices = Vec::with_capacity(segments as usize * 6);
    // Each side face has its own flat normal, without sharing normals at the vertex.
    for j in 0..segments {
        let a0 = j as f32 / segments as f32 * std::f32::consts::TAU;
        // The last side closes with the exact angle 0 (not TAU): no gap at the seam.
        let a1 = ((j + 1) % segments) as f32 / segments as f32 * std::f32::consts::TAU;
        let p0 = [0.5 * a0.cos(), -0.5, 0.5 * a0.sin()];
        let p1 = [0.5 * a1.cos(), -0.5, 0.5 * a1.sin()];
        let apex = [0.0, 0.5, 0.0];
        let v0 = Vec3::from(p0);
        let v1 = Vec3::from(apex);
        let v2 = Vec3::from(p1);
        let normal = (v1 - v0).cross(v2 - v0).normalize_or_zero().to_array();
        let base = vertices.len() as u32;
        vertices.extend_from_slice(&[
            Vertex { position: p0, normal, uv: [j as f32 / segments as f32, 1.0] },
            Vertex { position: apex, normal, uv: [(j as f32 + 0.5) / segments as f32, 0.0] },
            Vertex { position: p1, normal, uv: [(j + 1) as f32 / segments as f32, 1.0] },
        ]);
        indices.extend_from_slice(&[base, base + 1, base + 2]);
    }
    let center = vertices.len() as u32;
    vertices.push(Vertex { position: [0.0, -0.5, 0.0], normal: [0.0, -1.0, 0.0], uv: [0.5, 0.5] });
    let ring = vertices.len() as u32;
    for j in 0..segments {
        let a = j as f32 / segments as f32 * std::f32::consts::TAU;
        let (sin, cos) = a.sin_cos();
        vertices.push(Vertex { position: [0.5 * cos, -0.5, 0.5 * sin], normal: [0.0, -1.0, 0.0], uv: [0.5 + cos * 0.5, 0.5 + sin * 0.5] });
    }
    for j in 0..segments {
        let next = (j + 1) % segments;
        indices.extend_from_slice(&[center, ring + j, ring + next]);
    }
    (vertices, indices)
}

// ------------------------------------------------------------------ loader

/// Converts what the `gltf` crate decoded to RGBA8. 16-bit or float
/// formats are not supported (they almost never appear in real glTF files).
fn to_rgba8(img: &gltf::image::Data) -> Option<Vec<u8>> {
    use gltf::image::Format;
    let pixels = &img.pixels;
    match img.format {
        Format::R8G8B8A8 => Some(pixels.clone()),
        Format::R8G8B8 => {
            let mut out = Vec::with_capacity(pixels.len() / 3 * 4);
            for c in pixels.chunks_exact(3) {
                out.extend_from_slice(&[c[0], c[1], c[2], 255]);
            }
            Some(out)
        }
        Format::R8G8 => {
            let mut out = Vec::with_capacity(pixels.len() * 2);
            for c in pixels.chunks_exact(2) {
                out.extend_from_slice(&[c[0], c[1], 0, 255]);
            }
            Some(out)
        }
        Format::R8 => {
            let mut out = Vec::with_capacity(pixels.len() * 4);
            for &r in pixels {
                out.extend_from_slice(&[r, r, r, 255]);
            }
            Some(out)
        }
        _ => None,
    }
}

/// Does the decoded format carry an alpha channel? `to_rgba8` only accepts 8 bits, so the rest
/// end up as an opaque white texture anyway.
fn image_format_has_alpha(format: gltf::image::Format) -> bool {
    matches!(format, gltf::image::Format::R8G8B8A8)
}

/// Encodes KHR_texture_transform into two aligned vec4s for the WGSL uniform.
/// The engine currently uses TEXCOORD_0; overrides to TEXCOORD_1+ are warned about separately.
fn encode_texture_transform(
    transform: Option<gltf::texture::TextureTransform<'_>>,
) -> ([f32; 4], [f32; 4]) {
    if let Some(t) = transform {
        let offset = t.offset();
        let scale = t.scale();
        let rotation = t.rotation();
        if t.tex_coord().is_some_and(|set| set != 0) {
            eprintln!("warning: KHR_texture_transform requests a TEXCOORD other than 0; TEXCOORD_0 will be used");
        }
        (
            [offset[0], offset[1], scale[0], scale[1]],
            [rotation.cos(), rotation.sin(), 0.0, 0.0],
        )
    } else {
        ([0.0, 0.0, 1.0, 1.0], [1.0, 0.0, 0.0, 0.0])
    }
}


/// JSON variant for NormalTexture/OcclusionTexture, whose wrappers don't expose
/// texture_transform() in the current gltf version.
fn encode_raw_texture_transform(raw: &serde_json::Value, slot: &str) -> ([f32; 4], [f32; 4]) {
    let ext = raw.get(slot).and_then(|v| v.get("extensions"))
        .and_then(|v| v.get("KHR_texture_transform"));
    let Some(ext) = ext else { return ([0.0, 0.0, 1.0, 1.0], [1.0, 0.0, 0.0, 0.0]); };
    let pair = |key: &str, default: [f32; 2]| -> [f32; 2] {
        ext.get(key).and_then(serde_json::Value::as_array)
            .filter(|a| a.len() >= 2)
            .map(|a| [a[0].as_f64().unwrap_or(default[0] as f64) as f32, a[1].as_f64().unwrap_or(default[1] as f64) as f32])
            .unwrap_or(default)
    };
    let offset = pair("offset", [0.0, 0.0]);
    let scale = pair("scale", [1.0, 1.0]);
    let rotation = ext.get("rotation").and_then(serde_json::Value::as_f64).unwrap_or(0.0) as f32;
    if ext.get("texCoord").and_then(serde_json::Value::as_u64).is_some_and(|v| v != 0) {
        eprintln!("warning: KHR_texture_transform requests a TEXCOORD other than 0; TEXCOORD_0 will be used");
    }
    ([offset[0], offset[1], scale[0], scale[1]], [rotation.cos(), rotation.sin(), 0.0, 0.0])
}

struct Loader<'a> {
    device: &'a wgpu::Device,
    queue: &'a wgpu::Queue,
    layout: &'a wgpu::BindGroupLayout,
    encoder: wgpu::CommandEncoder,
    mips: MipmapGenerator,
    sampler: wgpu::Sampler,
    white: wgpu::TextureView,
    flat_normal: wgpu::TextureView,
    /// (image index, sRGB?) -> view. The same image can be used as
    /// metal/rough and as occlusion (ORM texture) without uploading it twice.
    cache: HashMap<(usize, bool), wgpu::TextureView>,
}

impl<'a> Loader<'a> {
    fn new(device: &'a wgpu::Device, queue: &'a wgpu::Queue, layout: &'a wgpu::BindGroupLayout) -> Self {
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("material sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::Repeat,
            address_mode_w: wgpu::AddressMode::Repeat,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            anisotropy_clamp: 16,
            ..Default::default()
        });
        Self {
            device,
            queue,
            layout,
            encoder: device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("texture upload"),
            }),
            mips: MipmapGenerator::new(device),
            sampler,
            white: texture::create_solid(device, queue, [255, 255, 255, 255], "white"),
            // Flat normal: (0.5, 0.5, 1.0) -> (0, 0, 1)
            flat_normal: texture::create_solid(device, queue, [128, 128, 255, 255], "flat normal"),
            cache: HashMap::new(),
        }
    }

    fn finish(self) -> wgpu::CommandBuffer {
        self.encoder.finish()
    }

    fn image_view(
        &mut self,
        images: &[gltf::image::Data],
        texture: Option<gltf::Texture<'_>>,
        srgb: bool,
    ) -> Option<wgpu::TextureView> {
        let index = texture?.source().index();
        if let Some(view) = self.cache.get(&(index, srgb)) {
            return Some(view.clone());
        }
        let image = images.get(index)?;
        let Some(rgba) = to_rgba8(image) else {
            eprintln!("warning: image format {:?} not supported (image {index})", image.format);
            return None;
        };
        let view = texture::create_rgba8(
            self.device,
            self.queue,
            &mut self.encoder,
            &mut self.mips,
            image.width,
            image.height,
            &rgba,
            srgb,
            "gltf texture",
        );
        self.cache.insert((index, srgb), view.clone());
        Some(view)
    }

    /// `views`: base color, metal/rough, normal, occlusion, emissive.
    fn make_material(
        &self,
        uniform: MaterialUniform,
        views: [&wgpu::TextureView; 5],
        blend: bool,
        double_sided: bool,
    ) -> MaterialGpu {
        let buffer = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("material uniform"),
            contents: bytemuck::bytes_of(&uniform),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        let mut entries = vec![wgpu::BindGroupEntry {
            binding: 0,
            resource: buffer.as_entire_binding(),
        }];
        for (i, view) in views.iter().enumerate() {
            entries.push(wgpu::BindGroupEntry {
                binding: 1 + i as u32,
                resource: wgpu::BindingResource::TextureView(view),
            });
        }
        entries.push(wgpu::BindGroupEntry {
            binding: 6,
            resource: wgpu::BindingResource::Sampler(&self.sampler),
        });
        let bind_group = Arc::new(self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("material bind group"),
            layout: self.layout,
            entries: &entries,
        }));
        MaterialGpu {
            bind_group,
            blend,
            double_sided,
            depth_bias: blend,
            alpha_mask: uniform.flags[0] > 0.5 && uniform.flags[0] < 1.5,
        }
    }

    /// Default glTF material (the one for primitives that declare none).
    fn default_material(&self) -> MaterialGpu {
        let uniform = MaterialUniform {
            base_color: [1.0; 4],
            emissive: [0.0; 4],
            specular: [1.0, 1.0, 1.0, 1.0],
            surface: [0.0, 1.5, 0.0, 0.0],
            params: [1.0, 1.0, 1.0, 0.5],
            flags: [0.0, 1.0, 0.0, 0.0],
            base_uv: [0.0, 0.0, 1.0, 1.0], base_uv_rot: [1.0, 0.0, 0.0, 0.0],
            mr_uv: [0.0, 0.0, 1.0, 1.0], mr_uv_rot: [1.0, 0.0, 0.0, 0.0],
            normal_uv: [0.0, 0.0, 1.0, 1.0], normal_uv_rot: [1.0, 0.0, 0.0, 0.0],
            occlusion_uv: [0.0, 0.0, 1.0, 1.0], occlusion_uv_rot: [1.0, 0.0, 0.0, 0.0],
            emissive_uv: [0.0, 0.0, 1.0, 1.0], emissive_uv_rot: [1.0, 0.0, 0.0, 0.0],
        };
        self.make_material(
            uniform,
            [&self.white, &self.white, &self.flat_normal, &self.white, &self.white],
            false,
            false,
        )
    }

    fn gltf_material(&mut self, m: &gltf::Material<'_>, images: &[gltf::image::Data], raw: &serde_json::Value) -> MaterialGpu {
        let pbr = m.pbr_metallic_roughness();
        let white = self.white.clone();
        let flat = self.flat_normal.clone();

        let base = self
            .image_view(images, pbr.base_color_texture().map(|i| i.texture()), true)
            .unwrap_or_else(|| white.clone());
        let metal_rough = self
            .image_view(images, pbr.metallic_roughness_texture().map(|i| i.texture()), false)
            .unwrap_or_else(|| white.clone());
        let normal_info = m.normal_texture();
        let normal = self
            .image_view(images, normal_info.as_ref().map(|n| n.texture()), false)
            .unwrap_or_else(|| flat.clone());
        let occlusion_info = m.occlusion_texture();
        let occlusion = self
            .image_view(images, occlusion_info.as_ref().map(|o| o.texture()), false)
            .unwrap_or_else(|| white.clone());
        let emissive_info = m.emissive_texture();
        let emissive = self
            .image_view(images, emissive_info.as_ref().map(|i| i.texture()), true)
            .unwrap_or_else(|| white.clone());

        let (base_uv, base_uv_rot) = encode_texture_transform(
            pbr.base_color_texture().and_then(|i| i.texture_transform()),
        );
        let (mr_uv, mr_uv_rot) = encode_texture_transform(
            pbr.metallic_roughness_texture().and_then(|i| i.texture_transform()),
        );
        let (normal_uv, normal_uv_rot) = encode_raw_texture_transform(raw, "normalTexture");
        let (occlusion_uv, occlusion_uv_rot) = encode_raw_texture_transform(raw, "occlusionTexture");
        let (emissive_uv, emissive_uv_rot) = encode_texture_transform(
            emissive_info.as_ref().and_then(|i| i.texture_transform()),
        );

        let alpha_mode = m.alpha_mode();
        let emissive_factor = m.emissive_factor();
        // glTF extensions are not always exposed by the crate version.
        // They are read from the original JSON to keep their values without depending on optional APIs.
        let extensions = raw.get("extensions").and_then(serde_json::Value::as_object);
        let emissive_strength = extensions
            .and_then(|e| e.get("KHR_materials_emissive_strength"))
            .and_then(|v| v.get("emissiveStrength"))
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(1.0) as f32;

        let specular_ext = extensions.and_then(|e| e.get("KHR_materials_specular"));
        let specular_factor = specular_ext
            .and_then(|v| v.get("specularFactor"))
            .and_then(serde_json::Value::as_f64).unwrap_or(1.0) as f32;
        let specular_color = specular_ext
            .and_then(|v| v.get("specularColorFactor"))
            .and_then(serde_json::Value::as_array)
            .filter(|a| a.len() >= 3)
            .map(|a| [a[0].as_f64().unwrap_or(1.0) as f32, a[1].as_f64().unwrap_or(1.0) as f32, a[2].as_f64().unwrap_or(1.0) as f32])
            .unwrap_or([1.0; 3]);

        // KHR_materials_transmission / KHR_materials_ior.
        let transmission = extensions
            .and_then(|e| e.get("KHR_materials_transmission"))
            .and_then(|v| v.get("transmissionFactor"))
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(0.0) as f32;
        let ior = extensions
            .and_then(|e| e.get("KHR_materials_ior"))
            .and_then(|v| v.get("ior"))
            .and_then(serde_json::Value::as_f64)
            .unwrap_or(1.5) as f32;

        // Some Blender materials export a Principled/Glass as an opaque
        // PBR material without KHR_materials_transmission. So as not to lose the
        // glass entirely in those GLBs, we use a conservative fallback by material name.
        let material_name = m.name().unwrap_or("");
        // A BLEND that can't make anything transparent has no reason to go to the blend pass: if the
        // base color has no alpha channel (JPEG, or gray/RGB PNG) and the factor is opaque, the alpha
        // is 1 on all the pixels. As opaque it gets early-z and, above all, enters the scene
        // copy, so it is seen through the glass; with blend it was left out of the copy and
        // a window didn't let you see the interior rug. `MASK` is left untouched.
        let base_factor_alpha = pbr.base_color_factor()[3];
        let base_has_alpha = pbr
            .base_color_texture()
            .map(|info| info.texture())
            .and_then(|texture| images.get(texture.source().index()))
            .is_some_and(|image| image_format_has_alpha(image.format));
        let degraded_blend = alpha_mode == gltf::material::AlphaMode::Blend
            && !(base_has_alpha || base_factor_alpha < 0.999);
        if degraded_blend {
            eprintln!(
                "glTF material '{}': alphaMode BLEND without an alpha channel, drawn opaque with bias",
                material_name
            );
        }
        let alpha_mode = if degraded_blend {
            gltf::material::AlphaMode::Opaque
        } else {
            alpha_mode
        };
        let glass_name_fallback =
            transmission <= 0.0001
            && material_name.to_ascii_lowercase().contains("glass");
        let effective_transmission = if glass_name_fallback { 1.0 } else { transmission };
        let effective_ior = if glass_name_fallback { 1.5 } else { ior };
        let effective_roughness = if glass_name_fallback {
            pbr.roughness_factor().min(0.12)
        } else {
            pbr.roughness_factor()
        };

        if glass_name_fallback {
            eprintln!(
                "glTF material '{}': glass fallback applied (transmission=1, IOR=1.5)",
                material_name
            );
        }

        let uniform = MaterialUniform {
            base_color: pbr.base_color_factor(),
            emissive: [emissive_factor[0], emissive_factor[1], emissive_factor[2], emissive_strength],
            specular: [specular_factor, specular_color[0], specular_color[1], specular_color[2]],
            surface: [effective_transmission.clamp(0.0, 1.0), effective_ior.max(1.0001), 0.0, 0.0],
            params: [
                pbr.metallic_factor(),
                effective_roughness,
                normal_info.as_ref().map_or(1.0, |n| n.scale()),
                m.alpha_cutoff().unwrap_or(0.5),
            ],
            flags: [
                match alpha_mode {
                    gltf::material::AlphaMode::Opaque => 0.0,
                    gltf::material::AlphaMode::Mask => 1.0,
                    gltf::material::AlphaMode::Blend => 2.0,
                },
                occlusion_info.as_ref().map_or(1.0, |o| o.strength()),
                if normal_info.is_some() { 1.0 } else { 0.0 },
                if occlusion_info.is_some() { 1.0 } else { 0.0 },
            ],
            base_uv, base_uv_rot, mr_uv, mr_uv_rot,
            normal_uv, normal_uv_rot, occlusion_uv, occlusion_uv_rot,
            emissive_uv, emissive_uv_rot,
        };
        let material = self.make_material(
            uniform,
            [&base, &metal_rough, &normal, &occlusion, &emissive],
            alpha_mode == gltf::material::AlphaMode::Blend || effective_transmission > 0.0001,
            // Transmissive materials are not drawn double-sided: the glass of many GLBs
            // is a closed slab (front + back face) and, without per-triangle ordering, the far
            // face would overwrite the near one (alpha = 1) and ghost layers would appear.
            m.double_sided() && effective_transmission <= 0.0001,
        );
        // BLEND degraded to opaque keeps the blend pipeline's depth bias: otherwise,
        // a rug 0.0001 above the floor z-fights again when it writes depth.
        let mut material = material;
        material.depth_bias = material.depth_bias || degraded_blend;
        material
    }
}

// ------------------------------------------------------------------ nodes

/// Marks which (world) boxes form the "real" scene and which are isolated objects.
/// An isolated object (an area light exported as a plane 30 m from the room, for example)
/// would inflate the bounding sphere: the model would look tiny, the camera would end up far
/// and the shadow map would lose resolution.
///
/// Criterion: the distance from the median of the centers to each box is measured (0 if the box
/// contains the median). A box is isolated if it exceeds `max(3 × 90th percentile, 15 % of the diagonal)`.
/// No more than 10 % of the objects are ever discarded, so several distant groups
/// (cities, several houses) are kept whole.
fn framing_mask(boxes: &[(Vec3, Vec3)]) -> Vec<bool> {
    let n = boxes.len();
    let keep_all = vec![true; n];
    if n < 8 {
        return keep_all;
    }
    let median = |mut values: Vec<f32>| -> f32 {
        values.sort_by(|a, b| a.total_cmp(b));
        values[values.len() / 2]
    };
    let centers: Vec<Vec3> = boxes.iter().map(|(a, b)| (*a + *b) * 0.5).collect();
    let m = Vec3::new(
        median(centers.iter().map(|c| c.x).collect()),
        median(centers.iter().map(|c| c.y).collect()),
        median(centers.iter().map(|c| c.z).collect()),
    );
    let dist: Vec<f32> = boxes
        .iter()
        .map(|(a, b)| (*a - m).max(m - *b).max(Vec3::ZERO).length())
        .collect();
    let mut sorted = dist.clone();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let p90 = sorted[((n - 1) as f32 * 0.9) as usize];
    let (mut lo, mut hi) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
    for (a, b) in boxes {
        lo = lo.min(*a);
        hi = hi.max(*b);
    }
    let limit = (3.0 * p90).max(0.15 * (hi - lo).length());
    let keep: Vec<bool> = dist.iter().map(|d| *d <= limit).collect();
    let dropped = keep.iter().filter(|k| !**k).count();
    if dropped == 0 || dropped * 10 > n {
        return keep_all;
    }
    keep
}

/// Walks the node tree and accumulates an `Instance` per primitive.
struct Collector<'a> {
    device: &'a wgpu::Device,
    buffers: &'a [gltf::buffer::Data],
    default_material: usize,
    /// (mesh, primitive) -> already uploaded buffers. If several nodes use the same
    /// mesh, the buffers are shared.
    /// (mesh, primitive, mirrored) -> buffers. A mesh under a transform with
    /// negative determinant needs its own copy with the index order reversed.
    cache: HashMap<(usize, usize, bool), Option<GpuMesh>>,
    instances: Vec<Instance>,
    /// `hidden_materials[i]` = material `i` marks helper geometry (not drawn).
    hidden_materials: Vec<bool>,
    /// Names of what was skipped, to warn on the console.
    skipped_helpers: Vec<String>,
    mirrored_instances: usize,
}

/// Nodes that DCCs export even though they only serve for modeling (boolean cutters,
/// controls, etc.). Convention: prefix `CTRL_`/`CTRL.` or a name that starts with `hidden`.
fn is_helper_name(name: &str) -> bool {
    let n = name.to_ascii_lowercase();
    n.starts_with("ctrl_") || n.starts_with("ctrl.") || n.starts_with("hidden")
}

impl Collector<'_> {
    fn visit(&mut self, node: gltf::Node<'_>, parent: Mat4) {
        let world = parent * Mat4::from_cols_array_2d(&node.transform().matrix());
        let node_name = node.name().unwrap_or("");
        // Helper geometry is skipped, but its children are still traversed.
        let helper_node = is_helper_name(node_name);

        if let Some(mesh) = node.mesh() {
            if helper_node {
                self.skipped_helpers.push(format!("node '{node_name}'"));
            } else {
                let device = self.device;
                let buffers = self.buffers;
                // glTF: with a negative determinant (negative scale/mirror) the vertex
                // order must be reversed, or the front faces become back faces.
                let mirrored = world.determinant() < 0.0;
                for prim in mesh.primitives() {
                    let material = prim.material().index().unwrap_or(self.default_material);
                    if self.hidden_materials.get(material).copied().unwrap_or(false) {
                        self.skipped_helpers.push(format!("node '{node_name}' (helper material)"));
                        continue;
                    }
                    let key = (mesh.index(), prim.index(), mirrored);
                    let gpu = self
                        .cache
                        .entry(key)
                        .or_insert_with(|| load_primitive(device, buffers, &prim, mirrored))
                        .clone();
                    if let Some(mesh) = gpu {
                        if mirrored {
                            self.mirrored_instances += 1;
                        }
                        self.instances.push(Instance { mesh, material, world });
                    }
                }
            }
        }

        for child in node.children() {
            self.visit(child, world);
        }
    }
}

fn load_primitive(
    device: &wgpu::Device,
    buffers: &[gltf::buffer::Data],
    prim: &gltf::Primitive<'_>,
    mirrored: bool,
) -> Option<GpuMesh> {
    if prim.mode() != gltf::mesh::Mode::Triangles {
        eprintln!("warning: primitive with mode {:?} ignored (triangles only)", prim.mode());
        return None;
    }
    let reader = prim.reader(|b| Some(&buffers[b.index()].0[..]));

    let positions: Vec<[f32; 3]> = reader.read_positions()?.collect();
    let normals: Option<Vec<[f32; 3]>> = reader.read_normals().map(|n| n.collect());
    let uvs: Option<Vec<[f32; 2]>> = reader.read_tex_coords(0).map(|t| t.into_f32().collect());
    let indices: Vec<u32> = match reader.read_indices() {
        Some(i) => i.into_u32().collect(),
        None => (0..positions.len() as u32).collect(),
    };
    if indices.is_empty() {
        return None;
    }

    let (vertices, indices) = match &normals {
        Some(normals) => {
            let vertices: Vec<Vertex> = positions
                .iter()
                .enumerate()
                .map(|(i, &position)| Vertex {
                    position,
                    normal: normals[i],
                    uv: uvs.as_ref().map_or([0.0; 2], |t| t[i]),
                })
                .collect();
            (vertices, indices)
        }
        None => flat_shaded(&positions, uvs.as_deref(), &indices),
    };
    // It is reversed AFTER flat shading: the flat normal is computed with the
    // original order (outward in local space) and the normal matrix already mirrors it correctly.
    let mut indices = indices;
    if mirrored {
        for tri in indices.chunks_exact_mut(3) {
            tri.swap(1, 2);
        }
    }
    Some(upload_mesh(device, &vertices, &indices))
}

// Reads the JSON chunk of GLB 2.0 or the .gltf document to query extensions of
// materials that the gltf crate doesn't expose directly.
fn read_gltf_json(path: &Path) -> Result<serde_json::Value, Error> {
    let bytes = std::fs::read(path)?;
    if bytes.get(0..4) == Some(b"glTF") {
        if bytes.len() < 20 { return Err("incomplete GLB header".into()); }
        let mut offset = 12usize;
        while offset + 8 <= bytes.len() {
            let length = u32::from_le_bytes(bytes[offset..offset+4].try_into()?) as usize;
            let kind = u32::from_le_bytes(bytes[offset+4..offset+8].try_into()?);
            offset += 8;
            let end = offset.checked_add(length).filter(|&e| e <= bytes.len()).ok_or("GLB chunk out of range")?;
            if kind == 0x4E4F534A {
                return Ok(serde_json::from_slice(&bytes[offset..end])?);
            }
            offset = end;
        }
        Err("the GLB contains no JSON chunk".into())
    } else {
        Ok(serde_json::from_slice(&bytes)?)
    }
}

// ------------------------------------------------------------------ Scene

impl Scene {
    /// Loads a .gltf / .glb. The scene ends up centered at the origin and scaled
    /// to radius 1, so any model fits in the initial view.
    pub fn load_gltf(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        path: &Path,
        material_layout: &wgpu::BindGroupLayout,
        object_layout: &wgpu::BindGroupLayout,
    ) -> Result<Self, Error> {
        let (doc, buffers, images) = gltf::import(path)?;
        let raw_json = read_gltf_json(path)?;
        let raw_materials = raw_json.get("materials").and_then(serde_json::Value::as_array);

        let mut loader = Loader::new(device, queue, material_layout);
        let mut materials: Vec<MaterialGpu> = doc
            .materials()
            .enumerate()
            .map(|(i, m)| {
                let raw = raw_materials.and_then(|a| a.get(i)).unwrap_or(&serde_json::Value::Null);
                loader.gltf_material(&m, &images, raw)
            })
            .collect();
        let default_material = materials.len();
        materials.push(loader.default_material());
        let texture_count = loader.cache.len();
        queue.submit(Some(loader.finish())); // genera los mipmaps

        let gltf_scene = doc
            .default_scene()
            .or_else(|| doc.scenes().next())
            .ok_or("the file contains no scene")?;

        // Helper geometry materials (e.g. 'hidden_material' of a boolean cutter).
        let mut hidden_materials: Vec<bool> = doc
            .materials()
            .map(|m| is_helper_name(m.name().unwrap_or("")))
            .collect();
        hidden_materials.push(false); // default material
        let mut collector = Collector {
            device,
            buffers: &buffers,
            default_material,
            cache: HashMap::new(),
            instances: Vec::new(),
            hidden_materials,
            skipped_helpers: Vec::new(),
            mirrored_instances: 0,
        };
        for node in gltf_scene.nodes() {
            collector.visit(node, Mat4::IDENTITY);
        }

        if !collector.skipped_helpers.is_empty() {
            println!(
                "glTF: {} helper object(s) skipped: {}",
                collector.skipped_helpers.len(),
                collector.skipped_helpers.join(", ")
            );
        }
        if collector.mirrored_instances > 0 {
            println!(
                "glTF: {} instance(s) with mirrored transform: face order corrected",
                collector.mirrored_instances
            );
        }
        println!(
            "Model loaded: {} ({} objects, {} materials, {} textures)",
            path.display(),
            collector.instances.len(),
            doc.materials().len(),
            texture_count
        );
        let mut scene = Self::from_instances(device, object_layout, materials, collector.instances)?;
        scene.name = path
            .file_name()
            .map_or_else(|| "model".to_string(), |n| n.to_string_lossy().into_owned());
        scene.source = SceneSource::Gltf(
            path.canonicalize().unwrap_or_else(|_| path.to_path_buf()),
        );
        Ok(scene)
    }

    /// Test sphere, for when there is no model to load.
    pub fn sphere(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        material_layout: &wgpu::BindGroupLayout,
        object_layout: &wgpu::BindGroupLayout,
    ) -> Self {
        let loader = Loader::new(device, queue, material_layout);
        let material = loader.make_material(
            MaterialUniform {
                base_color: [0.9, 0.55, 0.2, 1.0],
                emissive: [0.0; 4],
                specular: [1.0, 1.0, 1.0, 1.0],
                surface: [0.0, 1.5, 0.0, 0.0],
                params: [0.0, 0.35, 1.0, 0.5],
                flags: [0.0, 1.0, 0.0, 0.0],
                base_uv: [0.0, 0.0, 1.0, 1.0], base_uv_rot: [1.0, 0.0, 0.0, 0.0],
                mr_uv: [0.0, 0.0, 1.0, 1.0], mr_uv_rot: [1.0, 0.0, 0.0, 0.0],
                normal_uv: [0.0, 0.0, 1.0, 1.0], normal_uv_rot: [1.0, 0.0, 0.0, 0.0],
                occlusion_uv: [0.0, 0.0, 1.0, 1.0], occlusion_uv_rot: [1.0, 0.0, 0.0, 0.0],
                emissive_uv: [0.0, 0.0, 1.0, 1.0], emissive_uv_rot: [1.0, 0.0, 0.0, 0.0],
            },
            [&loader.white, &loader.white, &loader.flat_normal, &loader.white, &loader.white],
            false,
            false,
        );
        let (vertices, indices) = uv_sphere(32, 64);
        let mesh = upload_mesh(device, &vertices, &indices);
        let mut scene = Self::from_instances(
            device,
            object_layout,
            vec![material],
            vec![Instance {
                mesh,
                material: 0,
                world: Mat4::IDENTITY,
            }],
        )
        .expect("the sphere always has geometry");
        scene.name = "sphere".to_string();
        scene.source = SceneSource::Sphere;
        scene
    }

    /// Creates an editable primitive with simple geometry and PBR material.
    pub fn primitive(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        material_layout: &wgpu::BindGroupLayout,
        object_layout: &wgpu::BindGroupLayout,
        kind: PrimitiveKind,
    ) -> Self {
        let loader = Loader::new(device, queue, material_layout);
        let color = match kind {
            PrimitiveKind::Plane => [0.48, 0.52, 0.58, 1.0],
            PrimitiveKind::Cube => [0.82, 0.30, 0.16, 1.0],
            PrimitiveKind::Sphere => [0.18, 0.52, 0.86, 1.0],
            PrimitiveKind::Cylinder => [0.22, 0.72, 0.43, 1.0],
            PrimitiveKind::Cone => [0.86, 0.67, 0.18, 1.0],
        };
        let white = loader.white.clone();
        let flat_normal = loader.flat_normal.clone();
        let material = loader.make_material(
            MaterialUniform {
                base_color: color,
                emissive: [0.0; 4],
                specular: [1.0, 1.0, 1.0, 1.0],
                surface: [0.0, 1.5, 0.0, 0.0],
                params: [0.0, 0.58, 1.0, 0.5],
                flags: [0.0, 1.0, 0.0, 0.0],
                base_uv: [0.0, 0.0, 1.0, 1.0], base_uv_rot: [1.0, 0.0, 0.0, 0.0],
                mr_uv: [0.0, 0.0, 1.0, 1.0], mr_uv_rot: [1.0, 0.0, 0.0, 0.0],
                normal_uv: [0.0, 0.0, 1.0, 1.0], normal_uv_rot: [1.0, 0.0, 0.0, 0.0],
                occlusion_uv: [0.0, 0.0, 1.0, 1.0], occlusion_uv_rot: [1.0, 0.0, 0.0, 0.0],
                emissive_uv: [0.0, 0.0, 1.0, 1.0], emissive_uv_rot: [1.0, 0.0, 0.0, 0.0],
            },
            [&white, &white, &flat_normal, &white, &white],
            false,
            false,
        );
        queue.submit(Some(loader.finish()));

        let (vertices, indices) = match kind {
            PrimitiveKind::Plane => plane_mesh(),
            PrimitiveKind::Cube => cube_mesh(),
            PrimitiveKind::Sphere => uv_sphere(24, 48),
            PrimitiveKind::Cylinder => cylinder_mesh(32),
            PrimitiveKind::Cone => cone_mesh(32),
        };
        let mesh = upload_mesh(device, &vertices, &indices);
        let mut scene = Self::from_instances(
            device,
            object_layout,
            vec![material],
            vec![Instance { mesh, material: 0, world: Mat4::IDENTITY }],
        )
        .expect("primitives always contain triangles");
        scene.name = kind.label().to_string();
        scene.source = SceneSource::Primitive(kind);
        scene
    }

    /// Editor ground: plane + grid in two materials/draws inside a single Scene.
    /// Receives light and shadows, but is not drawn in the casters pass nor can it be selected.
    pub fn ground(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        material_layout: &wgpu::BindGroupLayout,
        object_layout: &wgpu::BindGroupLayout,
        floor_y: f32,
    ) -> Self {
        let loader = Loader::new(device, queue, material_layout);
        let white = loader.white.clone();
        let flat_normal = loader.flat_normal.clone();
        let floor_material = loader.make_material(
            MaterialUniform {
                base_color: [0.54, 0.57, 0.62, 1.0],
                emissive: [0.0; 4],
                specular: [1.0, 1.0, 1.0, 1.0],
                surface: [0.0, 1.5, 0.0, 0.0],
                params: [0.0, 0.92, 1.0, 0.5],
                flags: [0.0, 1.0, 0.0, 0.0],
                base_uv: [0.0, 0.0, 1.0, 1.0], base_uv_rot: [1.0, 0.0, 0.0, 0.0],
                mr_uv: [0.0, 0.0, 1.0, 1.0], mr_uv_rot: [1.0, 0.0, 0.0, 0.0],
                normal_uv: [0.0, 0.0, 1.0, 1.0], normal_uv_rot: [1.0, 0.0, 0.0, 0.0],
                occlusion_uv: [0.0, 0.0, 1.0, 1.0], occlusion_uv_rot: [1.0, 0.0, 0.0, 0.0],
                emissive_uv: [0.0, 0.0, 1.0, 1.0], emissive_uv_rot: [1.0, 0.0, 0.0, 0.0],
            },
            [&white, &white, &flat_normal, &white, &white],
            false,
            false,
        );
        let grid_material = loader.make_material(
            MaterialUniform {
                base_color: [0.23, 0.27, 0.33, 1.0],
                emissive: [0.0; 4],
                specular: [1.0, 1.0, 1.0, 1.0],
                surface: [0.0, 1.5, 0.0, 0.0],
                params: [0.0, 0.96, 1.0, 0.5],
                flags: [0.0, 1.0, 0.0, 0.0],
                base_uv: [0.0, 0.0, 1.0, 1.0], base_uv_rot: [1.0, 0.0, 0.0, 0.0],
                mr_uv: [0.0, 0.0, 1.0, 1.0], mr_uv_rot: [1.0, 0.0, 0.0, 0.0],
                normal_uv: [0.0, 0.0, 1.0, 1.0], normal_uv_rot: [1.0, 0.0, 0.0, 0.0],
                occlusion_uv: [0.0, 0.0, 1.0, 1.0], occlusion_uv_rot: [1.0, 0.0, 0.0, 0.0],
                emissive_uv: [0.0, 0.0, 1.0, 1.0], emissive_uv_rot: [1.0, 0.0, 0.0, 0.0],
            },
            [&white, &white, &flat_normal, &white, &white],
            false,
            false,
        );
        queue.submit(Some(loader.finish()));

        let (floor_vertices, floor_indices) = plane_mesh();
        let (grid_vertices, grid_indices) = grid_mesh();
        let instances = vec![
            Instance {
                mesh: upload_mesh(device, &floor_vertices, &floor_indices),
                material: 0,
                world: Mat4::IDENTITY,
            },
            Instance {
                mesh: upload_mesh(device, &grid_vertices, &grid_indices),
                material: 1,
                world: Mat4::IDENTITY,
            },
        ];
        let mut ground = Self::from_instances(
            device,
            object_layout,
            vec![floor_material, grid_material],
            instances,
        )
        .expect("the ground and its grid always contain geometry");
        ground.name = "Ground".to_string();
        ground.is_ground = true;
        ground.source = SceneSource::Ground;
        ground.set_transform(
            queue,
            Transform {
                // Placed below the real lowest point of the initial model.
                // The grid ends up ~0.001 units below its base.
                position: Vec3::new(0.0, floor_y - 0.0015, 0.0),
                scale: Vec3::new(10.0, 1.0, 10.0),
                ..Default::default()
            },
        );
        ground
    }

    /// Sphere that wraps the model in the world: (center, radius). Used to frame it.
    pub fn world_sphere(&self) -> (Vec3, f32) {
        self.world_sphere_with_matrix(self.transform.matrix())
    }

    pub fn world_sphere_with_matrix(&self, world: Mat4) -> (Vec3, f32) {
        let corners = aabb_corners(self.bounds.0, self.bounds.1).map(|c| world.transform_point3(c));
        let (min, max) = corners
            .iter()
            .fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(lo, hi), p| (lo.min(*p), hi.max(*p)));
        let center = (min + max) * 0.5;
        let radius = corners.iter().map(|p| p.distance(center)).fold(0.0, f32::max);
        (center, radius)
    }

    /// Distance at which a world ray hits the model (by its objects' boxes),
    /// or `None` if it misses. Used to pick a model with a click.
    pub fn pick_with_matrix(&self, origin: Vec3, dir: Vec3, world: Mat4) -> Option<f32> {
        let mut best: Option<f32> = None;
        for draw in &self.draws {
            // The ray is brought into object space; since the transformation is linear,
            // the distance `t` is still the same in the world.
            let inverse = (world * draw.local).inverse();
            let o = inverse.transform_point3(origin);
            let d = inverse.transform_vector3(dir);
            if let Some(t) = ray_aabb(o, d, draw.local_min, draw.local_max) {
                best = Some(best.map_or(t, |b| b.min(t)));
            }
        }
        best
    }

    /// Moves / rotates / scales the whole model. Rewrites each object's uniform,
    /// so it must be called only when the transformation changes (not every frame).
    pub fn set_transform(&mut self, queue: &wgpu::Queue, transform: Transform) {
        self.transform = transform;
        self.set_world_matrix(queue, transform.matrix());
    }

    /// Updates uniforms using a world matrix; `transform` stays local to the parent.
    pub fn set_world_matrix(&mut self, queue: &wgpu::Queue, world: Mat4) {
        let old = self.last_world.to_cols_array();
        let new = world.to_cols_array();
        if old.iter().zip(new.iter()).all(|(a, b)| (*a - *b).abs() <= 1.0e-6) {
            return;
        }
        self.last_world = world;
        let mut slots: Vec<ObjectSlot> = vec![<ObjectSlot as bytemuck::Zeroable>::zeroed(); self.draws.len()];
        for draw in &mut self.draws {
            let model = world * draw.local;
            slots[draw.object_slot as usize] = ObjectSlot::new(model);
            draw.center = model.transform_point3((draw.local_min + draw.local_max) * 0.5);
        }
        if let Some(buffer) = self.object_buffer.as_ref() {
            queue.write_buffer(buffer, 0, bytemuck::cast_slice(&slots));
        }
    }

    /// Logical copy of a scene reusing GPU meshes and materials (shared buffers/BindGroups).
    /// Only creates new object uniforms, needed for the independent transformation.
    pub fn duplicate_shared(&self, device: &wgpu::Device, object_layout: &wgpu::BindGroupLayout) -> Self {
        let materials = self.materials.iter().map(|m| MaterialGpu {
            bind_group: Arc::clone(&m.bind_group),
            blend: m.blend,
            double_sided: m.double_sided,
            depth_bias: m.depth_bias,
            alpha_mask: m.alpha_mask,
        }).collect();
        let slots: Vec<ObjectSlot> = self.draws.iter().map(|source| ObjectSlot::new(source.local)).collect();
        let (object_buffer, object_groups) = create_object_slots(device, object_layout, &slots);
        let mut object_groups = object_groups.into_iter();
        let draws = self.draws.iter().enumerate().map(|(slot, source)| {
            Draw {
                center: source.local.transform_point3((source.local_min + source.local_max) * 0.5),
                vertex_buffer: Arc::clone(&source.vertex_buffer),
                index_buffer: Arc::clone(&source.index_buffer),
                num_indices: source.num_indices,
                num_vertices: source.num_vertices,
                material: source.material,
                object_bind_group: object_groups.next().expect("one bind group per object"),
                object_slot: slot as u32,
                local: source.local,
                local_min: source.local_min,
                local_max: source.local_max,
                lods: Arc::clone(&source.lods),
                lod: AtomicU8::new(0),
            }
        }).collect();
        Self {
            materials,
            draws,
            first_blend: self.first_blend,
            transform: Transform::default(),
            name: self.name.clone(),
            source: self.source.clone(),
            bounds: self.bounds,
            visible: self.visible,
            is_ground: false,
            parent: None,
            last_world: Mat4::IDENTITY,
            object_buffer,
        }
    }

    /// Empty hierarchy node: draws no geometry and only contributes a parent transformation.
    pub fn empty(name: impl Into<String>) -> Self {
        Self {
            materials: Vec::new(),
            draws: Vec::new(),
            first_blend: 0,
            transform: Transform::default(),
            name: name.into(),
            source: SceneSource::Empty,
            bounds: (Vec3::ZERO, Vec3::ZERO),
            visible: true,
            is_ground: false,
            parent: None,
            last_world: Mat4::IDENTITY,
            object_buffer: None,
        }
    }

    fn from_instances(
        device: &wgpu::Device,
        object_layout: &wgpu::BindGroupLayout,
        materials: Vec<MaterialGpu>,
        instances: Vec<Instance>,
    ) -> Result<Self, Error> {
        if instances.is_empty() {
            return Err("the file contains no meshes with triangles".into());
        }

        // Bounding box of each instance, in the world.
        let world_boxes: Vec<(Vec3, Vec3)> = instances
            .iter()
            .map(|inst| {
                let (mut lo, mut hi) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
                for corner in aabb_corners(inst.mesh.min, inst.mesh.max) {
                    let p = inst.world.transform_point3(corner);
                    lo = lo.min(p);
                    hi = hi.max(p);
                }
                (lo, hi)
            })
            .collect();
        // Isolated objects keep existing and being drawn, but don't count toward
        // centering, scaling or framing the model.
        let framing_keep = framing_mask(&world_boxes);
        let isolated = framing_keep.iter().filter(|k| !**k).count();
        let (mut min, mut max) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
        for ((lo, hi), keep) in world_boxes.iter().zip(&framing_keep) {
            if *keep {
                min = min.min(*lo);
                max = max.max(*hi);
            }
        }
        if isolated > 0 {
            println!("Framing: {isolated} isolated object(s) excluded from the center and radius computation");
        }
        let center = (min + max) * 0.5;
        let radius = ((max - min).length() * 0.5).max(1e-6);
        let normalize = Mat4::from_scale(Vec3::splat(1.0 / radius)) * Mat4::from_translation(-center);

        // A single uniform buffer for all the model's objects (see `create_object_slots`).
        let slots: Vec<ObjectSlot> = instances
            .iter()
            .map(|inst| ObjectSlot::new(normalize * inst.world))
            .collect();
        let (object_buffer, object_groups) = create_object_slots(device, object_layout, &slots);
        let mut object_groups = object_groups.into_iter();

        let mut draws: Vec<Draw> = instances
            .into_iter()
            .enumerate()
            .map(|(slot, inst)| {
                let model = normalize * inst.world;
                Draw {
                    center: model.transform_point3((inst.mesh.min + inst.mesh.max) * 0.5),
                    local: model,
                    local_min: inst.mesh.min,
                    local_max: inst.mesh.max,
                    object_slot: slot as u32,
                    vertex_buffer: inst.mesh.vertex_buffer,
                    index_buffer: inst.mesh.index_buffer,
                    num_indices: inst.mesh.num_indices,
                    num_vertices: inst.mesh.num_vertices,
                    material: inst.material,
                    object_bind_group: object_groups.next().expect("one bind group per instance"),
                    lods: inst.mesh.lods,
                    lod: AtomicU8::new(0),
                }
            })
            .collect();

        // Bounding box of the whole model, already normalized (to draw the selection).
        let (mut bounds_min, mut bounds_max) = (Vec3::INFINITY, Vec3::NEG_INFINITY);
        for (draw, keep) in draws.iter().zip(&framing_keep) {
            if !*keep {
                continue;
            }
            for corner in aabb_corners(draw.local_min, draw.local_max) {
                let p = draw.local.transform_point3(corner);
                bounds_min = bounds_min.min(p);
                bounds_max = bounds_max.max(p);
            }
        }

        // Opaque first, grouped by pipeline and material to minimize state changes.
        draws.sort_by_key(|d| {
            let m = &materials[d.material];
            (m.blend, m.double_sided, d.material)
        });
        let first_blend = draws.partition_point(|d| !materials[d.material].blend);

        Ok(Self {
            materials,
            draws,
            first_blend,
            transform: Transform::default(),
            name: String::new(),
            source: SceneSource::Sphere,
            bounds: (bounds_min, bounds_max),
            visible: true,
            is_ground: false,
            parent: None,
            last_world: Mat4::IDENTITY,
            object_buffer,
        })
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    /// The duplicated vertices of the seam and the poles must have IDENTICAL positions:
    /// with `sin(TAU)`/`sin(PI)` in f32 they differed ~1e-7 and the shadow map left gaps.
    #[test]
    fn sphere_has_no_gaps_at_seam_or_poles() {
        let (slices, stacks) = (32u32, 16u32);
        let (vertices, _) = uv_sphere(stacks, slices);
        let row = (slices + 1) as usize;
        for i in 0..=stacks as usize {
            assert_eq!(vertices[i * row].position, vertices[i * row + slices as usize].position, "seam row {i}");
        }
        for j in 0..=slices as usize {
            assert_eq!(vertices[0].position, vertices[j].position, "north pole column {j}");
            let last = stacks as usize * row;
            assert_eq!(vertices[last].position, vertices[last + j].position, "south pole column {j}");
        }
    }

    #[test]
    fn cylinder_and_cone_close_without_gaps() {
        let segments = 24u32;
        let (cyl, _) = cylinder_mesh(segments);
        let last = segments as usize * 2;
        assert_eq!(cyl[0].position, cyl[last].position);
        assert_eq!(cyl[1].position, cyl[last + 1].position);
        let (cone, _) = cone_mesh(segments);
        // p1 of the last face = p0 of the first.
        assert_eq!(cone[(segments as usize - 1) * 3 + 2].position, cone[0].position);
    }
}