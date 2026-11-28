mod bloom;
mod camera;
mod font;
mod gizmo;
mod ibl;
mod lod;
mod model;
mod settings;
mod sky;
mod texture;
mod timing;

use std::{
    collections::HashSet,
    fs,
    path::{Path, PathBuf},
    sync::{atomic::Ordering as AtomicOrdering, Arc},
    time::{Duration, Instant, SystemTime},
};

use bloom::{BloomPipelines, BloomTargets};
use camera::OrbitCamera;
use glam::{Mat4, Quat, Vec2, Vec3};
use gizmo::{Gizmo, GizmoMode as EditMode, GizmoView};
use ibl::{EnvSource, Ibl};
use model::{PrimitiveKind, Scene, SceneSource, Transform};
use settings::{SettingsAction, SettingsOverlay, SettingsValues, StatsOverlay, StatsRow};
use sky::Sky;
use timing::{FrameLimiter, FrameStats, FrameTimer};
use wgpu::util::DeviceExt;
use winit::{
    application::ApplicationHandler,
    event::{ElementState, MouseButton, WindowEvent},
    event_loop::{ActiveEventLoop, ControlFlow, EventLoop},
    keyboard::{KeyCode, PhysicalKey},
    window::{Window, WindowId},
};

const DEPTH_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Depth32Float;
/// The scene is drawn in HDR; tone mapping is done by post.wgsl at the end.
const HDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Compact selection mask: we only need a binary channel.
const SELECTION_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R8Unorm;
/// F0 RGB + perceptual roughness (4 bytes/pixel) so that SSR respects the GLB material.
pub(crate) const SSR_MATERIAL_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
/// AO at half resolution: a single channel is enough (1 = no occlusion).
const AO_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::R8Unorm;
/// SSR reflections at half resolution: RGB = reflection·k, A = k.
const SSR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// LDR composite encoded in gamma 2.2; read by the final FXAA pass.
const LDR_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba8Unorm;
/// 1x1 target of the average luminance (auto exposure).
const EXPOSURE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Samples per pixel. 1 disables MSAA and avoids the extra 4x cost on modest GPUs.
// Modest GPUs: 1x rendering by default to prioritize FPS.
// Antialiasing can be added later as a configurable option (2x/4x).
const MSAA_SAMPLES: u32 = 1;
/// Internal rendering scales. The window and the gizmo keep their native resolution.
/// F6 lets you compare quality/performance without resizing the window.
const RENDER_SCALES: [f32; 3] = [1.0, 0.75, 0.5];
/// Available shadow map resolutions. 1024 offers a good balance on modest GPUs.
const SHADOW_RESOLUTIONS: [u32; 3] = [512, 1024, 2048];
/// The map is framed on what the camera sees, not on the whole scene: this way each texel
/// covers less world and nearby shadows look sharp. Maximum framed distance,
/// capped so that a huge scene doesn't leave few texels per meter again.
/// The minimum used to be 25 m: with the camera close to a small object each texel measured ~2 cm and
/// the bias (measured in texels) left a strip without shadow next to the contact. Now
/// the framing follows `view_span` almost always and the texel is ~3x finer when getting close.
const SHADOW_FIT_MIN_DISTANCE: f32 = 6.0;
const SHADOW_FIT_MAX_DISTANCE: f32 = 250.0;
/// How much the camera has to move (fraction of the framing size) to redo it.
/// Without this the map would be rebuilt every frame even if the framing were still fine as is.
const SHADOW_FIT_MOVE_FRACTION: f32 = 0.10;
/// Two cascades in the same texture (one layer each). The near cascade's cutoff is measured from
/// the camera as a multiple of the distance to the target: this way the subject being looked at stays inside
/// the fine map (in a large scene, the near texel can be several times finer) and the
/// far one keeps the complete framing, losing nothing compared to a single map.
const SHADOW_NEAR_SPLIT_EYE_FACTOR: f32 = 1.25;
/// Cutoff limits as a fraction of the total framing: the far cascade always contributes the rest.
const SHADOW_NEAR_SPLIT_MIN_FRACTION: f32 = 0.15;
const SHADOW_NEAR_SPLIT_MAX_FRACTION: f32 = 0.95;
/// The far cascade starts before the cutoff (fraction of the cutoff) to overlap with the near one:
/// without overlap, the resolution change when crossing the cutoff would look like a seam.
const SHADOW_CASCADE_OVERLAP: f32 = 0.3;
/// Blend band between cascades, as a fraction of the cutoff.
const SHADOW_CASCADE_BLEND: f32 = 0.12;
const SHADOW_DEFAULT_QUALITY: usize = 1;
/// Shadow bias measured in map TEXELS (not in NDC): it is converted to depth with the
/// current framing. In NDC it grew as the camera moved away (0.0012 x ~500 m of range) and the shadow
/// started detached from the object. In a shadow map the bias translates into a gap of
/// `bias / sin(sun elevation)`; that's why here it stays below 1 texel and the
/// anti-acne work is done by the normal offset.
const SHADOW_BIASES: [f32; 3] = [0.1, 0.2, 0.4];
const SHADOW_SLOPE_BIASES: [f32; 3] = [0.25, 0.5, 1.0];
/// Offset of the sampling point along the vertex normal, in texels: removes
/// the acne on curved surfaces with very little depth bias (tight contact).
const SHADOW_NORMAL_OFFSET_TEXELS: f32 = 0.5;
const SHADOW_STRENGTH: f32 = 0.82;
const SUN_INTENSITY_SCALES: [f32; 4] = [0.5, 1.0, 1.5, 2.0];
const TITLE: &str = "Rust Engine Editor Sample";
/// Maximum error (in screen pixels) tolerated when using an LOD level:
/// how far a vertex can move relative to the full mesh. With 1.0 the change
/// is barely noticeable. It is the BASE tolerance: at runtime it is divided by the multiplier of
/// distance (`settings::LOD_DISTANCE_SCALES`), which is changed from Settings (F1) or with
/// `[` (LOD closer, more performance) and `]` (LOD farther, more quality).
const LOD_ERROR_PIXELS: f32 = 1.0;
/// Density LOD: minimum area (px²) that an object's average triangle must have on screen.
/// With less, the LOD level is lowered even if the error exceeds `LOD_ERROR_PIXELS`. Raise the value for
/// more performance (more aggressive), lower it for more quality; 0 disables it.
const LOD_MIN_TRI_PIXELS: f32 = 3.0;
/// Maximum error (px) that the density LOD may introduce: keeps the shape from falling apart.
/// It used to be 3.0: on thin meshes (grass) it tripled the visible deformation. 2.0 still leaves
/// margin over the normal tolerance (1 px) without the object breaking down.
const LOD_DENSITY_MAX_ERROR_PIXELS: f32 = 2.0;
const LOD_PIXELS_MIN: f32 = 0.05;
const LOD_PIXELS_MAX: f32 = 64.0;
/// The shadow map tolerates more error than the final image: the LOD tolerance
/// (the LOD distance one) is multiplied by this factor, measured in shadow map texels.
const SHADOW_LOD_TEXEL_FACTOR: f32 = 1.5;
const SCENE_FILE_NAME: &str = "scene.vscene";
/// Default folder of named scenes (File > Save as...).
const SCENES_DIR: &str = "scenes";
const EXPOSURE: f32 = 1.0;
/// Auto exposure: the key (target average luminance) is chosen in F1 > Image. The
/// pipeline is already display-referred (exposure 1.0 ≈ correct image), so the key goes
/// close to the average luminance of a normal scene and dark or very bright scenes
/// correct themselves. It is measured in `exposure.wgsl` (logarithmic mean of geometry only).
/// The engine is already display-referred: with 1.0 the image is the correct one. That's why the
/// auto exposure is a RELATIVE and bounded correction (0.4x .. 2.5x), not the full photographic
/// curve: without limits, having the sun in frame left everything else dark.
const AUTO_EXPOSURE_MIN: f32 = 0.40;
const AUTO_EXPOSURE_MAX: f32 = 2.50;
/// Adaptation time constant, in seconds: slower than a real camera (0.3 s)
/// because here the scene's light doesn't change when looking elsewhere, only the framing does.
/// 0 would make it instantaneous and the flicker would return when moving the camera.
const AUTO_EXPOSURE_TAU: f32 = 0.80;
/// How many seconds apart the exposure is measured at most. The measurement is a single fragment
/// with ~2,000 reads, and the adaptation lasts ~0.8 s: measuring more than 60 times per second is not
/// noticeable and at 500 fps it cost one measurement per frame. The adaptation's `dt` is the accumulated one.
const EXPOSURE_MEASURE_INTERVAL: f32 = 1.0 / 60.0;
const AUTO_EXPOSURE_KEY_DEFAULT: usize = 2;
const AUTO_EXPOSURE_STRENGTH_DEFAULT: usize = 2;

/// Uniform of the exposure pass (16 B).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct ExposureUniform {
    dt: f32,
    tau: f32,
    _padding: [f32; 2],
}

/// Sun shafts (god rays) at half resolution.
const RAYS_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Width of the lobe around the sun, on screen: smaller = more concentrated shaft.
const RAYS_LOBE: f32 = 0.055;

/// Uniform de `godrays.wgsl` (16 B).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct RaysUniform {
    /// Sun position in screen UV (may fall outside 0..1).
    sun_screen: [f32; 2],
    /// Final intensity; 0 = off, sun behind the camera or below the horizon.
    strength: f32,
    /// Width of the lobe around the sun.
    lobe: f32,
}

// ---- Post-processing and ambient effects (toggled with B / N / K and from the VIEW menu) ----
/// How much bloom is added to the image (before tone mapping). 0.05 subtle, 0.15 strong.
const BLOOM_INTENSITIES: [f32; 6] = [0.0, 0.025, 0.05, 0.08, 0.12, 0.18];
/// Darkening of the corners (0 = none, 1 = maximum).
const VIGNETTE_STRENGTHS: [f32; 6] = [0.0, 0.15, 0.25, 0.35, 0.50, 0.70];
/// Fog density per scene unit; raise it if your scene is large.
const FOG_DENSITIES: [f32; 6] = [0.001, 0.0025, 0.005, 0.008, 0.012, 0.020];
/// How much the fog thins with height (0 = uniform).
const FOG_HEIGHT_FALLOFFS: [f32; 6] = [0.0, 0.10, 0.20, 0.35, 0.50, 0.75];
/// The sun (directional light). Azimuth: rotation around Y in degrees (0 = rises toward +Z,
/// 90 = toward +X). Elevation: degrees above the horizon (90 = straight overhead).
const SUN_AZIMUTH_DEG: f32 = 40.0;
const SUN_ELEVATION_DEG: f32 = 35.0;
/// If nonzero, the sun goes around the scene (degrees per second).
/// Useful to see how the model is lit from all sides.
const SUN_ORBIT_DEG_PER_SEC: f32 = 0.0;
const SUN_COLOR: [f32; 3] = [1.0, 0.96, 0.9];
/// Sun irradiance. ~3 leaves an albedo of 1 at almost 1 when facing the sun head-on.
/// 0 = off (and the solar disc of the procedural sky also disappears).
const SUN_INTENSITY: f32 = 3.0;
const TONE_MODES: [&str; 3] = ["ACES", "Khronos Neutral", "None"];
/// Skybox brightness multiplier (panorama or procedural).
const SKY_INTENSITY: f32 = 1.0;
/// Rotation of the panorama around the Y axis, in radians.
const SKY_ROTATION: f32 = 0.0;
/// How much light the environment gives to objects (diffuse and reflections), relative to what is seen in the background.
const IBL_INTENSITY: f32 = 1.0;
/// Procedural sky colors (linear). Without a panorama, the IBL is baked from them.
const SKY_AMBIENT: [f32; 4] = [0.35, 0.40, 0.50, 1.0];
const GROUND_AMBIENT: [f32; 4] = [0.12, 0.10, 0.08, 1.0];

// ---- Model editing ----
// Controls (besides the camera's):
//   - Right click: Create menu (Empty group and primitives)
//   - Middle click + drag: pan the camera; wheel: zoom
//   - File > Import model or Ctrl+I: opens a GLB/GLTF picker; also supports dragging
//   - Click on a model: select it (its visible outline is highlighted); click on empty space: deselect
//   - Double click on a model: center the camera on it
//   - Gizmo with the mouse: drag arrows (move), rings (rotate) or cubes (scale per axis);
//     the center square moves on screen / uniform scale
//   - Tab: select the next model      Del: delete the selected one
//   - 1 / 2 / 3: Move / Rotate / Scale mode   0: reset rotation and scale
//   - Arrow keys and PgUp/PgDn act according to the mode:
//       Move:   ←/→ right-left, ↑/↓ forward-back (relative to the camera), PgUp/PgDn up-down
//       Rotate: ←/→ turn (Y axis), ↑/↓ tilt, PgUp/PgDn roll
//       Scale:  ↑/PgUp enlarge, ↓/PgDn shrink (uniform)
//   - Shift: 4x faster    Ctrl: 5x slower
//   - F1: opens/closes the graphics settings panel; the hierarchy stays docked on the right
//   - In HIERARCHY: select, ON/OFF visibility, + create, F2 rename
//   - P on a row: make the selected object a child of that row; U: remove parent
//   - Ctrl+S / Ctrl+O: save / load scene.vscene in the project root
//   - Shift+D: duplicate    Ctrl+Z / Ctrl+Y: undo / redo
//   - F6: internal render scale (100% / 75% / 50%), without changing the window size
/// World units per second.
const MOVE_SPEED: f32 = 1.5;
const ROTATE_SPEED_DEG: f32 = 90.0;
/// The scale changes exponentially: 1.0 = it is multiplied by e every second.
const SCALE_RATE: f32 = 1.0;
const FAST_MULTIPLIER: f32 = 4.0;
const SLOW_MULTIPLIER: f32 = 0.2;
const MIN_SCALE: f32 = 0.01;
const MAX_SCALE: f32 = 100.0;

/// A click that moves less than this (in pixels) selects; more than that is a camera drag.
const CLICK_TOLERANCE: f32 = 4.0;
/// Two consecutive clicks closer than this (in time and in pixels) are a double click.
const DOUBLE_CLICK_TIME: Duration = Duration::from_millis(400);
const DOUBLE_CLICK_DISTANCE: f32 = 6.0;

/// group(0) of the scene shaders. All vec4 / mat4: explicit alignment (304 bytes).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct FrameUniform {
    view_proj: [[f32; 4]; 4],
    camera_pos: [f32; 4],
    /// xyz = direction TOWARD the light (normalized).
    sun_dir: [f32; 4],
    /// rgb = color, w = intensity.
    sun_color: [f32; 4],
    sky_ambient: [f32; 4],
    ground_ambient: [f32; 4],
    /// To reconstruct the view direction in sky.wgsl.
    inv_view_proj: [[f32; 4]; 4],
    /// Directional light matrix of the near cascade.
    light_view_proj: [[f32; 4]; 4],
    /// Light matrix of the far cascade.
    light_view_proj_far: [[f32; 4]; 4],
    /// x = enabled, y = bias (near), z = slope bias (near), w = shadow intensity.
    shadow_params: [f32; 4],
    /// x = map texel in world (near), y = distance of the cutoff between cascades (world),
    /// z = normal offset near (world), w = the same for the far cascade.
    shadow_texel: [f32; 4],
    /// x = bias (far), y = slope bias (far), z = blend band (fraction of the cutoff), w = 0.
    shadow_params_far: [f32; 4],
    /// x = density, y = height falloff, z = fog enabled.
    fog_params: [f32; 4],
}

/// post.wgsl uniform (208 bytes; includes camera matrices for SSR).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct PostUniform {
    exposure: f32,
    mode: u32,
    output_width: u32,
    output_height: u32,
    selection_enabled: u32,
    fxaa_enabled: u32,
    /// bit 0 = dithering, bit 1 = vignette, bit 2 = bloom.
    effects: u32,
    bloom_intensity: f32,
    vignette: f32,
    ssao_strength: f32,
    ssao_radius: f32,
    ssao_enabled: u32,
    ssao_quality: u32,
    ssr_enabled: u32,
    ssr_quality: u32,
    _padding: [u32; 1],
    view_proj: [[f32; 4]; 4],
    inv_view_proj: [[f32; 4]; 4],
    /// 1 = auto exposure; 0 = manual `exposure` factor.
    auto_exposure: u32,
    /// Target average luminance (reference gray).
    exposure_key: f32,
    exposure_min: f32,
    exposure_max: f32,
    /// How much of the deviation is corrected: 1 = all, 0.5 = half (less lurching).
    exposure_strength: f32,
    _padding_exposure: [f32; 3],
}

fn create_target_view(
    device: &wgpu::Device,
    width: u32,
    height: u32,
    format: wgpu::TextureFormat,
    samples: u32,
    usage: wgpu::TextureUsages,
    label: &str,
) -> wgpu::TextureView {
    device
        .create_texture(&wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: samples,
            dimension: wgpu::TextureDimension::D2,
            format,
            usage,
            view_formats: &[],
        })
        .create_view(&wgpu::TextureViewDescriptor::default())
}

/// Targets that depend on the window size.
struct Targets {
    depth: wgpu::TextureView,
    /// Own HDR texture (needed to copy the background before the glass).
    _hdr_texture: wgpu::Texture,
    /// HDR where the scene is drawn and which the post-process pass reads.
    hdr: wgpu::TextureView,
    /// Copy of the opaque scene that transmissive materials sample.
    _scene_copy_texture: wgpu::Texture,
    scene_copy: wgpu::TextureView,
    scene_copy_sampler: wgpu::Sampler,
    /// F0 RGB + roughness of the visible material, written in the same geometry pass.
    ssr_material: wgpu::TextureView,
    /// Mask of visible pixels of the selected object (0 = rest, 1 = selected).
    selection_mask: wgpu::TextureView,
    /// Ambient occlusion at half resolution (1 = no occlusion).
    ao: wgpu::TextureView,
    /// SSR reflections at half resolution (RGB = reflection·k, A = k).
    ssr: wgpu::TextureView,
    /// Composite LDR (gamma 2.2) que lee el pase final de FXAA.
    ldr: wgpu::TextureView,
    /// Bloom chain (half resolution and below).
    bloom: BloomTargets,
    /// Real internal resolution of the targets (may be lower than the window).
    width: u32,
    height: u32,
    /// Adapted luminance of the frame (1x1) and copy of the previous frame's: the temporal
    /// adaptation reads one and writes the other (the target is never read in the same pass).
    exposure: wgpu::TextureView,
    exposure_texture: wgpu::Texture,
    exposure_prev_texture: wgpu::Texture,
    /// Bind group of the exposure pass: HDR + depth + previous measurement.
    exposure_bind_group: wgpu::BindGroup,
    /// Sun shafts: sky mask (half res) and blurred result (half res).
    rays_mask: wgpu::TextureView,
    rays: wgpu::TextureView,
    rays_mask_bind_group: wgpu::BindGroup,
    rays_blur_bind_group: wgpu::BindGroup,
    /// Composite bind group: includes AO and SSR at half resolution.
    post_bind_group: wgpu::BindGroup,
    /// Bind group of the AO/SSR passes: does NOT include the textures they write to.
    trace_bind_group: wgpu::BindGroup,
    final_bind_group: wgpu::BindGroup,
}

impl Targets {
    fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        config: &wgpu::SurfaceConfiguration,
        post_layout: &wgpu::BindGroupLayout,
        post_trace_layout: &wgpu::BindGroupLayout,
        exposure_layout: &wgpu::BindGroupLayout,
        exposure_uniform: &wgpu::Buffer,
        rays_layout: &wgpu::BindGroupLayout,
        rays_uniform: &wgpu::Buffer,
        post_final_layout: &wgpu::BindGroupLayout,
        post_buffer: &wgpu::Buffer,
        bloom_pipelines: &BloomPipelines,
        render_scale: f32,
    ) -> Self {
        let width = ((config.width as f32 * render_scale).round() as u32).max(1);
        let height = ((config.height as f32 * render_scale).round() as u32).max(1);
        let depth = create_target_view(
            device,
            width,
            height,
            DEPTH_FORMAT,
            MSAA_SAMPLES,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            "depth",
        );
        let hdr_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("hdr color"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: HDR_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC,
            view_formats: &[],
        });
        let hdr = hdr_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let scene_copy_texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("opaque scene color for transmission"),
            size: wgpu::Extent3d { width, height, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: HDR_FORMAT,
            usage: wgpu::TextureUsages::COPY_DST | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let scene_copy = scene_copy_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let scene_copy_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("scene transmission sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            ..Default::default()
        });
        let ssr_material = create_target_view(
            device,
            width,
            height,
            SSR_MATERIAL_FORMAT,
            1,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            "SSR material properties",
        );
        let selection_mask = create_target_view(
            device,
            width,
            height,
            SELECTION_FORMAT,
            1,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            "selection mask",
        );
        // AO and SSR are evaluated at half resolution: four times fewer pixels.
        let half_width = width.div_ceil(2);
        let half_height = height.div_ceil(2);
        let ao = create_target_view(
            device,
            half_width,
            half_height,
            AO_FORMAT,
            1,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            "screen-space AO (half res)",
        );
        let ssr = create_target_view(
            device,
            half_width,
            half_height,
            SSR_FORMAT,
            1,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            "screen-space reflections (half res)",
        );
        // Sun shafts: sky mask and blurred result, both at half resolution.
        let rays_mask = create_target_view(
            device,
            half_width,
            half_height,
            RAYS_FORMAT,
            1,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            "sun rays mask (half res)",
        );
        let rays = create_target_view(
            device,
            half_width,
            half_height,
            RAYS_FORMAT,
            1,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            "sun rays (half res)",
        );
        // The mask pass binds the output at binding 4 (never itself).
        let rays_mask_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rays mask bind group"),
            layout: rays_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&hdr),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&depth),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: rays_uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&bloom_pipelines.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&rays),
                },
            ],
        });
        // The blur pass binds the mask at 4 and writes to `rays`.
        let rays_blur_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("rays blur bind group"),
            layout: rays_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&hdr),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&depth),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: rays_uniform.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&bloom_pipelines.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::TextureView(&rays_mask),
                },
            ],
        });
        // The composite writes at window resolution: FXAA needs final pixels.
        let ldr = create_target_view(
            device,
            config.width,
            config.height,
            LDR_FORMAT,
            1,
            wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            "ldr composite",
        );
        let bloom = BloomTargets::new(device, bloom_pipelines, &hdr, width, height);
        // Auto exposure: adapted luminance in a 1x1 target (and its previous copy).
        let exposure_desc = |label: &'static str| wgpu::TextureDescriptor {
            label: Some(label),
            size: wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: EXPOSURE_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT
                | wgpu::TextureUsages::TEXTURE_BINDING
                | wgpu::TextureUsages::COPY_SRC
                | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        };
        // 1.0 in f16 x4: neutral measurement so the first frame doesn't start black.
        let exposure_initial: [u16; 4] = [0x3C00; 4];
        let exposure_texture = device.create_texture_with_data(
            queue,
            &exposure_desc("exposure average (1x1)"),
            wgpu::util::TextureDataOrder::LayerMajor,
            bytemuck::cast_slice(&exposure_initial),
        );
        let exposure_prev_texture = device.create_texture_with_data(
            queue,
            &exposure_desc("exposure average previous (1x1)"),
            wgpu::util::TextureDataOrder::LayerMajor,
            bytemuck::cast_slice(&exposure_initial),
        );
        let exposure = exposure_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let exposure_prev = exposure_prev_texture.create_view(&wgpu::TextureViewDescriptor::default());
        let exposure_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("exposure source bind group"),
            layout: exposure_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&hdr),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&depth),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&exposure_prev),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: exposure_uniform.as_entire_binding(),
                },
            ],
        });
        let post_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("post bind group"),
            layout: post_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&hdr),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: post_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&selection_mask),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::TextureView(bloom.output()),
                },
                wgpu::BindGroupEntry {
                    binding: 4,
                    resource: wgpu::BindingResource::Sampler(&bloom_pipelines.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&depth),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(&ssr_material),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(&ao),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(&ssr),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::TextureView(&exposure),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: wgpu::BindingResource::TextureView(&rays),
                },
            ],
        });
        let trace_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("post trace bind group"),
            layout: post_trace_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&hdr),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: post_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 5,
                    resource: wgpu::BindingResource::TextureView(&depth),
                },
                wgpu::BindGroupEntry {
                    binding: 6,
                    resource: wgpu::BindingResource::TextureView(&ssr_material),
                },
                wgpu::BindGroupEntry {
                    binding: 7,
                    resource: wgpu::BindingResource::TextureView(&hdr),
                },
                wgpu::BindGroupEntry {
                    binding: 8,
                    resource: wgpu::BindingResource::TextureView(&hdr),
                },
                wgpu::BindGroupEntry {
                    binding: 9,
                    resource: wgpu::BindingResource::TextureView(&exposure),
                },
                wgpu::BindGroupEntry {
                    binding: 10,
                    resource: wgpu::BindingResource::TextureView(&rays),
                },
            ],
        });
        let final_bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("final bind group"),
            layout: post_final_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: post_buffer.as_entire_binding(),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&ldr),
                },
            ],
        });
        Self {
            depth,
            _hdr_texture: hdr_texture,
            hdr,
            _scene_copy_texture: scene_copy_texture,
            scene_copy,
            scene_copy_sampler,
            ssr_material,
            selection_mask,
            ao,
            ssr,
            exposure,
            exposure_texture,
            exposure_prev_texture,
            exposure_bind_group,
            rays_mask,
            rays,
            rays_mask_bind_group,
            rays_blur_bind_group,
            ldr,
            bloom,
            width,
            height,
            post_bind_group,
            trace_bind_group,
            final_bind_group,
        }
    }
}


/// Bind group 0 shared by the PBR shader and the skybox.
/// The PBR shader also uses the scene's HDR copy for transmission; the skybox only consumes the frame.
fn create_frame_bind_group(
    device: &wgpu::Device,
    layout: &wgpu::BindGroupLayout,
    frame_buffer: &wgpu::Buffer,
    shadow_view: &wgpu::TextureView,
    shadow_sampler: &wgpu::Sampler,
    scene_copy: &wgpu::TextureView,
    scene_copy_sampler: &wgpu::Sampler,
) -> wgpu::BindGroup {
    device.create_bind_group(&wgpu::BindGroupDescriptor {
        label: Some("frame + shadow bind group"),
        layout,
        entries: &[
            wgpu::BindGroupEntry {
                binding: 0,
                resource: frame_buffer.as_entire_binding(),
            },
            wgpu::BindGroupEntry {
                binding: 1,
                resource: wgpu::BindingResource::TextureView(shadow_view),
            },
            wgpu::BindGroupEntry {
                binding: 2,
                resource: wgpu::BindingResource::Sampler(shadow_sampler),
            },
            wgpu::BindGroupEntry {
                binding: 3,
                resource: wgpu::BindingResource::TextureView(scene_copy),
            },
            wgpu::BindGroupEntry {
                binding: 4,
                resource: wgpu::BindingResource::Sampler(scene_copy_sampler),
            },
        ],
    })
}

/// Depth map of the light. The texture is kept alongside its view.
struct ShadowTarget {
    _texture: wgpu::Texture,
    /// D2Array view with the two cascades: the one the PBR shader samples.
    view: wgpu::TextureView,
    /// One D2 view per cascade, as the attachment of each shadow pass.
    layer_views: [wgpu::TextureView; 2],
}

impl ShadowTarget {
    fn new(device: &wgpu::Device, resolution: u32) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("directional shadow map (2 cascades)"),
            size: wgpu::Extent3d {
                width: resolution,
                height: resolution,
                depth_or_array_layers: 2,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: DEPTH_FORMAT,
            usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor {
            label: Some("view of the two cascades"),
            dimension: Some(wgpu::TextureViewDimension::D2Array),
            ..Default::default()
        });
        let layer_view = |layer: u32| {
            texture.create_view(&wgpu::TextureViewDescriptor {
                label: Some("view of one cascade"),
                dimension: Some(wgpu::TextureViewDimension::D2),
                base_array_layer: layer,
                array_layer_count: Some(1),
                ..Default::default()
            })
        };
        let layer_views = [layer_view(0), layer_view(1)];
        Self { _texture: texture, view, layer_views }
    }
}

/// Minimum capacity (in instances) of the instance buffer; grows in powers of 2.
const INSTANCE_BUFFER_MIN: usize = 1024;

fn create_instance_buffer(device: &wgpu::Device, capacity: usize) -> wgpu::Buffer {
    device.create_buffer(&wgpu::BufferDescriptor {
        label: Some("instance buffer"),
        size: (capacity * std::mem::size_of::<model::InstanceRaw>()) as u64,
        usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
        mapped_at_creation: false,
    })
}

/// An instanced draw call: all the visible copies of the same mesh that share
/// material, pipeline and LOD level (the instances are contiguous in the instance buffer).
struct InstanceBatch {
    /// Any one object of the group: contributes the mesh buffers and the material.
    scene_index: usize,
    draw_index: usize,
    /// LOD level shared by the whole group.
    lod: u8,
    /// First instance in the buffer and count.
    first: u32,
    count: u32,
}

/// Shadow pass variants: `mask * 2 + double_sided` (see `MaterialGpu::shadow_pipeline_index`).
/// Opaque materials use a pipeline WITHOUT a fragment shader: this way the GPU uses its
/// pure depth path (fixed function, without invoking any pixel shader). Only `alphaMode: MASK`
/// needs a fragment shader, for the `discard` of leaves, grilles and cards.
/// `instanced` uses `vs_shadow_instanced` (per-instance matrix in vertex buffer 1).
fn create_shadow_pipelines(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    layout: &wgpu::PipelineLayout,
    instanced: bool,
) -> [wgpu::RenderPipeline; 4] {
    let plain_buffers = [model::Vertex::layout()];
    let instanced_buffers = [model::Vertex::layout(), model::InstanceRaw::layout()];
    let vertex_buffers: &[wgpu::VertexBufferLayout] = if instanced { &instanced_buffers } else { &plain_buffers };
    let make = |alpha_mask: bool, double_sided: bool| {
        device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some(if instanced { "directional shadow pipeline (instanced)" } else { "directional shadow pipeline" }),
            layout: Some(layout),
            vertex: wgpu::VertexState {
                module: shader,
                entry_point: Some(if instanced { "vs_shadow_instanced" } else { "vs_shadow" }),
                compilation_options: Default::default(),
                buffers: vertex_buffers,
            },
            fragment: if alpha_mask {
                Some(wgpu::FragmentState {
                    module: shader,
                    entry_point: Some("fs_shadow"),
                    compilation_options: Default::default(),
                    targets: &[],
                })
            } else {
                None
            },
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                cull_mode: if double_sided { None } else { Some(wgpu::Face::Back) },
                ..Default::default()
            },
            depth_stencil: Some(wgpu::DepthStencilState {
                format: DEPTH_FORMAT,
                depth_write_enabled: true,
                depth_compare: wgpu::CompareFunction::LessEqual,
                stencil: wgpu::StencilState::default(),
                bias: wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 2.0,
                    clamp: 0.0,
                },
            }),
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        })
    };
    [make(false, false), make(false, true), make(true, false), make(true, true)]
}

/// Scene pipeline. The index in the array is `blend * 2 + double_sided`
/// (see `MaterialGpu::pipeline_index`).
fn create_scene_pipeline(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    layout: &wgpu::PipelineLayout,
    double_sided: bool,
    blend: bool,
    depth_bias: bool,
    write_ssr_material: bool,
    instanced: bool,
) -> wgpu::RenderPipeline {
    // With instancing there is a second vertex buffer (slot 1) with each instance's matrix.
    let plain_buffers = [model::Vertex::layout()];
    let instanced_buffers = [model::Vertex::layout(), model::InstanceRaw::layout()];
    let vertex_buffers: &[wgpu::VertexBufferLayout] = if instanced { &instanced_buffers } else { &plain_buffers };
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(if instanced { "scene pipeline (instanced)" } else { "scene pipeline" }),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some(if instanced { "vs_instanced" } else { "vs_main" }),
            compilation_options: Default::default(),
            buffers: vertex_buffers,
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[
                Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: Some(if blend {
                        wgpu::BlendState::ALPHA_BLENDING
                    } else {
                        wgpu::BlendState::REPLACE
                    }),
                    write_mask: wgpu::ColorWrites::ALL,
                }),
                // SSR metadata: direct replacement, without blending or extra draw calls.
                Some(wgpu::ColorTargetState {
                    format: SSR_MATERIAL_FORMAT,
                    blend: None,
                    write_mask: if write_ssr_material { wgpu::ColorWrites::ALL } else { wgpu::ColorWrites::empty() },
                }),
            ],
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            cull_mode: if double_sided { None } else { Some(wgpu::Face::Back) },
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            // Transparent ones test depth but don't write it.
            depth_write_enabled: !blend,
            // Reverse-Z: the closest has the GREATEST value.
            depth_compare: wgpu::CompareFunction::Greater,
            stencil: wgpu::StencilState::default(),
            // Reverse-Z (Greater): a positive bias shifts the depth of the
            // transparent fragments slightly toward the camera. This avoids
            // z-fighting with almost coplanar opaque surfaces (e.g. a
            // BLEND rug placed ~0.0001 units above the floor in some GLBs).
            // Keep it minimal so transparencies don't end up crossing
            // really separate opaque geometry.
            bias: if depth_bias {
                wgpu::DepthBiasState {
                    constant: 2,
                    slope_scale: 1.0,
                    clamp: 0.0,
                }
            } else {
                wgpu::DepthBiasState::default()
            },
        }),
        multisample: wgpu::MultisampleState {
            count: MSAA_SAMPLES,
            mask: !0,
            alpha_to_coverage_enabled: false,
        },
        multiview: None,
        cache: None,
    })
}

/// The scene's pipelines (index = `blend * 4 + double_sided * 2 + depth_bias`):
/// the 8 with SSR metadata writing and the same 8 without it. `instanced` uses `vs_instanced`.
fn create_scene_pipelines(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    layout: &wgpu::PipelineLayout,
    instanced: bool,
) -> [wgpu::RenderPipeline; 16] {
    let make = |blend, double_sided, bias, write_meta| {
        create_scene_pipeline(device, shader, layout, double_sided, blend, bias, write_meta, instanced)
    };
    [
        // Order: (double sided, bias) = (F,F), (F,T), (T,F), (T,T) for each blend half.
        make(false, false, false, true), make(false, false, true, true),
        make(false, true, false, true), make(false, true, true, true),
        make(true, false, false, true), make(true, false, true, true),
        make(true, true, false, true), make(true, true, true, true),
        make(false, false, false, false), make(false, false, true, false),
        make(false, true, false, false), make(false, true, true, false),
        make(true, false, false, false), make(true, false, true, false),
        make(true, true, false, false), make(true, true, true, false),
    ]
}

/// Selection mask pipeline. Draws the triangles of the selected object
/// only where they coincide with the depth already written by the scene. The
/// post-process turns the boundary of that mask into the Blender-style orange outline.
fn create_selection_mask_pipeline(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    layout: &wgpu::PipelineLayout,
    double_sided: bool,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("visible selection mask pipeline"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_mask"),
            compilation_options: Default::default(),
            buffers: &[model::Vertex::layout()],
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_mask"),
            compilation_options: Default::default(),
            targets: &[Some(wgpu::ColorTargetState {
                format: SELECTION_FORMAT,
                // The mask stores an id per object, not a simple 1. The value is set by
                // the blend constant, which is changed between draws with `set_blend_constant`:
                // `src * constant + dst * 0` leaves exactly that id in the pixel.
                blend: Some(wgpu::BlendState {
                    color: wgpu::BlendComponent {
                        src_factor: wgpu::BlendFactor::Constant,
                        dst_factor: wgpu::BlendFactor::Zero,
                        operation: wgpu::BlendOperation::Add,
                    },
                    alpha: wgpu::BlendComponent {
                        src_factor: wgpu::BlendFactor::Constant,
                        dst_factor: wgpu::BlendFactor::Zero,
                        operation: wgpu::BlendOperation::Add,
                    },
                }),
                write_mask: wgpu::ColorWrites::ALL,
            })],
        }),
        primitive: wgpu::PrimitiveState {
            topology: wgpu::PrimitiveTopology::TriangleList,
            cull_mode: if double_sided { None } else { Some(wgpu::Face::Back) },
            ..Default::default()
        },
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            depth_write_enabled: false,
            // Exact equality: only marks fragments that wrote the depth
            // of the scene. Fragments hidden by other objects are left out.
            depth_compare: wgpu::CompareFunction::Equal,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
        }),
        multisample: wgpu::MultisampleState::default(),
        multiview: None,
        cache: None,
    })
}

/// Full-screen pipeline: a triangle that covers the target.
/// Used for the AO, the reflections, the composite and the final pass (different `entry_point`).
fn create_post_pipeline(
    device: &wgpu::Device,
    label: &str,
    shader: &wgpu::ShaderModule,
    entry_point: &str,
    layout: &wgpu::PipelineLayout,
    format: wgpu::TextureFormat,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some(label),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some(entry_point),
            compilation_options: Default::default(),
            targets: &[Some(format.into())],
        }),
        primitive: Default::default(),
        depth_stencil: None,
        multisample: Default::default(),
        multiview: None,
        cache: None,
    })
}

// ------------------------------------------------------------------ hot reload

/// The shadow pass already uses GPU instancing (thousands of copies of a mesh = one draw call), so
/// the map is rebuilt on every frame in which something moves. The frequency limit only
/// comes into play if the REAL cost (triangles drawn in the pass, already with the shadow LOD
/// applied) exceeds `SHADOW_HEAVY_TRIS`. It used to be limited by number of casters (>256), and that
/// left the shadows of whatever moves at 10 Hz even if they were light objects.
const SHADOW_HEAVY_TRIS: u64 = 2_000_000;
/// Maximum interval between rebuilds when the load is very high. Below that
/// maximum the interval grows gradually with the load (see `shadow_rebuild_interval`).
const SHADOW_HEAVY_INTERVAL: Duration = Duration::from_millis(100);

/// How often rebuilding the shadows is allowed with `tris` shadow triangles:
/// one frame (~16 ms) right when exceeding the budget, and more spaced out the more it exceeds it.
fn shadow_rebuild_interval(tris: u64) -> Duration {
    let over = tris as f32 / SHADOW_HEAVY_TRIS as f32;
    Duration::from_secs_f32(0.016 * over.max(1.0)).min(SHADOW_HEAVY_INTERVAL)
}

/// Seed of the `scene_signature` hash (64-bit FNV-1a).
const SIGNATURE_SEED: u64 = 0xcbf2_9ce4_8422_2325;

#[inline]
fn hash_u64(state: u64, value: u64) -> u64 {
    (state ^ value).wrapping_mul(0x0000_0100_0000_01b3)
}

/// Mixes floats by their bits: distinguishes -0.0 from 0.0 and doesn't depend on the decimal value.
#[inline]
fn hash_floats(state: &mut u64, values: impl IntoIterator<Item = f32>) {
    for value in values {
        *state = hash_u64(*state, u64::from(value.to_bits()));
    }
}

/// How often to check whether the .wgsl files changed on disk.
const SHADER_POLL_INTERVAL: Duration = Duration::from_millis(250);

struct WatchedShader {
    name: &'static str,
    path: PathBuf,
    modified: Option<SystemTime>,
}

/// Watches `src/*.wgsl` comparing modification dates (no extra dependencies).
/// The path is fixed at compile time (`CARGO_MANIFEST_DIR`): works with `cargo run`.
/// If the file doesn't exist (executable copied to another machine), it simply does nothing.
struct ShaderWatcher {
    shaders: Vec<WatchedShader>,
    last_poll: Instant,
}

impl ShaderWatcher {
    fn new() -> Self {
        let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("src");
        let shaders = ["shader.wgsl", "post.wgsl", "final.wgsl", "sky.wgsl", "shadow.wgsl", "outline.wgsl"]
            .into_iter()
            .map(|name| {
                let path = dir.join(name);
                let modified = fs::metadata(&path).and_then(|m| m.modified()).ok();
                WatchedShader { name, path, modified }
            })
            .collect();
        Self {
            shaders,
            last_poll: Instant::now(),
        }
    }

    /// Returns (name, new code) of each shader that changed since the last time.
    fn poll(&mut self, now: Instant) -> Vec<(&'static str, String)> {
        let mut changed = Vec::new();
        if now.duration_since(self.last_poll) < SHADER_POLL_INTERVAL {
            return changed;
        }
        self.last_poll = now;

        for shader in &mut self.shaders {
            let Ok(modified) = fs::metadata(&shader.path).and_then(|m| m.modified()) else {
                continue;
            };
            if Some(modified) == shader.modified {
                continue;
            }
            // Some editors empty the file before writing it: if it is empty
            // or can't be read, it is not marked as seen and is retried on the next poll.
            match fs::read_to_string(&shader.path) {
                Ok(source) if !source.trim().is_empty() => {
                    shader.modified = Some(modified);
                    changed.push((shader.name, source));
                }
                _ => {}
            }
        }
        changed
    }
}

/// First `assets/sky.{hdr,png,jpg}` that exists.
fn default_sky_path() -> Option<PathBuf> {
    let dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("assets");
    ["sky.hdr", "sky.png", "sky.jpg"]
        .into_iter()
        .map(|name| dir.join(name))
        .find(|path| path.exists())
}

/// Rejects a transformed AABB when its eight corners fall outside
/// the same frustum plane. wgpu's clip space uses Z in [0, W].
fn aabb_visible(view_proj: Mat4, world: Mat4, min: Vec3, max: Vec3) -> bool {
    let corners = model::aabb_corners(min, max);
    let clip: [glam::Vec4; 8] = corners.map(|corner| {
        view_proj * (world * corner.extend(1.0))
    });

    let outside_left = clip.iter().all(|p| p.x < -p.w);
    let outside_right = clip.iter().all(|p| p.x > p.w);
    let outside_bottom = clip.iter().all(|p| p.y < -p.w);
    let outside_top = clip.iter().all(|p| p.y > p.w);
    let outside_near = clip.iter().all(|p| p.z < 0.0);
    let outside_far = clip.iter().all(|p| p.z > p.w);

    !(outside_left || outside_right || outside_bottom || outside_top || outside_near || outside_far)
}

/// Radius of the sphere that encloses the visible models (the ground doesn't count). Used to
/// decide how far to frame the shadow map; if there is nothing, 8 m.
fn visible_scene_radius(
    scenes: &[Scene],
    world_matrices: &[Mat4],
    effective_visibility: &[bool],
) -> f32 {
    let mut bounds_min = Vec3::splat(f32::INFINITY);
    let mut bounds_max = Vec3::splat(f32::NEG_INFINITY);
    for (index, scene) in scenes.iter().enumerate() {
        if !effective_visibility.get(index).copied().unwrap_or(scene.visible)
            || scene.is_ground || scene.draws.is_empty()
        {
            continue;
        }
        let world = world_matrices.get(index).copied().unwrap_or_else(|| scene.transform.matrix());
        let (center, radius) = scene.world_sphere_with_matrix(world);
        let extent = Vec3::splat(radius.max(0.01));
        bounds_min = bounds_min.min(center - extent);
        bounds_max = bounds_max.max(center + extent);
    }
    if !bounds_min.is_finite() || !bounds_max.is_finite() {
        return 8.0;
    }
    ((bounds_max - bounds_min).length() * 0.5).max(1.0)
}

/// Fits the light's orthographic projection to the volume the camera sees up to
/// `view_distance`. Before, the whole scene was framed, and with a 1024/2048 px map
/// each texel covered meters of world: nearby shadows came out soft. The framing
/// is square, aligned to the texel (doesn't shake when moving the camera) and its size bounds the
/// cost of the shadow pass. Returns the matrix and half the side, for the hysteresis.
fn directional_light_view_proj_fitted(
    camera: &OrbitCamera,
    aspect: f32,
    light_dir: Vec3,
    near_distance: f32,
    view_distance: f32,
    resolution: f32,
) -> (Mat4, f32) {
    let eye = camera.eye();
    let target = camera.target();
    let mut forward = target - eye;
    if forward.length_squared() < 1e-8 {
        forward = -Vec3::Z;
    }
    let forward = forward.normalize();
    // Same axes as `OrbitCamera::view_proj` (`look_at_rh` with Y up).
    let mut right = forward.cross(Vec3::Y);
    if right.length_squared() < 1e-8 {
        right = Vec3::X;
    }
    let right = right.normalize();
    let up = right.cross(forward);

    // Eight corners of the visible volume: near plane and plane at `view_distance`.
    let tan_half = (camera::FOV_Y_DEGREES.to_radians() * 0.5).tan();
    let half_x = tan_half * aspect;
    let half_y = tan_half;
    let mut corners = [Vec3::ZERO; 8];
    for (index, corner) in corners.iter_mut().enumerate() {
        let distance = if index < 4 { near_distance } else { view_distance };
        let sx = if index % 2 == 0 { -1.0 } else { 1.0 };
        let sy = if (index / 2) % 2 == 0 { -1.0 } else { 1.0 };
        *corner = eye
            + forward * distance
            + right * (sx * distance * half_x)
            + up * (sy * distance * half_y);
    }

    let center = eye + forward * ((near_distance + view_distance) * 0.5);
    let mut direction = light_dir;
    if direction.length_squared() < 0.5 {
        direction = Vec3::Y;
    }
    let direction = direction.normalize();
    let light_up = if direction.dot(Vec3::Y).abs() > 0.96 { Vec3::Z } else { Vec3::Y };
    let light_eye = center + direction * (view_distance * 2.0);
    let light_view = Mat4::look_at_rh(light_eye, center, light_up);

    let mut min = Vec3::splat(f32::INFINITY);
    let mut max = Vec3::splat(f32::NEG_INFINITY);
    for corner in corners {
        let point = light_view.transform_point3(corner);
        min = min.min(point);
        max = max.max(point);
    }

    // Side of the framing with a small margin and texel "snap": moving the camera does not
    // change the sampling within a texel, so the shadows don't flicker.
    let half_side = ((max.x - min.x).max(max.y - min.y) * 0.5).max(0.5) * 1.05;
    let texel = 2.0 * half_side / resolution.max(1.0);
    let center_x = ((min.x + max.x) * 0.5 / texel).round() * texel;
    let center_y = ((min.y + max.y) * 0.5 / texel).round() * texel;
    let half_side = half_side + texel;
    // The near plane sits right at the light's position: this way tall casters
    // located in front of the visible volume get in. The far plane covers the most distant corner.
    let near = 0.05;
    let far = (-min.z + texel * 2.0).max(near + 1.0);
    let projection = Mat4::orthographic_rh(
        center_x - half_side,
        center_x + half_side,
        center_y - half_side,
        center_y + half_side,
        near,
        far,
    );
    (projection * light_view, half_side)
}

/// On Windows `canonicalize` returns verbatim paths (`\\?\<drive>:\...`), whose prefix components do
/// NOT match those of `CARGO_MANIFEST_DIR` (`<drive>:\...`): `strip_prefix` failed and the
/// scene ended up saving absolute paths that stopped loading when the folder was moved.
fn without_verbatim_prefix(path: PathBuf) -> PathBuf {
    let Some(text) = path.to_str() else { return path };
    let Some(rest) = text.strip_prefix(r"\\?\") else { return path };
    // `\\?\UNC\server\share` is equivalent to `\\server\share`.
    match rest.strip_prefix(r"UNC\") {
        Some(unc) => PathBuf::from(format!(r"\\{unc}")),
        None => PathBuf::from(rest),
    }
}

fn hex_encode(value: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut out = String::with_capacity(value.len() * 2);
    for byte in value.as_bytes() {
        out.push(HEX[(byte >> 4) as usize] as char);
        out.push(HEX[(byte & 0x0f) as usize] as char);
    }
    out
}

fn hex_decode(value: &str) -> Result<String, String> {
    if value.len() % 2 != 0 {
        return Err("incomplete hexadecimal string".to_string());
    }
    let mut bytes = Vec::with_capacity(value.len() / 2);
    for pair in value.as_bytes().chunks_exact(2) {
        let digit = |b: u8| -> Option<u8> {
            match b {
                b'0'..=b'9' => Some(b - b'0'),
                b'a'..=b'f' => Some(b - b'a' + 10),
                b'A'..=b'F' => Some(b - b'A' + 10),
                _ => None,
            }
        };
        let hi = digit(pair[0]).ok_or_else(|| "invalid hexadecimal character".to_string())?;
        let lo = digit(pair[1]).ok_or_else(|| "invalid hexadecimal character".to_string())?;
        bytes.push((hi << 4) | lo);
    }
    String::from_utf8(bytes).map_err(|_| "the saved text is not valid UTF-8".to_string())
}

fn scene_document_path() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(SCENE_FILE_NAME)
}

fn scenes_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join(SCENES_DIR)
}

/// Writes the scene atomically: first to `.tmp`, keeps the previous version in
/// `.bak` and only then replaces the file. A mid-way failure doesn't break the good scene.
fn write_scene_file(path: &Path, contents: &str) -> std::io::Result<()> {
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent)?;
        }
    }
    let temp = path.with_extension("vscene.tmp");
    fs::write(&temp, contents)?;
    if path.is_file() {
        let _ = fs::copy(path, path.with_extension("vscene.bak"));
    }
    fs::rename(&temp, path)
}

fn primitive_code(kind: PrimitiveKind) -> u8 {
    match kind {
        PrimitiveKind::Plane => 0,
        PrimitiveKind::Cube => 1,
        PrimitiveKind::Sphere => 2,
        PrimitiveKind::Cylinder => 3,
        PrimitiveKind::Cone => 4,
    }
}

fn primitive_from_code(code: u8) -> Option<PrimitiveKind> {
    match code {
        0 => Some(PrimitiveKind::Plane),
        1 => Some(PrimitiveKind::Cube),
        2 => Some(PrimitiveKind::Sphere),
        3 => Some(PrimitiveKind::Cylinder),
        4 => Some(PrimitiveKind::Cone),
        _ => None,
    }
}

#[derive(Debug)]
struct StoredObject {
    source: String,
    visible: bool,
    name: String,
    transform: Transform,
    parent: Option<usize>,
}

#[derive(Debug)]
struct StoredScene {
    objects: Vec<StoredObject>,
    selected: Option<usize>,
    has_selection_record: bool,
    /// Camera view the scene was saved with (optional `# CAMERA|` line).
    camera: Option<(Vec3, Vec3)>,
}

fn parse_scene_document(contents: &str) -> Result<StoredScene, String> {
    let mut lines = contents.lines();
    let header = lines.next();
    let version = match header {
        Some("RUSTENGINE_SCENE|1") => 1,
        Some("RUSTENGINE_SCENE|2") => 2,
        _ => return Err("unrecognized scene version or header".to_string()),
    };
    let mut objects = Vec::new();
    let mut selected = None;
    let mut selection_record_seen = false;
    let mut camera = None;
    for (line_index, line) in lines.enumerate() {
        let trimmed = line.trim();
        // The camera goes in a comment so that older readers ignore it.
        if let Some(values) = trimmed.strip_prefix("# CAMERA|") {
            let mut numbers = [0.0_f32; 6];
            let fields: Vec<&str> = values.split('|').collect();
            if fields.len() == numbers.len()
                && fields.iter().zip(numbers.iter_mut()).all(|(field, number)| {
                    field.parse::<f32>().map(|value| *number = value).is_ok() && number.is_finite()
                })
            {
                camera = Some((
                    Vec3::new(numbers[0], numbers[1], numbers[2]),
                    Vec3::new(numbers[3], numbers[4], numbers[5]),
                ));
            }
            continue;
        }
        if trimmed.is_empty() || line.starts_with('#') {
            continue;
        }
        // `trim` tolerates hand-edited files (trailing spaces, Windows CRLF).
        let fields: Vec<&str> = line.split('|').map(str::trim).collect();
        if fields.first() == Some(&"SELECTED") {
            if fields.len() != 2 || selection_record_seen {
                return Err(format!("invalid selection record at line {}", line_index + 2));
            }
            selection_record_seen = true;
            selected = if fields[1] == "-" {
                None
            } else {
                Some(fields[1].parse::<usize>().map_err(|_| format!("invalid selection index at line {}", line_index + 2))?)
            };
            continue;
        }
        let expected_fields = if version == 1 { 14 } else { 15 };
        if fields.len() != expected_fields || fields[0] != "OBJ" {
            return Err(format!("invalid record at line {}", line_index + 2));
        }
        let source = fields[1].to_string();
        let visible = match fields[2] {
            "1" => true,
            "0" => false,
            _ => return Err(format!("invalid visibility at line {}", line_index + 2)),
        };
        let name = hex_decode(fields[3])?;
        let mut n = [0.0_f32; 10];
        for (i, field) in fields[4..14].iter().enumerate() {
            n[i] = field.parse::<f32>()
                .map_err(|_| format!("invalid transform at line {}", line_index + 2))?;
            if !n[i].is_finite() {
                return Err(format!("non-finite value at line {}", line_index + 2));
            }
        }
        let raw_rotation = Quat::from_xyzw(n[3], n[4], n[5], n[6]);
        let rotation_length_squared = raw_rotation.length_squared();
        if !rotation_length_squared.is_finite() || rotation_length_squared < 1.0e-8 {
            return Err(format!("invalid rotation at line {}", line_index + 2));
        }
        let rotation = raw_rotation.normalize();
        if n[7..10].iter().any(|scale| scale.abs() < 1.0e-5 || scale.abs() > 1.0e6) {
            return Err(format!("invalid scale at line {}", line_index + 2));
        }
        objects.push(StoredObject {
            source,
            visible,
            name,
            transform: Transform {
                position: Vec3::new(n[0], n[1], n[2]),
                rotation,
                scale: Vec3::new(n[7], n[8], n[9]),
            },
            parent: if version == 2 && fields[14] != "-" {
                Some(fields[14].parse::<usize>().map_err(|_| format!("invalid parent at line {}", line_index + 2))?)
            } else {
                None
            },
        });
    }
    for (index, object) in objects.iter().enumerate() {
        if object.parent.is_some_and(|parent| parent >= objects.len() || parent == index) {
            return Err(format!("invalid parent-child relationship for object {}", index));
        }
    }
    // Detects cycles in the hierarchy before restoring the document.
    for start in 0..objects.len() {
        let mut current = Some(start);
        let mut steps = 0;
        while let Some(index) = current {
            current = objects[index].parent;
            steps += 1;
            if steps > objects.len() {
                return Err("the hierarchy contains a circular relationship".to_string());
            }
        }
    }
    if selected.is_some_and(|index| index >= objects.len() || !objects[index].visible) {
        return Err("the selected object does not exist or is hidden".to_string());
    }
    Ok(StoredScene { objects, selected, has_selection_record: selection_record_seen, camera })
}

/// 1234567 -> "1,234,567".
fn fmt_count(value: u64) -> String {
    let digits = value.to_string();
    let mut out = String::with_capacity(digits.len() + digits.len() / 3);
    for (i, ch) in digits.chars().enumerate() {
        if i > 0 && (digits.len() - i) % 3 == 0 {
            out.push(',');
        }
        out.push(ch);
    }
    out
}

/// Bytes in a readable unit (KB / MB / GB).
fn fmt_bytes(bytes: u64) -> String {
    let kb = bytes as f64 / 1024.0;
    let mb = kb / 1024.0;
    if mb >= 1024.0 {
        format!("{:.2} GB", mb / 1024.0)
    } else if mb >= 1.0 {
        format!("{mb:.1} MB")
    } else {
        format!("{kb:.0} KB")
    }
}

struct Gfx {
    window: Arc<Window>,
    surface: wgpu::Surface<'static>,
    device: wgpu::Device,
    queue: wgpu::Queue,
    config: wgpu::SurfaceConfiguration,

    /// All loaded models; each one is a `Scene` with its own transformation.
    scenes: Vec<Scene>,
    /// World matrices derived from the parent-child tree, in the same order as `scenes`.
    world_matrices: Vec<Mat4>,
    /// Reusable marks to resolve the hierarchy without allocating memory every frame.
    world_visit: Vec<u8>,
    /// Effective visibility: an object is also hidden if any of its parents is hidden.
    effective_visibility: Vec<bool>,
    visibility_visit: Vec<u8>,
    /// Index of the model that receives the editing keys.
    selected: Option<usize>,
    /// Multi-selection (includes the primary `selected`).
    selection: HashSet<usize>,
    /// Value of `selected` with which `selection` was last synchronized.
    selection_primary: Option<usize>,
    edit_mode: EditMode,
    /// Keys held right now (to move / rotate / scale continuously).
    keys_down: HashSet<KeyCode>,
    /// Lightweight history based on scene descriptors (doesn't clone GPU resources).
    /// Current `.vscene` file: Ctrl+S writes here.
    document_path: PathBuf,
    undo_stack: Vec<String>,
    redo_stack: Vec<String>,
    edit_history_active: bool,
    gizmo: Gizmo,
    /// Where the left button was pressed (if it didn't grab the gizmo): to tell a click from a drag.
    press_pos: Option<Vec2>,
    /// Last click (when and where), to detect the double click.
    last_click: Option<(Instant, Vec2)>,
    /// Needed to load new models on the fly (drag and drop).
    material_layout: wgpu::BindGroupLayout,
    object_layout: wgpu::BindGroupLayout,
    /// [opaque, opaque double-sided, blend, blend double-sided]
    scene_pipeline_layout: wgpu::PipelineLayout,
    pipelines: [wgpu::RenderPipeline; 16],
    /// Same pipelines with `vs_instanced` (per-instance matrix in a second vertex buffer).
    instanced_pipelines: [wgpu::RenderPipeline; 16],
    instancing_enabled: bool,
    instance_buffer: wgpu::Buffer,
    /// Current capacity of `instance_buffer`, in instances.
    instance_capacity: usize,
    /// Instance data for this frame, sorted by group (uploaded in one go).
    instance_data: Vec<model::InstanceRaw>,
    instance_batches: Vec<InstanceBatch>,
    /// Helper for `build_instance_batches`: (group, matrix) in the order of `opaque_order`.
    instance_pairs: Vec<(u32, model::InstanceRaw)>,
    selection_mask_pipeline_layout: wgpu::PipelineLayout,
    selection_mask_pipelines: [wgpu::RenderPipeline; 2],
    frame_layout: wgpu::BindGroupLayout,
    frame_buffer: wgpu::Buffer,
    frame_bind_group: wgpu::BindGroup,
    /// One light matrix uniform per cascade (near, far).
    shadow_frame_buffers: [wgpu::Buffer; 2],
    shadow_frame_bind_groups: [wgpu::BindGroup; 2],
    shadow_pipeline_layout: wgpu::PipelineLayout,
    shadow_pipelines: [wgpu::RenderPipeline; 4],
    /// Same pipelines with `vs_shadow_instanced` (per-instance matrix in vertex buffer 1).
    shadow_instanced_pipelines: [wgpu::RenderPipeline; 4],
    /// Matrices of each cascade's casters (filled when rebuilding shadows).
    shadow_instance_buffers: [wgpu::Buffer; 2],
    /// Current capacity of each shadow instance buffer, in instances.
    shadow_instance_capacities: [usize; 2],
    /// Casters of `shadow_order[i]` grouped by mesh, material, double-sided and shadow LOD.
    /// Empty if instancing is off (then it is drawn object by object).
    shadow_batches: [Vec<InstanceBatch>; 2],
    /// Triangles drawn by the shadow pass (with its LOD): decides whether its frequency must be limited.
    shadow_tris: u64,
    shadow_sampler: wgpu::Sampler,
    shadow_target: ShadowTarget,
    shadow_quality_index: usize,
    shadow_bias_index: usize,
    shadows_enabled: bool,
    shadow_dirty: bool,
    /// `update` rebuilt the caster list: this frame the shadow map must be drawn.
    shadow_pass_due: bool,
    /// When the shadow map was last rebuilt (to limit its frequency).
    last_shadow_build: Option<Instant>,
    /// Last framing of the map (camera, aspect and size) to decide when to redo it.
    shadow_fit_eye: Vec3,
    shadow_fit_target: Vec3,
    shadow_fit_aspect: f32,
    /// Half the side of the light's orthographic projection, in world units.
    shadow_fit_extent: f32,
    ground_enabled: bool,
    /// Height of the ground plane, computed from the initial model's lower bound.
    ground_y: f32,
    fxaa_enabled: bool,
    sun_intensity_index: usize,
    /// Light matrix of the near cascade.
    light_view_proj: Mat4,
    /// Light matrix of the far cascade.
    light_view_proj_far: Mat4,
    /// Distance to the camera where the switch from the near to the far cascade happens.
    shadow_split: f32,
    settings_ui: SettingsOverlay,
    /// Statistics panel (F3): vertices, triangles, draw calls...
    stats_ui: StatsOverlay,
    stats_visible: bool,
    stats_dirty: bool,
    last_frame_stats: Option<FrameStats>,
    gpu_name: String,
    quit_requested: bool,
    lod_enabled: bool,
    /// Triangle density LOD (see `LOD_MIN_TRI_PIXELS`); toggled in Settings.
    lod_density_enabled: bool,
    /// Tolerated error in pixels to choose the LOD: `LOD_ERROR_PIXELS / distance multiplier`.
    lod_error_px: f32,
    /// Index in `settings::LOD_DISTANCE_SCALES` (adjustable from Settings and with `[` and `]`).
    lod_distance_index: usize,
    sky: Sky,
    ibl: Ibl,

    post_pipeline_layout: wgpu::PipelineLayout,
    /// Final pass: FXAA + dithering on the LDR image.
    post_pipeline: wgpu::RenderPipeline,
    post_layout: wgpu::BindGroupLayout,
    post_final_layout: wgpu::BindGroupLayout,
    post_final_pipeline_layout: wgpu::PipelineLayout,
    post_trace_layout: wgpu::BindGroupLayout,
    post_trace_pipeline_layout: wgpu::PipelineLayout,
    /// AO, reflections and HDR->LDR composite (all at full screen).
    ao_pipeline: wgpu::RenderPipeline,
    ssr_pipeline: wgpu::RenderPipeline,
    composite_pipeline: wgpu::RenderPipeline,
    /// Auto exposure: logarithmic mean of the scene into a 1x1 target.
    exposure_pipeline: wgpu::RenderPipeline,
    exposure_layout: wgpu::BindGroupLayout,
    /// Exposure pass uniform (dt and time constant).
    exposure_uniform: wgpu::Buffer,
    /// Sun shafts: pipelines, layout and uniform of their pair of passes.
    rays_mask_pipeline: wgpu::RenderPipeline,
    rays_blur_pipeline: wgpu::RenderPipeline,
    rays_layout: wgpu::BindGroupLayout,
    rays_uniform: wgpu::Buffer,
    rays_enabled: bool,
    rays_intensity_index: usize,
    /// Sun position on screen and strength for this frame (computed by `render`).
    rays_sun_screen: [f32; 2],
    rays_strength: f32,
    /// When the shafts are turned off a zeroed frame must be written so as not to leave the last
    /// ones frozen on screen.
    rays_clear_pending: bool,
    /// Exposure key chosen in F1 > Image (index in `settings::EXPOSURE_KEYS`).
    exposure_key_index: usize,
    /// Strength of the automatic correction (index in `settings::EXPOSURE_STRENGTHS`).
    exposure_strength_index: usize,
    /// Delta of the last frame: needed by the temporal adaptation of the exposure.
    last_dt: f32,
    /// Time accumulated since the last exposure measurement (s).
    exposure_accum_dt: f32,
    auto_exposure: bool,
    /// Signature of what determines the instanced batches: if it doesn't change, nothing is re-uploaded.
    batch_signature: u64,
    post_buffer: wgpu::Buffer,
    bloom_pipelines: BloomPipelines,
    bloom_enabled: bool,
    vignette_enabled: bool,
    fog_enabled: bool,
    fog_density_index: usize,
    fog_height_index: usize,
    bloom_intensity_index: usize,
    vignette_strength_index: usize,
    ssao_enabled: bool,
    ssao_strength_index: usize,
    ssao_radius_index: usize,
    ssao_quality_index: usize,
    ssr_enabled: bool,
    ssr_quality_index: usize,
    tone_mode: u32,
    /// Index in RENDER_SCALES; 0 = native resolution.
    render_scale_index: usize,
    targets: Targets,

    shader_watcher: ShaderWatcher,

    /// (model, draw) of the transparent objects of ALL models,
    /// re-sorted every frame from far to near.
    blend_order: Vec<(usize, usize)>,
    /// Opaque objects visible to the camera.
    opaque_order: Vec<(usize, usize)>,
    /// Opaque and alpha-mask objects visible from the light, per cascade.
    shadow_order: [Vec<(usize, usize)>; 2],
    /// LOD level of each `shadow_order` entry (same index), per cascade.
    shadow_lods: [Vec<u8>; 2],

    camera: OrbitCamera,
    timer: FrameTimer,
    limiter: FrameLimiter,
    /// Current azimuth of the sun, in radians.
    sun_azimuth: f32,
    minimized: bool,
}

impl Gfx {
    /// Computes world matrices from the parent-child tree. GPU matrices are only
    /// written when they change, so a static hierarchy adds no per-frame writes.
    fn refresh_world_transforms(&mut self) {
        fn resolve(
            index: usize,
            scenes: &[Scene],
            out: &mut [Mat4],
            state: &mut [u8],
        ) -> Mat4 {
            if state[index] == 2 { return out[index]; }
            if state[index] == 1 { return scenes[index].transform.matrix(); }
            state[index] = 1;
            let local = scenes[index].transform.matrix();
            let world = match scenes[index].parent {
                Some(parent) if parent < scenes.len() && parent != index => {
                    resolve(parent, scenes, out, state) * local
                }
                _ => local,
            };
            out[index] = world;
            state[index] = 2;
            world
        }

        fn resolve_visibility(index: usize, scenes: &[Scene], out: &mut [bool], state: &mut [u8]) -> bool {
            if state[index] == 2 { return out[index]; }
            if state[index] == 1 { return scenes[index].visible; }
            state[index] = 1;
            let parent_visible = scenes[index].parent
                .filter(|&parent| parent < scenes.len() && parent != index)
                .map_or(true, |parent| resolve_visibility(parent, scenes, out, state));
            out[index] = scenes[index].visible && parent_visible;
            state[index] = 2;
            out[index]
        }

        let count = self.scenes.len();
        self.world_matrices.resize(count, Mat4::IDENTITY);
        self.world_visit.resize(count, 0);
        self.effective_visibility.resize(count, true);
        self.visibility_visit.resize(count, 0);
        self.world_matrices.fill(Mat4::IDENTITY);
        self.world_visit.fill(0);
        self.effective_visibility.fill(true);
        self.visibility_visit.fill(0);

        for index in 0..count {
            resolve(index, &self.scenes, &mut self.world_matrices, &mut self.world_visit);
            resolve_visibility(index, &self.scenes, &mut self.effective_visibility, &mut self.visibility_visit);
        }
        for (scene, world) in self.scenes.iter_mut().zip(self.world_matrices.iter().copied()) {
            scene.set_world_matrix(&self.queue, world);
        }
    }

    fn selected_world_transform(&self, index: usize) -> Option<Transform> {
        let matrix = *self.world_matrices.get(index)?;
        let (scale, rotation, position) = matrix.to_scale_rotation_translation();
        Some(Transform { position, rotation, scale })
    }

    /// Changes an object's local transform from a world transformation
    /// (useful for the gizmo when the object has a parent).
    fn set_selected_world_transform(&mut self, index: usize, world_transform: Transform) {
        let parent_world = self.scenes.get(index)
            .and_then(|scene| scene.parent)
            .and_then(|parent| self.world_matrices.get(parent).copied())
            .unwrap_or(Mat4::IDENTITY);
        let local = parent_world.inverse() * world_transform.matrix();
        let (scale, rotation, position) = local.to_scale_rotation_translation();
        if let Some(scene) = self.scenes.get_mut(index) {
            scene.set_transform(&self.queue, Transform { position, rotation, scale });
        }
        self.refresh_world_transforms();
        self.shadow_dirty = true;
    }

    async fn new(window: Arc<Window>) -> Self {
        let size = window.inner_size();

        let instance = wgpu::Instance::new(&wgpu::InstanceDescriptor::default());
        let surface = instance
            .create_surface(window.clone())
            .expect("could not create the surface");

        let adapter = instance
            .request_adapter(&wgpu::RequestAdapterOptions {
                power_preference: wgpu::PowerPreference::HighPerformance,
                compatible_surface: Some(&surface),
                force_fallback_adapter: false,
            })
            .await
            .expect("no adapter found");
        let gpu_name = adapter.get_info().name;
        println!("GPU: {gpu_name}");

        let (device, queue) = adapter
            .request_device(&wgpu::DeviceDescriptor {
                label: Some("device"),
                ..Default::default()
            })
            .await
            .expect("could not create the device");

        let caps = surface.get_capabilities(&adapter);
        let format = caps
            .formats
            .iter()
            .copied()
            .find(|f| f.is_srgb())
            .unwrap_or(caps.formats[0]);
        let mut config = surface
            .get_default_config(&adapter, size.width.max(1), size.height.max(1))
            .expect("the surface is not compatible with this adapter");
        config.format = format;
        // No VSync by default: allows measuring the real maximum performance.
        // Press V to toggle VSync if tearing appears.
        config.present_mode = wgpu::PresentMode::AutoNoVsync;
        surface.configure(&device, &config);

        // ---- Scene: .glb / .gltf ----
        // Usual use: `cargo run --release`. With no arguments assets/model.glb is loaded automatically;
        // the path argument is optional. If the file is missing, a test sphere is used.
        let material_layout = model::material_layout(&device);
        let object_layout = model::object_layout(&device);
        let model_path = std::env::args_os()
            .nth(1)
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("assets/model.glb"));
        let scene = match Scene::load_gltf(&device, &queue, &model_path, &material_layout, &object_layout) {
            Ok(scene) => scene,
            Err(e) => {
                eprintln!("could not load {}: {e}\nUsing the test sphere.", model_path.display());
                Scene::sphere(&device, &queue, &material_layout, &object_layout)
            }
        };
        // The ground is a selectable/deletable scene object; it receives shadows,
        // but doesn't cast shadows nor extend the light's frustum.
        // Fits the ground to the model's real lowest point: after normalizing to radius 1,
        // a wide, low house doesn't necessarily reach Y = -1.
        let ground_y = scene.bounds.0.y;
        let ground = Scene::ground(&device, &queue, &material_layout, &object_layout, ground_y);
        let initial_scenes = vec![scene, ground];

        // ---- Frame uniform (group 0) ----
        let frame_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("frame uniform"),
            size: std::mem::size_of::<FrameUniform>() as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        // Group 0 groups the per-frame data and the shadow map.
        // This way the main shader respects max_bind_groups=4 (indices 0..=3).
        let frame_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("frame + shadow sampling layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::VERTEX | wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        // Two cascades in one texture: sampled as an array.
                        view_dimension: wgpu::TextureViewDimension::D2Array,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Comparison),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });

        // ---- Skybox ----
        // With no additional argument, assets/sky.{hdr,png,jpg} is searched for; if none, the procedural sky is used.
        let sky_path = std::env::args_os().nth(2).map(PathBuf::from).or_else(default_sky_path);
        let sky = Sky::new(&device, &queue, &frame_layout, sky_path.as_deref(), SKY_INTENSITY, SKY_ROTATION);

        // ---- IBL: baked once from the skybox ----
        let ibl = Ibl::new(
            &device,
            &queue,
            &EnvSource {
                panorama: sky.panorama(),
                rotation: SKY_ROTATION,
                intensity: SKY_INTENSITY * IBL_INTENSITY,
                sky_ambient: SKY_AMBIENT,
                ground_ambient: GROUND_AMBIENT,
            },
        );

        // ---- Directional shadows (depth-only, no PBR or color) ----
        let mut shadow_frame_buffers = Vec::with_capacity(2);
        let shadow_frame_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("shadow frame layout"),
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
        });
        let mut shadow_frame_bind_groups = Vec::with_capacity(2);
        for _ in 0..2 {
            let buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("shadow frame uniform"),
                size: 64,
                usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
            let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("shadow frame bind group"),
                layout: &shadow_frame_layout,
                entries: &[wgpu::BindGroupEntry {
                    binding: 0,
                    resource: buffer.as_entire_binding(),
                }],
            });
            shadow_frame_buffers.push(buffer);
            shadow_frame_bind_groups.push(bind_group);
        }
        let shadow_frame_buffers: [wgpu::Buffer; 2] = shadow_frame_buffers.try_into().unwrap();
        let shadow_frame_bind_groups: [wgpu::BindGroup; 2] =
            shadow_frame_bind_groups.try_into().unwrap();
        let shadow_sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("shadow comparison sampler (hardware PCF)"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Nearest,
            compare: Some(wgpu::CompareFunction::LessEqual),
            ..Default::default()
        });
        let shadow_quality_index = SHADOW_DEFAULT_QUALITY;
        let shadow_target = ShadowTarget::new(
            &device,
            SHADOW_RESOLUTIONS[shadow_quality_index],
        );
        let shadow_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("shadow pipeline layout"),
            bind_group_layouts: &[&shadow_frame_layout, &material_layout, &object_layout],
            push_constant_ranges: &[],
        });
        let shadow_shader = device.create_shader_module(wgpu::include_wgsl!("shadow.wgsl"));
        let shadow_pipelines = create_shadow_pipelines(&device, &shadow_shader, &shadow_pipeline_layout, false);
        let shadow_instanced_pipelines = create_shadow_pipelines(&device, &shadow_shader, &shadow_pipeline_layout, true);
        let shadow_instance_capacities = [INSTANCE_BUFFER_MIN; 2];
        let shadow_instance_buffers = [
            create_instance_buffer(&device, INSTANCE_BUFFER_MIN),
            create_instance_buffer(&device, INSTANCE_BUFFER_MIN),
        ];

        // ---- Scene pipelines ----
        let shader = device.create_shader_module(wgpu::include_wgsl!("shader.wgsl"));
        let scene_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("scene pipeline layout"),
            bind_group_layouts: &[&frame_layout, &material_layout, &object_layout, &ibl.layout],
            push_constant_ranges: &[],
        });
        let pipelines = create_scene_pipelines(&device, &shader, &scene_layout, false);
        let instanced_pipelines = create_scene_pipelines(&device, &shader, &scene_layout, true);
        let instance_capacity = INSTANCE_BUFFER_MIN;
        let instance_buffer = create_instance_buffer(&device, instance_capacity);

        // ---- Selection mask; post.wgsl draws the Blender-style outer outline ----
        let selection_mask_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("selection mask pipeline layout"),
            bind_group_layouts: &[&frame_layout, &material_layout, &object_layout],
            push_constant_ranges: &[],
        });
        let selection_mask_shader = device.create_shader_module(wgpu::include_wgsl!("outline.wgsl"));
        let selection_mask_pipelines = [
            create_selection_mask_pipeline(&device, &selection_mask_shader, &selection_mask_pipeline_layout, false),
            create_selection_mask_pipeline(&device, &selection_mask_shader, &selection_mask_pipeline_layout, true),
        ];

        // ---- Post-processing (tone mapping) ----
        let post_shader = device.create_shader_module(wgpu::include_wgsl!("post.wgsl"));
        let post_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("post layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        // textureLoad: no filtering needed.
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        // Sampled with the bloom's linear sampler (smooth upsample).
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        // Adapted scene luminance (1x1) for auto exposure.
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 10,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        // Sun shafts (half res), sampled with the bloom's sampler.
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let post_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("post pipeline layout"),
            bind_group_layouts: &[&post_layout],
            push_constant_ranges: &[],
        });
        // The AO and SSR passes write to their own texture, so they can NOT use the same
        // bind group that binds them for reading (wgpu invalidates the encoder if a resource is at
        // once attachment and binding inside a pass). Minimal layout: only what they read.
        let post_trace_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("post trace layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 5,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 6,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // 7 and 8 are not read in these passes, but wgpu requires all the module's globals to
                // be present in the layout. The HDR (which in this pass is only
                // read) is bound to avoid attachment/binding conflicts with AO and SSR.
                wgpu::BindGroupLayoutEntry {
                    binding: 7,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 8,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // 9 is not read in AO/SSR either, but the module declares it (see comment on 7/8).
                wgpu::BindGroupLayoutEntry {
                    binding: 9,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 10,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        // Sun shafts: not read here either, but the module declares them.
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let post_trace_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("post trace pipeline layout"),
            bind_group_layouts: &[&post_trace_layout],
            push_constant_ranges: &[],
        });
        let ao_pipeline = create_post_pipeline(&device, "ao pipeline (half res)", &post_shader, "fs_ao", &post_trace_pipeline_layout, AO_FORMAT);
        let ssr_pipeline = create_post_pipeline(&device, "ssr pipeline (half res)", &post_shader, "fs_ssr", &post_trace_pipeline_layout, SSR_FORMAT);
        let composite_pipeline = create_post_pipeline(&device, "composite pipeline", &post_shader, "fs_composite", &post_pipeline_layout, LDR_FORMAT);

        // ---- Auto exposure: a fragment over a 1x1 target ----
        let exposure_shader = device.create_shader_module(wgpu::include_wgsl!("exposure.wgsl"));
        let exposure_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("exposure layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // Depth: the sky (depth 0) doesn't enter the measurement.
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                // Measurement from the previous frame, for the temporal adaptation.
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: false },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
            ],
        });
        let exposure_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("exposure pipeline layout"),
            bind_group_layouts: &[&exposure_layout],
            push_constant_ranges: &[],
        });
        let exposure_pipeline = create_post_pipeline(
            &device,
            "exposure pipeline (1x1)",
            &exposure_shader,
            "fs_main",
            &exposure_pipeline_layout,
            EXPOSURE_FORMAT,
        );
        let exposure_uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("exposure uniform"),
            contents: bytemuck::bytes_of(&ExposureUniform {
                dt: 1.0 / 60.0,
                tau: AUTO_EXPOSURE_TAU,
                _padding: [0.0; 2],
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        // ---- Sun shafts: 2 half-resolution passes (sky mask + radial blur) ----
        let rays_shader = device.create_shader_module(wgpu::include_wgsl!("godrays.wgsl"));
        let rays_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("rays layout"),
            entries: &[
                // 0 HDR (sky radiance), 1 depth (what is sky), 2 uniform,
                // 3 linear sampler (blur) and 4 mask. The mask pass binds the output texture here
                // and the blur pass binds the mask: no resource is
                // attachment and binding at once.
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Depth,
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 3,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 4,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let rays_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("rays pipeline layout"),
            bind_group_layouts: &[&rays_layout],
            push_constant_ranges: &[],
        });
        let rays_mask_pipeline = create_post_pipeline(
            &device,
            "rays mask pipeline (half res)",
            &rays_shader,
            "fs_mask",
            &rays_pipeline_layout,
            RAYS_FORMAT,
        );
        let rays_blur_pipeline = create_post_pipeline(
            &device,
            "rays blur pipeline (half res)",
            &rays_shader,
            "fs_blur",
            &rays_pipeline_layout,
            RAYS_FORMAT,
        );
        let rays_uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("rays uniform"),
            contents: bytemuck::bytes_of(&RaysUniform {
                sun_screen: [0.5, 0.5],
                strength: 0.0,
                lobe: RAYS_LOBE,
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });

        // ---- Final pass: FXAA + dithering on the LDR image (already tone-mapped) ----
        let final_shader = device.create_shader_module(wgpu::include_wgsl!("final.wgsl"));
        let post_final_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("final layout"),
            entries: &[
                wgpu::BindGroupLayoutEntry {
                    binding: 0,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Buffer {
                        ty: wgpu::BufferBindingType::Uniform,
                        has_dynamic_offset: false,
                        min_binding_size: None,
                    },
                    count: None,
                },
                wgpu::BindGroupLayoutEntry {
                    binding: 1,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Texture {
                        sample_type: wgpu::TextureSampleType::Float { filterable: true },
                        view_dimension: wgpu::TextureViewDimension::D2,
                        multisampled: false,
                    },
                    count: None,
                },
            ],
        });
        let post_final_pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("final pipeline layout"),
            bind_group_layouts: &[&post_final_layout],
            push_constant_ranges: &[],
        });
        let post_pipeline = create_post_pipeline(&device, "final pipeline (fxaa)", &final_shader, "fs_main", &post_final_pipeline_layout, config.format);
        let tone_mode = 1; // Khronos Neutral: shows glTF assets "as they are"
        let post_buffer = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("post uniform"),
            contents: bytemuck::bytes_of(&PostUniform {
                exposure: EXPOSURE,
                mode: tone_mode,
                output_width: config.width,
                output_height: config.height,
                selection_enabled: 1,
                fxaa_enabled: 0,
                effects: 0b111,
                bloom_intensity: BLOOM_INTENSITIES[3],
                vignette: VIGNETTE_STRENGTHS[3],
                ssao_strength: 0.85,
                ssao_radius: 2.0,
                ssao_enabled: 0,
                ssao_quality: 0,
                ssr_enabled: 0,
                ssr_quality: 0,
                _padding: [0; 1],
                view_proj: Mat4::IDENTITY.to_cols_array_2d(),
                inv_view_proj: Mat4::IDENTITY.to_cols_array_2d(),
                auto_exposure: 1,
                exposure_key: settings::EXPOSURE_KEYS[AUTO_EXPOSURE_KEY_DEFAULT],
                exposure_min: AUTO_EXPOSURE_MIN,
                exposure_max: AUTO_EXPOSURE_MAX,
                exposure_strength: settings::EXPOSURE_STRENGTHS[AUTO_EXPOSURE_STRENGTH_DEFAULT],
                _padding_exposure: [0.0; 3],
            }),
            usage: wgpu::BufferUsages::UNIFORM | wgpu::BufferUsages::COPY_DST,
        });
        let bloom_pipelines = BloomPipelines::new(&device);
        let render_scale_index = 0;
        let targets = Targets::new(
            &device,
            &queue,
            &config,
            &post_layout,
            &post_trace_layout,
            &exposure_layout,
            &exposure_uniform,
            &rays_layout,
            &rays_uniform,
            &post_final_layout,
            &post_buffer,
            &bloom_pipelines,
            RENDER_SCALES[render_scale_index],
        );
        let frame_bind_group = create_frame_bind_group(
            &device,
            &frame_layout,
            &frame_buffer,
            &shadow_target.view,
            &shadow_sampler,
            &targets.scene_copy,
            &targets.scene_copy_sampler,
        );
        let gizmo = Gizmo::new(&device, config.format);
        let settings_ui = SettingsOverlay::new(&device, config.format);
        let stats_ui = StatsOverlay::new(&device, config.format);
        let scene_count = initial_scenes.len();
        let world_matrices = vec![Mat4::IDENTITY; scene_count];
        let world_visit = vec![0; scene_count];
        let effective_visibility = initial_scenes.iter().map(|scene| scene.visible).collect();
        let visibility_visit = vec![0; scene_count];

        Self {
            window,
            surface,
            device,
            queue,
            config,
            scenes: initial_scenes,
            world_matrices,
            world_visit,
            effective_visibility,
            visibility_visit,
            selected: Some(0),
            selection: HashSet::from([0usize]),
            selection_primary: Some(0),
            edit_mode: EditMode::Move,
            keys_down: HashSet::new(),
            document_path: scene_document_path(),
            undo_stack: Vec::new(),
            redo_stack: Vec::new(),
            edit_history_active: false,
            gizmo,
            press_pos: None,
            last_click: None,
            material_layout,
            object_layout,
            scene_pipeline_layout: scene_layout,
            pipelines,
            instanced_pipelines,
            instancing_enabled: true,
            instance_buffer,
            instance_capacity,
            instance_data: Vec::new(),
            instance_batches: Vec::new(),
            instance_pairs: Vec::new(),
            selection_mask_pipeline_layout,
            selection_mask_pipelines,
            frame_layout,
            frame_buffer,
            frame_bind_group,
            shadow_frame_buffers,
            shadow_frame_bind_groups,
            shadow_pipeline_layout,
            shadow_pipelines,
            shadow_instanced_pipelines,
            shadow_instance_buffers,
            shadow_instance_capacities,
            shadow_batches: [Vec::new(), Vec::new()],
            shadow_tris: 0,
            shadow_sampler,
            shadow_target,
            shadow_quality_index,
            shadow_bias_index: 1,
            shadows_enabled: true,
            shadow_dirty: true,
            shadow_pass_due: false,
            last_shadow_build: None,
            shadow_fit_eye: Vec3::ZERO,
            shadow_fit_target: Vec3::ZERO,
            shadow_fit_aspect: 0.0,
            shadow_fit_extent: 0.0,
            ground_enabled: true,
            ground_y,
            fxaa_enabled: false,
            sun_intensity_index: 1,
            light_view_proj: Mat4::IDENTITY,
            light_view_proj_far: Mat4::IDENTITY,
            shadow_split: 0.0,
            settings_ui,
            stats_ui,
            stats_visible: false,
            stats_dirty: true,
            last_frame_stats: None,
            gpu_name,
            quit_requested: false,
            lod_enabled: true,
            lod_density_enabled: true,
            lod_error_px: LOD_ERROR_PIXELS / settings::LOD_DISTANCE_SCALES[settings::LOD_DISTANCE_DEFAULT],
            lod_distance_index: settings::LOD_DISTANCE_DEFAULT,
            sky,
            ibl,
            post_pipeline_layout,
            post_pipeline,
            post_final_layout,
            post_final_pipeline_layout,
            post_trace_layout,
            post_trace_pipeline_layout,
            ao_pipeline,
            ssr_pipeline,
            composite_pipeline,
            exposure_pipeline,
            exposure_layout,
            exposure_uniform,
            rays_mask_pipeline,
            rays_blur_pipeline,
            rays_layout,
            rays_uniform,
            rays_enabled: true,
            rays_intensity_index: 2,
            rays_sun_screen: [0.5, 0.5],
            rays_strength: 0.0,
            rays_clear_pending: false,
            exposure_key_index: AUTO_EXPOSURE_KEY_DEFAULT,
            exposure_strength_index: AUTO_EXPOSURE_STRENGTH_DEFAULT,
            last_dt: 1.0 / 60.0,
            exposure_accum_dt: 1.0,
            auto_exposure: true,
            batch_signature: u64::MAX,
            post_layout,
            post_buffer,
            bloom_pipelines,
            bloom_enabled: true,
            vignette_enabled: true,
            fog_enabled: true,
            fog_density_index: 3,
            fog_height_index: 2,
            bloom_intensity_index: 3,
            vignette_strength_index: 3,
            ssao_enabled: false,
            ssao_strength_index: 2,
            ssao_radius_index: 2,
            ssao_quality_index: 0,
            ssr_enabled: false,
            ssr_quality_index: 0,
            tone_mode,
            render_scale_index,
            targets,
            shader_watcher: ShaderWatcher::new(),
            blend_order: Vec::new(),
            opaque_order: Vec::new(),
            shadow_order: [Vec::new(), Vec::new()],
            shadow_lods: [Vec::new(), Vec::new()],
            camera: OrbitCamera::new(Vec3::new(1.5, 1.5, 3.0), Vec3::ZERO),
            timer: FrameTimer::new(Instant::now()),
            limiter: FrameLimiter::new(Instant::now()),
            sun_azimuth: SUN_AZIMUTH_DEG.to_radians(),
            minimized: size.width == 0 || size.height == 0,
        }
    }

    fn resize(&mut self, width: u32, height: u32) {
        self.minimized = width == 0 || height == 0;
        if self.minimized || (width, height) == (self.config.width, self.config.height) {
            return;
        }
        self.config.width = width;
        self.config.height = height;
        self.surface.configure(&self.device, &self.config);
        self.write_post_uniform();
        self.recreate_targets();
        self.stats_dirty = true;
    }

    fn recreate_targets(&mut self) {
        self.targets = Targets::new(
            &self.device,
            &self.queue,
            &self.config,
            &self.post_layout,
            &self.post_trace_layout,
            &self.exposure_layout,
            &self.exposure_uniform,
            &self.rays_layout,
            &self.rays_uniform,
            &self.post_final_layout,
            &self.post_buffer,
            &self.bloom_pipelines,
            RENDER_SCALES[self.render_scale_index],
        );
        self.frame_bind_group = create_frame_bind_group(
            &self.device,
            &self.frame_layout,
            &self.frame_buffer,
            &self.shadow_target.view,
            &self.shadow_sampler,
            &self.targets.scene_copy,
            &self.targets.scene_copy_sampler,
        );
    }

    fn write_post_uniform(&self) {
        let post = PostUniform {
            exposure: EXPOSURE,
            mode: self.tone_mode,
            output_width: self.config.width,
            output_height: self.config.height,
            selection_enabled: if self.selected.is_some() { 1 } else { 0 },
            fxaa_enabled: if self.fxaa_enabled { 1 } else { 0 },
            // Dithering is always on (it costs nothing and removes banding).
            effects: 0b001
                | if self.vignette_enabled { 0b010 } else { 0 }
                | if self.bloom_enabled { 0b100 } else { 0 },
            bloom_intensity: BLOOM_INTENSITIES[self.bloom_intensity_index],
            vignette: VIGNETTE_STRENGTHS[self.vignette_strength_index],
            ssao_strength: [0.35, 0.60, 0.85, 1.10, 1.35, 1.60][self.ssao_strength_index.min(5)],
            ssao_radius: [1.0, 1.5, 2.0, 2.75, 3.5, 4.5][self.ssao_radius_index.min(5)],
            ssao_enabled: self.ssao_enabled as u32,
            ssao_quality: self.ssao_quality_index.min(2) as u32,
            ssr_enabled: self.ssr_enabled as u32,
            ssr_quality: self.ssr_quality_index.min(2) as u32,
            _padding: [0; 1],
            view_proj: self.camera.view_proj(self.config.width as f32 / self.config.height.max(1) as f32).to_cols_array_2d(),
            inv_view_proj: self.camera.view_proj(self.config.width as f32 / self.config.height.max(1) as f32).inverse().to_cols_array_2d(),
            auto_exposure: if self.auto_exposure { 1 } else { 0 },
            exposure_key: settings::EXPOSURE_KEYS[self.exposure_key_index.min(settings::EXPOSURE_KEYS.len() - 1)],
            exposure_min: AUTO_EXPOSURE_MIN,
            exposure_max: AUTO_EXPOSURE_MAX,
            exposure_strength: settings::EXPOSURE_STRENGTHS
                [self.exposure_strength_index.min(settings::EXPOSURE_STRENGTHS.len() - 1)],
            _padding_exposure: [0.0; 3],
        };
        self.queue.write_buffer(&self.post_buffer, 0, bytemuck::bytes_of(&post));
    }

    fn cycle_render_scale(&mut self) {
        let next = (self.render_scale_index + 1) % RENDER_SCALES.len();
        self.set_render_scale(next);
    }

    fn toggle_vsync(&mut self) {
        self.config.present_mode = if self.config.present_mode == wgpu::PresentMode::AutoVsync {
            wgpu::PresentMode::AutoNoVsync
        } else {
            wgpu::PresentMode::AutoVsync
        };
        self.surface.configure(&self.device, &self.config);
    }

    /// Sets the LOD distance (index in `LOD_DISTANCE_SCALES`). More distance = the
    /// reduced levels appear farther away (more quality); equivalent to dividing the pixel tolerance.
    fn set_lod_distance(&mut self, index: usize) {
        self.lod_distance_index = index.min(settings::LOD_DISTANCE_SCALES.len() - 1);
        let scale = settings::LOD_DISTANCE_SCALES[self.lod_distance_index];
        self.lod_error_px = (LOD_ERROR_PIXELS / scale).clamp(LOD_PIXELS_MIN, LOD_PIXELS_MAX);
        self.shadow_dirty = true; // shadow LOD depends on this tolerance
        println!("LOD distance: x{:.2} (tolerance {:.2} px of error)", scale, self.lod_error_px);
    }

    /// One LOD distance step: +1 = farther (more quality), -1 = closer (more performance).
    fn step_lod_distance(&mut self, delta: i32) {
        let last = settings::LOD_DISTANCE_SCALES.len() as i32 - 1;
        let next = (self.lod_distance_index as i32 + delta).clamp(0, last);
        self.set_lod_distance(next as usize);
    }

    fn toggle_instancing(&mut self) {
        self.instancing_enabled = !self.instancing_enabled;
        println!("GPU instancing: {}", if self.instancing_enabled { "enabled" } else { "disabled" });
    }

    fn toggle_lod_density(&mut self) {
        self.lod_density_enabled = !self.lod_density_enabled;
        println!("Density LOD: {}", if self.lod_density_enabled { "enabled" } else { "disabled" });
    }

    fn toggle_lod(&mut self) {
        self.lod_enabled = !self.lod_enabled;
        self.shadow_dirty = true; // shadow LOD is recomputed with the caster list
        println!("Auto LOD: {}", if self.lod_enabled { "enabled" } else { "disabled" });
    }

    fn toggle_bloom(&mut self) {
        self.bloom_enabled = !self.bloom_enabled;
        self.write_post_uniform();
        println!("Bloom: {}", if self.bloom_enabled { "enabled" } else { "disabled" });
    }

    fn toggle_vignette(&mut self) {
        self.vignette_enabled = !self.vignette_enabled;
        self.write_post_uniform();
        println!("Vignette: {}", if self.vignette_enabled { "enabled" } else { "disabled" });
    }

    fn toggle_fog(&mut self) {
        self.fog_enabled = !self.fog_enabled;
        println!("Fog: {}", if self.fog_enabled { "enabled" } else { "disabled" });
    }

    fn cycle_tone_mapping(&mut self) {
        self.tone_mode = (self.tone_mode + 1) % TONE_MODES.len() as u32;
        self.write_post_uniform();
    }

    /// Recompiles a shader and rebuilds the pipelines that use it.
    /// If there is an error (syntax or interface), it is shown on the console and the
    /// previous version is kept: the engine never crashes from a typo in the .wgsl.
    fn reload_shader(&mut self, name: &str, source: String) {
        self.device.push_error_scope(wgpu::ErrorFilter::Validation);
        let module = self.device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some(name),
            source: wgpu::ShaderSource::Wgsl(source.into()),
        });
        let mut new_scene = None;
        let mut new_post = None;
        let mut new_final = None;
        let mut new_sky = None;
        let mut new_shadow = None;
        let mut new_selection_mask = None;
        match name {
            "shader.wgsl" => {
                new_scene = Some((
                    create_scene_pipelines(&self.device, &module, &self.scene_pipeline_layout, false),
                    create_scene_pipelines(&self.device, &module, &self.scene_pipeline_layout, true),
                ));
            }
            "sky.wgsl" => {
                new_sky = Some(sky::create_pipeline(&self.device, &module, &self.sky.pipeline_layout));
            }
            "shadow.wgsl" => {
                new_shadow = Some((
                    create_shadow_pipelines(&self.device, &module, &self.shadow_pipeline_layout, false),
                    create_shadow_pipelines(&self.device, &module, &self.shadow_pipeline_layout, true),
                ));
            }
            "post.wgsl" => {
                new_post = Some((
                    create_post_pipeline(&self.device, "ao pipeline (half res)", &module, "fs_ao", &self.post_trace_pipeline_layout, AO_FORMAT),
                    create_post_pipeline(&self.device, "ssr pipeline (half res)", &module, "fs_ssr", &self.post_trace_pipeline_layout, SSR_FORMAT),
                    create_post_pipeline(&self.device, "composite pipeline", &module, "fs_composite", &self.post_pipeline_layout, LDR_FORMAT),
                ));
            }
            "final.wgsl" => {
                new_final = Some(create_post_pipeline(
                    &self.device,
                    "final pipeline (fxaa)",
                    &module,
                    "fs_main",
                    &self.post_final_pipeline_layout,
                    self.config.format,
                ));
            }
            "outline.wgsl" => {
                new_selection_mask = Some([
                    create_selection_mask_pipeline(&self.device, &module, &self.selection_mask_pipeline_layout, false),
                    create_selection_mask_pipeline(&self.device, &module, &self.selection_mask_pipeline_layout, true),
                ]);
            }
            _ => return,
        }
        if let Some(error) = pollster::block_on(self.device.pop_error_scope()) {
            eprintln!("[shader] {name}: error, keeping the previous version:\n{error}");
            return;
        }
        if let Some((pipelines, instanced)) = new_scene {
            self.pipelines = pipelines;
            self.instanced_pipelines = instanced;
        }
        if let Some((ao, ssr, composite)) = new_post {
            self.ao_pipeline = ao;
            self.ssr_pipeline = ssr;
            self.composite_pipeline = composite;
        }
        if let Some(pipeline) = new_final {
            self.post_pipeline = pipeline;
        }
        if let Some(pipeline) = new_sky {
            self.sky.pipeline = pipeline;
        }
        if let Some((pipelines, instanced)) = new_shadow {
            self.shadow_pipelines = pipelines;
            self.shadow_instanced_pipelines = instanced;
            self.shadow_dirty = true;
        }
        if let Some(pipelines) = new_selection_mask {
            self.selection_mask_pipelines = pipelines;
        }
        println!("[shader] {name} reloaded");
    }

    fn show_stats(&self, stats: FrameStats) {
        let vsync = if self.config.present_mode == wgpu::PresentMode::AutoVsync { "yes" } else { "no" };
        let cap = match self.limiter.cap() {
            Some(fps) => fps.to_string(),
            None => "no".to_string(),
        };
        // The ground is also a selectable/deletable object in the editor.
        let object_count = self.scenes.len();
        let selected = match self.selected.and_then(|i| self.scenes.get(i).map(|s| (i, s))) {
            Some((i, scene)) => format!("{} ({}/{})", scene.name, i + 1, object_count),
            None => "none".to_string(),
        };
        let shadow = if self.shadows_enabled { "yes" } else { "no" };
        let lod = if self.lod_enabled { "yes" } else { "no" };
        self.window.set_title(&format!(
            "{TITLE} | {:.0} FPS ({:.2} ms, peak {:.1} ms) | Render [F6]: {:.0}% {}x{} | Settings [F1] | Shadows: {shadow} {}px | VSync [V]: {vsync} | Limit [F]: {cap} | LOD [L]: {lod} distance x{:.2} [ ] | Tone map [T]: {} | Object [Tab]: {selected} | Mode [1/2/3]: {}",
            stats.fps,
            stats.frame_ms,
            stats.worst_ms,
            RENDER_SCALES[self.render_scale_index] * 100.0,
            self.targets.width,
            self.targets.height,
            SHADOW_RESOLUTIONS[self.shadow_quality_index],
            settings::LOD_DISTANCE_SCALES[self.lod_distance_index],
            TONE_MODES[self.tone_mode as usize],
            self.edit_mode.label()
        ));
    }

    // ------------------------------------------------------------ multi-selection

    /// Keeps `selection` consistent with `selected`: if other code changed the main
    /// object (viewport click, Tab...), the selection becomes just that object again.
    fn sync_selection(&mut self) {
        let count = self.scenes.len();
        if self.selection_primary != self.selected {
            self.selection.clear();
            if let Some(index) = self.selected {
                self.selection.insert(index);
            }
            self.selection_primary = self.selected;
        } else {
            self.selection.retain(|&index| index < count);
            match self.selected {
                Some(index) => {
                    self.selection.insert(index);
                }
                None => self.selection.clear(),
            }
        }
    }

    /// Replaces the selection. `primary` is the object carrying the gizmo.
    fn set_selection(&mut self, items: Vec<usize>, primary: Option<usize>) {
        let count = self.scenes.len();
        self.selection = items.into_iter().filter(|&index| index < count).collect();
        self.selected = primary
            .filter(|index| self.selection.contains(index))
            .or_else(|| self.selection.iter().copied().min());
        self.selection_primary = self.selected;
        self.gizmo.cancel();
        self.write_post_uniform();
    }

    /// Ctrl+click: adds or removes an object from the selection.
    fn toggle_select(&mut self, index: usize) {
        self.sync_selection();
        if index >= self.scenes.len() {
            return;
        }
        let mut items: Vec<usize> = self.selection.iter().copied().collect();
        if let Some(position) = items.iter().position(|&i| i == index) {
            items.swap_remove(position);
        } else {
            items.push(index);
        }
        let primary = if items.contains(&index) {
            Some(index)
        } else {
            self.selected.filter(|selected| items.contains(selected))
        };
        self.set_selection(items, primary);
    }

    /// Ctrl+A: selects all visible objects (the ground is excluded, so it isn't deleted by accident).
    fn select_all(&mut self) {
        self.sync_selection();
        let items: Vec<usize> = self
            .scenes
            .iter()
            .enumerate()
            .filter(|(index, scene)| {
                !scene.is_ground && self.effective_visibility.get(*index).copied().unwrap_or(false)
            })
            .map(|(index, _)| index)
            .collect();
        if items.is_empty() {
            return;
        }
        let primary = self.selected.filter(|selected| items.contains(selected));
        self.set_selection(items, primary);
    }

    /// `true` if any ancestor of `index` is selected (that object already moves with it).
    fn has_selected_ancestor(&self, index: usize) -> bool {
        let mut current = self.scenes.get(index).and_then(|scene| scene.parent);
        let mut steps = 0;
        while let Some(parent) = current {
            if self.selection.contains(&parent) {
                return true;
            }
            current = self.scenes.get(parent).and_then(|scene| scene.parent);
            steps += 1;
            if steps > self.scenes.len() {
                break;
            }
        }
        false
    }

    /// Applies the new world transformation to the primary object and, with several
    /// selected, the same relative change to the rest (move, rotate or scale as a group).
    fn apply_group_transform(&mut self, primary: usize, old: Transform, new: Transform) {
        self.sync_selection();
        let others: Vec<usize> = if self.selection.len() > 1 && self.selection.contains(&primary) {
            self.selection
                .iter()
                .copied()
                .filter(|&index| index != primary && index < self.scenes.len() && !self.has_selected_ancestor(index))
                .collect()
        } else {
            Vec::new()
        };
        if others.is_empty() {
            self.set_selected_world_transform(primary, new);
            return;
        }
        let delta = new.matrix() * old.matrix().inverse();
        let targets: Vec<(usize, Transform)> = others
            .iter()
            .filter_map(|&index| {
                let world = *self.world_matrices.get(index)?;
                let (scale, rotation, position) = (delta * world).to_scale_rotation_translation();
                Some((index, Transform { position, rotation, scale }))
            })
            .collect();
        for (index, transform) in targets {
            self.set_selected_world_transform(index, transform);
        }
        // The primary goes last so that it ends up exactly at `new`.
        self.set_selected_world_transform(primary, new);
    }

    // ------------------------------------------------------------ statistics

    fn toggle_stats(&mut self) {
        self.stats_visible = !self.stats_visible;
        self.stats_dirty = true;
    }

    /// Gathers the figures for the statistics panel: what is being drawn right now from
    /// the camera (with LOD already applied), the shadows, the scene and the GPU geometry.
    /// Only called when the panel is visible and it's time to refresh it (every ~0.5 s).
    fn collect_stats_rows(&self) -> Vec<StatsRow> {
        // --- Camera: exactly what `draw_objects` walks ---
        let (mut batches, mut tris, mut verts) = (0u64, 0u64, 0u64);
        let (mut set_pass, mut lod_reduced, mut objects) = (0u64, 0u64, 0u64);
        let instanced = self.instancing_enabled && !self.instance_batches.is_empty();
        for (order_slot, order) in [&self.opaque_order, &self.blend_order].into_iter().enumerate() {
            // With instancing the opaque ones are counted further below, by batches.
            if order_slot == 0 && instanced {
                continue;
            }
            let mut current_pipeline = usize::MAX;
            let mut current_material: Option<*const wgpu::BindGroup> = None;
            for &(scene_index, draw_index) in order.iter() {
                let Some(scene) = self.scenes.get(scene_index) else { continue; };
                let Some(draw) = scene.draws.get(draw_index) else { continue; };
                let Some(material) = scene.materials.get(draw.material) else { continue; };
                let pipeline = material.pipeline_index();
                if pipeline != current_pipeline {
                    current_pipeline = pipeline;
                    set_pass += 1;
                }
                let material_ptr = Arc::as_ptr(&material.bind_group);
                if current_material != Some(material_ptr) {
                    current_material = Some(material_ptr);
                    set_pass += 1;
                }
                let lod = draw.lod.load(AtomicOrdering::Relaxed);
                let (v, i) = draw.counts_for_lod(lod);
                verts += u64::from(v);
                tris += u64::from(i / 3);
                batches += 1;
                objects += 1;
                if lod > 0 {
                    lod_reduced += 1;
                }
            }
        }
        if instanced {
            let mut current_pipeline = usize::MAX;
            let mut current_material: Option<*const wgpu::BindGroup> = None;
            for batch in &self.instance_batches {
                let Some(scene) = self.scenes.get(batch.scene_index) else { continue; };
                let Some(draw) = scene.draws.get(batch.draw_index) else { continue; };
                let Some(material) = scene.materials.get(draw.material) else { continue; };
                let pipeline = material.pipeline_index();
                if pipeline != current_pipeline {
                    current_pipeline = pipeline;
                    set_pass += 1;
                }
                let material_ptr = Arc::as_ptr(&material.bind_group);
                if current_material != Some(material_ptr) {
                    current_material = Some(material_ptr);
                    set_pass += 1;
                }
                let (v, i) = draw.counts_for_lod(batch.lod);
                let n = u64::from(batch.count);
                verts += u64::from(v) * n;
                tris += u64::from(i / 3) * n;
                batches += 1;
                objects += n;
                if batch.lod > 0 {
                    lod_reduced += n;
                }
            }
        }

        // --- Shadows ---
        let (mut shadow_casters, mut shadow_tris) = (0u64, 0u64);
        if self.shadows_enabled {
            for cascade in 0..2 {
                for (order_index, &(scene_index, draw_index)) in self.shadow_order[cascade].iter().enumerate() {
                    if let Some(draw) = self.scenes.get(scene_index).and_then(|s| s.draws.get(draw_index)) {
                        shadow_casters += 1;
                        let shadow_lod = self.shadow_lods[cascade].get(order_index).copied().unwrap_or(0);
                        shadow_tris += u64::from(draw.counts_for_lod(shadow_lod).1 / 3);
                    }
                }
            }
        }

        // --- Whole scene and unique geometry on the GPU ---
        let mut candidate_draws = 0u64;
        let (mut total_verts, mut total_tris) = (0u64, 0u64);
        let (mut unique_verts, mut unique_tris, mut geometry_bytes) = (0u64, 0u64, 0u64);
        let mut unique_meshes: HashSet<*const wgpu::Buffer> = HashSet::new();
        let mut unique_materials: HashSet<*const wgpu::BindGroup> = HashSet::new();
        let vertex_size = std::mem::size_of::<model::Vertex>() as u64;
        for (scene_index, scene) in self.scenes.iter().enumerate() {
            if self.effective_visibility.get(scene_index).copied().unwrap_or(false) {
                candidate_draws += scene.draws.len() as u64;
            }
            for material in &scene.materials {
                unique_materials.insert(Arc::as_ptr(&material.bind_group));
            }
            for draw in &scene.draws {
                total_verts += u64::from(draw.num_vertices);
                total_tris += u64::from(draw.num_indices / 3);
                // Copies of the same model share buffers: they are counted only once.
                if unique_meshes.insert(Arc::as_ptr(&draw.vertex_buffer)) {
                    unique_verts += u64::from(draw.num_vertices);
                    unique_tris += u64::from(draw.num_indices / 3);
                    geometry_bytes += u64::from(draw.num_vertices) * vertex_size
                        + u64::from(draw.num_indices) * 4;
                    for lod in draw.lods.iter() {
                        geometry_bytes += u64::from(lod.num_indices) * 4;
                    }
                }
            }
        }
        let culled = candidate_draws.saturating_sub(objects);

        let mut rows: Vec<StatsRow> = Vec::with_capacity(40);
        rows.push(StatsRow::Header("PERFORMANCE"));
        match self.last_frame_stats {
            Some(stats) => {
                rows.push(StatsRow::Item("FPS", format!("{:.0}", stats.fps)));
                rows.push(StatsRow::Item("FRAME TIME", format!("{:.2} ms", stats.frame_ms)));
                rows.push(StatsRow::Item("PEAK", format!("{:.1} ms", stats.worst_ms)));
            }
            None => {
                rows.push(StatsRow::Item("FPS", "-".to_string()));
                rows.push(StatsRow::Item("FRAME TIME", "-".to_string()));
            }
        }
        rows.push(StatsRow::Item(
            "RESOLUTION",
            format!(
                "{}x{} ({:.0}%)",
                self.targets.width,
                self.targets.height,
                RENDER_SCALES[self.render_scale_index] * 100.0
            ),
        ));

        rows.push(StatsRow::Gap);
        rows.push(StatsRow::Header("CAMERA"));
        rows.push(StatsRow::Item("BATCHES (DRAW CALLS)", fmt_count(batches)));
        rows.push(StatsRow::Item("OBJECTS DRAWN", fmt_count(objects)));
        rows.push(StatsRow::Item("SET PASS CALLS", fmt_count(set_pass)));
        rows.push(StatsRow::Item("TRIANGLES", fmt_count(tris)));
        rows.push(StatsRow::Item("VERTICES", fmt_count(verts)));
        rows.push(StatsRow::Item("CULLED DRAWS", fmt_count(culled)));
        rows.push(StatsRow::Item(
            "WITH REDUCED LOD",
            format!("{} / {}", fmt_count(lod_reduced), fmt_count(objects)),
        ));

        rows.push(StatsRow::Gap);
        rows.push(StatsRow::Header("SHADOWS"));
        if self.shadows_enabled {
            rows.push(StatsRow::Item("CASTERS", fmt_count(shadow_casters)));
            rows.push(StatsRow::Item("TRIANGLES", fmt_count(shadow_tris)));
        } else {
            rows.push(StatsRow::Item("STATUS", "disabled".to_string()));
        }

        rows.push(StatsRow::Gap);
        rows.push(StatsRow::Header("SCENE"));
        rows.push(StatsRow::Item("OBJECTS", fmt_count(self.scenes.len() as u64)));
        rows.push(StatsRow::Item("UNIQUE MESHES", fmt_count(unique_meshes.len() as u64)));
        rows.push(StatsRow::Item("MATERIALES", fmt_count(unique_materials.len() as u64)));
        rows.push(StatsRow::Item("VERTICES TOTALES", fmt_count(total_verts)));
        rows.push(StatsRow::Item("TOTAL TRIANGLES", fmt_count(total_tris)));

        rows.push(StatsRow::Gap);
        rows.push(StatsRow::Header("GPU GEOMETRY"));
        rows.push(StatsRow::Item("UNIQUE VERTICES", fmt_count(unique_verts)));
        rows.push(StatsRow::Item("UNIQUE TRIANGLES", fmt_count(unique_tris)));
        rows.push(StatsRow::Item("MEMORY (VB+IB+LOD)", fmt_bytes(geometry_bytes)));

        rows.push(StatsRow::Gap);
        let gpu: String = self.gpu_name.chars().take(24).collect();
        rows.push(StatsRow::Item("GPU", gpu));
        rows
    }

    // ------------------------------------------------------------ gizmo

    fn gizmo_view(&self) -> GizmoView {
        let (w, h) = (self.config.width as f32, self.config.height as f32);
        GizmoView {
            view_proj: self.camera.view_proj(w / h.max(1.0)),
            eye: self.camera.eye(),
            size: Vec2::new(w, h),
        }
    }

    /// Generates this frame's gizmo geometry (before opening the passes).
    fn prepare_gizmo(&mut self) {
        let view = self.gizmo_view();
        let selected = self
            .selected
            .and_then(|i| self.selected_world_transform(i));
        self.gizmo.prepare(&self.queue, &view, self.edit_mode, selected);
    }

    /// Processes the mouse for the gizmo and click selection.
    /// Returns `true` if the gizmo keeps the event (the camera must not see it).
    fn handle_gizmo_event(&mut self, event: &WindowEvent) -> bool {
        match event {
            WindowEvent::CursorMoved { position, .. } => {
                let cursor = Vec2::new(position.x as f32, position.y as f32);
                self.gizmo.cursor = cursor;
                if self.gizmo.is_dragging() {
                    let view = self.gizmo_view();
                    if let Some(t) = self.gizmo.drag_update(&view, cursor) {
                        if let Some(index) = self.selected {
                            match self.selected_world_transform(index) {
                                Some(old) => self.apply_group_transform(index, old, t),
                                None => self.set_selected_world_transform(index, t),
                            }
                        }
                    }
                }
                false
            }
            WindowEvent::MouseInput {
                state,
                button: MouseButton::Left,
                ..
            } => {
                if *state == ElementState::Pressed {
                    if let Some(transform) = self.selected.and_then(|i| self.selected_world_transform(i)) {
                        let view = self.gizmo_view();
                        if self.gizmo.begin_drag(&view, self.edit_mode, transform) {
                            self.push_undo();
                            // It also counts as a possible click: the double click on the center
                            // of the model lands right on top of the gizmo's central square.
                            self.press_pos = Some(self.gizmo.cursor);
                            return true;
                        }
                    }
                    self.press_pos = Some(self.gizmo.cursor);
                } else {
                    let on_gizmo = self.gizmo.end_drag();
                    // If it barely moved between press and release, it is a click.
                    if let Some(p) = self.press_pos.take() {
                        let cursor = self.gizmo.cursor;
                        if p.distance(cursor) < CLICK_TOLERANCE {
                            let additive = !on_gizmo && self.additive_selection_modifier();
                            // A click on the gizmo counts as a click on the selected model.
                            let hit = if on_gizmo {
                                self.selected
                            } else if additive {
                                self.pick_model_at(cursor)
                            } else {
                                self.pick_model(cursor)
                            };
                            if additive {
                                if let Some(index) = hit {
                                    self.toggle_select(index);
                                }
                                // An additive click doesn't form a double click: it doesn't focus the camera.
                                self.last_click = None;
                            } else {
                                self.register_click(cursor, hit);
                            }
                        }
                    }
                }
                false
            }
            WindowEvent::Focused(false) => {
                self.gizmo.cancel();
                false
            }
            _ => false,
        }
    }

    /// Records a click and, if it is the second of a double click on a focusable object, centers the camera.
    fn register_click(&mut self, cursor: Vec2, hit: Option<usize>) {
        let now = Instant::now();
        let is_double = matches!(
            self.last_click,
            Some((time, pos)) if now.duration_since(time) < DOUBLE_CLICK_TIME
                && pos.distance(cursor) < DOUBLE_CLICK_DISTANCE
        );
        if is_double {
            self.last_click = None;
            if let Some(index) = hit {
                self.focus_model(index);
            }
        } else {
            self.last_click = Some((now, cursor));
        }
    }

    /// Centers the camera on model `index` and zooms in until it fits entirely.
    fn focus_model(&mut self, index: usize) {
        let Some(scene) = self.scenes.get(index) else {
            return;
        };
        if scene.is_ground || !self.effective_visibility.get(index).copied().unwrap_or(scene.visible) {
            return;
        }
        let name = scene.name.clone();
        let mut bounds_min = Vec3::INFINITY;
        let mut bounds_max = Vec3::NEG_INFINITY;
        let mut included = false;
        for (candidate_index, candidate) in self.scenes.iter().enumerate() {
            if candidate.is_ground || candidate.draws.is_empty()
                || !self.effective_visibility.get(candidate_index).copied().unwrap_or(false)
            {
                continue;
            }
            // Double click on an Empty Group focuses the union of all its descendants.
            let mut belongs = candidate_index == index;
            let mut cursor = candidate.parent;
            let mut steps = 0;
            while !belongs {
                let Some(parent) = cursor else { break; };
                if parent == index { belongs = true; break; }
                cursor = self.scenes.get(parent).and_then(|item| item.parent);
                steps += 1;
                if steps > self.scenes.len() { break; }
            }
            if !belongs { continue; }
            let world = self.world_matrices.get(candidate_index).copied()
                .unwrap_or_else(|| candidate.transform.matrix());
            let (center, radius) = candidate.world_sphere_with_matrix(world);
            let extent = Vec3::splat(radius.max(0.001));
            bounds_min = bounds_min.min(center - extent);
            bounds_max = bounds_max.max(center + extent);
            included = true;
        }
        if !included { return; }
        let center = (bounds_min + bounds_max) * 0.5;
        let radius = (bounds_max - center).length().max(0.001);
        let aspect = self.config.width as f32 / self.config.height.max(1) as f32;
        self.camera.focus(center, radius, aspect);
        println!("Camera centered on: {name}");
    }

    /// `true` if Ctrl or Shift are held: the click adds to or removes from the selection.
    fn additive_selection_modifier(&self) -> bool {
        self.keys_down.contains(&KeyCode::ControlLeft)
            || self.keys_down.contains(&KeyCode::ControlRight)
            || self.keys_down.contains(&KeyCode::ShiftLeft)
            || self.keys_down.contains(&KeyCode::ShiftRight)
    }

    /// Pure raycast: closest object under the cursor, without touching the selection.
    fn pick_model_at(&self, cursor: Vec2) -> Option<usize> {
        let view = self.gizmo_view();
        let (origin, dir) = view.ray(cursor);
        self.scenes
            .iter()
            .enumerate()
            // The ground takes part in picking just like any other mesh.
            // Its flat geometry uses the same robust AABB test as Scene::pick.
            .filter(|(i, _)| self.effective_visibility.get(*i).copied().unwrap_or(false))
            .filter_map(|(i, scene)| {
                let world = self.world_matrices.get(i).copied().unwrap_or_else(|| scene.transform.matrix());
                scene.pick_with_matrix(origin, dir, world).map(|t| (i, t))
            })
            .min_by(|a, b| a.1.total_cmp(&b.1))
            .map(|(index, _)| index)
    }

    /// Selects the closest object under the cursor; a click on empty space deselects.
    /// Returns the object that was under the cursor (`None` if it was empty space).
    fn pick_model(&mut self, cursor: Vec2) -> Option<usize> {
        let hit = self.pick_model_at(cursor);
        // A click without a modifier leaves the selection on that single object. Multi-selection
        // is also checked: when clicking on the already selected primary
        // nothing used to change and the others kept their outline.
        if self.selection.len() > 1 || self.selected != hit || self.selection_primary != hit {
            self.set_selection(hit.into_iter().collect(), hit);
        }
        hit
    }

    // ------------------------------------------------------------ model editing

    /// -1, 0 or +1 depending on which key of the pair is held.
    fn key_axis(&self, negative: KeyCode, positive: KeyCode) -> f32 {
        f32::from(self.keys_down.contains(&positive)) - f32::from(self.keys_down.contains(&negative))
    }

    /// Applies the held keys to the selected model.
    fn edit_selected(&mut self, dt: f32) {
        let h = self.key_axis(KeyCode::ArrowLeft, KeyCode::ArrowRight);
        let v = self.key_axis(KeyCode::ArrowDown, KeyCode::ArrowUp);
        let y = self.key_axis(KeyCode::PageDown, KeyCode::PageUp);
        if h == 0.0 && v == 0.0 && y == 0.0 {
            self.edit_history_active = false;
            return;
        }
        let Some(index) = self.selected else {
            self.edit_history_active = false;
            return;
        };
        let Some(mut t) = self.selected_world_transform(index) else {
            return;
        };
        let old_transform = t;
        if !self.edit_history_active {
            self.push_undo();
            self.edit_history_active = true;
        }

        let shift = self.keys_down.contains(&KeyCode::ShiftLeft) || self.keys_down.contains(&KeyCode::ShiftRight);
        let ctrl = self.keys_down.contains(&KeyCode::ControlLeft) || self.keys_down.contains(&KeyCode::ControlRight);
        let speed = if shift {
            FAST_MULTIPLIER
        } else if ctrl {
            SLOW_MULTIPLIER
        } else {
            1.0
        };
        // Horizontal axes of the camera: the arrows move "as seen on screen".
        let (right, forward) = self.camera.ground_axes();

        match self.edit_mode {
            EditMode::Move => {
                t.position += (right * h + forward * v + Vec3::Y * y) * (MOVE_SPEED * speed * dt);
            }
            EditMode::Rotate => {
                let step = (ROTATE_SPEED_DEG * speed * dt).to_radians();
                let yaw = Quat::from_axis_angle(Vec3::Y, h * step);
                let pitch = Quat::from_axis_angle(right, -v * step);
                let roll = Quat::from_axis_angle(-forward, y * step);
                // Rotations on WORLD axes (multiplied on the left).
                t.rotation = (yaw * pitch * roll * t.rotation).normalize();
            }
            EditMode::Scale => {
                let amount = (v + y).clamp(-1.0, 1.0);
                t.scale = (t.scale * (SCALE_RATE * speed * dt * amount).exp()).clamp(Vec3::splat(MIN_SCALE), Vec3::splat(MAX_SCALE));
            }
        }
        self.apply_group_transform(index, old_transform, t);
    }

    /// Resets rotation and scale of the selected model (keeps the position).
    fn reset_selected(&mut self) {
        self.sync_selection();
        let mut indices: Vec<usize> = self.selection.iter().copied().filter(|&i| i < self.scenes.len()).collect();
        if indices.is_empty() {
            return;
        }
        indices.sort_unstable();
        self.push_undo();
        for index in indices {
            let Some(world) = self.selected_world_transform(index) else { continue; };
            let t = Transform { position: world.position, ..Default::default() };
            self.set_selected_world_transform(index, t);
        }
    }

    fn begin_rename_selected(&mut self) {
        let Some(index) = self.selected else { return; };
        let Some(current_name) = self.scenes.get(index).map(|scene| scene.name.clone()) else { return; };
        self.settings_ui.begin_rename(index, &current_name);
    }

    fn select_next(&mut self) {
        let candidates: Vec<usize> = self.scenes.iter().enumerate()
            .filter(|(index, _)| self.effective_visibility.get(*index).copied().unwrap_or(false))
            .map(|(index, _)| index)
            .collect();
        if candidates.is_empty() {
            self.selected = None;
            self.write_post_uniform();
            return;
        }
        self.gizmo.cancel();
        let next = self.selected
            .and_then(|current| candidates.iter().position(|&index| index == current))
            .map(|position| candidates[(position + 1) % candidates.len()])
            .unwrap_or(candidates[0]);
        self.selected = Some(next);
        self.write_post_uniform();
    }

    fn remove_selected(&mut self) {
        self.sync_selection();
        let mut indices: Vec<usize> = self.selection.iter().copied().filter(|&i| i < self.scenes.len()).collect();
        if indices.is_empty() {
            return;
        }
        // From highest to lowest index: when deleting one, the lower indices don't shift.
        indices.sort_unstable_by(|a, b| b.cmp(a));
        self.push_undo();
        self.gizmo.cancel();
        for index in indices {
            self.remove_scene_at(index);
        }
        // After deleting nothing is selected: choose with a click or with Tab.
        self.selected = None;
        self.selection.clear();
        self.selection_primary = None;
        self.refresh_world_transforms();
        self.write_post_uniform();
        self.shadow_dirty = true;
    }

    /// Deletes an object (its direct children move to the root) without touching undo or the selection.
    fn remove_scene_at(&mut self, index: usize) {
        if index >= self.scenes.len() {
            return;
        }
        self.refresh_world_transforms();
        // If a parent is deleted, its direct children move to the root keeping their world transform.
        for child in 0..self.scenes.len() {
            if child == index || self.scenes[child].parent != Some(index) { continue; }
            let world = self.world_matrices[child];
            let (scale, rotation, position) = world.to_scale_rotation_translation();
            self.scenes[child].parent = None;
            self.scenes[child].set_transform(&self.queue, Transform { position, rotation, scale });
        }
        let removed = self.scenes.remove(index);
        for scene in &mut self.scenes {
            if let Some(parent) = scene.parent {
                scene.parent = if parent == index { None } else if parent > index { Some(parent - 1) } else { Some(parent) };
            }
        }
        if removed.is_ground {
            // Deleting the ground also deletes its state in the F1 panel.
            self.ground_enabled = false;
        }
        println!("Object deleted: {}", removed.name);
    }

    /// Changes an object's parent (`None` = root), keeping its world position.
    /// Used by the hierarchy drag and drop.
    /// Drag and drop in the hierarchy: if the dragged object is part of a
    /// multi-selection, all the selected ones are reparented (a single undo step).
    fn reparent_with_selection(&mut self, child: usize, parent: Option<usize>) {
        self.sync_selection();
        if self.selection.len() > 1 && self.selection.contains(&child) {
            let mut items: Vec<usize> = self
                .selection
                .iter()
                .copied()
                .filter(|&index| {
                    index < self.scenes.len() && Some(index) != parent && !self.has_selected_ancestor(index)
                })
                .collect();
            if items.is_empty() {
                return;
            }
            items.sort_unstable();
            self.push_undo();
            for index in items {
                self.reparent_object(index, parent, false);
            }
        } else {
            self.reparent_object(child, parent, true);
        }
    }

    fn reparent_object(&mut self, child_index: usize, new_parent: Option<usize>, record_undo: bool) {
        if child_index >= self.scenes.len() {
            return;
        }
        let Some(parent_index) = new_parent else {
            self.unparent_object(child_index, record_undo);
            return;
        };
        if child_index == parent_index || parent_index >= self.scenes.len() {
            return;
        }
        self.refresh_world_transforms();
        // Avoids cycles: the new parent can't be the child itself nor one of its descendants.
        let mut cursor = Some(parent_index);
        let mut steps = 0;
        while let Some(index) = cursor {
            if index == child_index || steps > self.scenes.len() {
                eprintln!("cannot create a circular or invalid parent-child relationship");
                return;
            }
            cursor = self.scenes.get(index).and_then(|scene| scene.parent);
            steps += 1;
        }
        let child_world = self.world_matrices[child_index];
        let parent_world = self.world_matrices[parent_index];
        let local = parent_world.inverse() * child_world;
        let (scale, rotation, position) = local.to_scale_rotation_translation();
        if record_undo {
            self.push_undo();
        }
        self.scenes[child_index].parent = Some(parent_index);
        self.scenes[child_index].set_transform(&self.queue, Transform { position, rotation, scale });
        self.refresh_world_transforms();
        self.shadow_dirty = true;
    }

    /// Takes an object out of its parent without it changing place in the world.
    fn unparent_object(&mut self, index: usize, record_undo: bool) {
        if index >= self.scenes.len() || self.scenes[index].parent.is_none() { return; }
        self.refresh_world_transforms();
        let world = self.world_matrices[index];
        let (scale, rotation, position) = world.to_scale_rotation_translation();
        if record_undo {
            self.push_undo();
        }
        self.scenes[index].parent = None;
        self.scenes[index].set_transform(&self.queue, Transform { position, rotation, scale });
        self.refresh_world_transforms();
        self.shadow_dirty = true;
    }

    fn create_empty_group(&mut self) {
        self.refresh_world_transforms();
        self.push_undo();
        let mut group = Scene::empty("Empty Group");
        if let Some(index) = self.selected {
            if let Some(world) = self.world_matrices.get(index).copied() {
                let (scale, rotation, position) = world.to_scale_rotation_translation();
                group.set_transform(&self.queue, Transform { position, rotation, scale });
            }
        }
        self.scenes.push(group);
        self.selected = Some(self.scenes.len() - 1);
        self.refresh_world_transforms();
        self.write_post_uniform();
        self.gizmo.cancel();
        println!("Empty group created");
    }

    /// Opens the native picker and allows importing GLB/GLTF from any folder.
    fn open_model_dialog(&mut self) {
        let assets_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("assets");
        let mut dialog = rfd::FileDialog::new()
            .set_title("Import 3D model")
            .add_filter("glTF / GLB models", &["glb", "gltf"]);
        if assets_dir.is_dir() {
            dialog = dialog.set_directory(assets_dir);
        }
        if let Some(path) = dialog.pick_file() {
            self.add_model(&path);
        }
    }

    fn add_model(&mut self, path: &Path) {
        let ext = path.extension().and_then(|e| e.to_str()).map(str::to_ascii_lowercase);
        if !matches!(ext.as_deref(), Some("glb" | "gltf")) {
            eprintln!("{}: unsupported format; select a .glb or .gltf file", path.display());
            return;
        }
        if !path.is_file() {
            eprintln!("model file not found: {}", path.display());
            return;
        }
        self.refresh_world_transforms();
        // If the same GLB is already in the scene, its GPU buffers and materials are reused.
        // This way dragging the same file several times doesn't duplicate hundreds of thousands of vertices in VRAM.
        let requested_key = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
        let shared_template = self.scenes.iter().find(|scene| {
            matches!(&scene.source, SceneSource::Gltf(existing) if existing.canonicalize().unwrap_or_else(|_| existing.clone()) == requested_key)
        });
        let loaded_scene = if let Some(template) = shared_template {
            Ok(template.duplicate_shared(&self.device, &self.object_layout))
        } else {
            Scene::load_gltf(&self.device, &self.queue, path, &self.material_layout, &self.object_layout)
        };
        match loaded_scene {
            Ok(mut scene) => {
                // Each model measures radius 1 * scale: it is placed right after the last one, without overlapping.
                let right_edge = self
                    .scenes
                    .iter()
                    .enumerate()
                    .filter(|(i, s)| !s.is_ground && self.effective_visibility.get(*i).copied().unwrap_or(s.visible) && !s.draws.is_empty())
                    .map(|(i, s)| {
                        let (center, radius) = s.world_sphere_with_matrix(self.world_matrices[i]);
                        center.x + radius
                    })
                    .fold(f32::NEG_INFINITY, f32::max);
                let position = if right_edge.is_finite() {
                    Vec3::new(right_edge + 1.25, self.ground_y - scene.bounds.0.y, 0.0)
                } else {
                    Vec3::new(0.0, self.ground_y - scene.bounds.0.y, 0.0)
                };
                scene.set_transform(
                    &self.queue,
                    Transform {
                        position,
                        ..Default::default()
                    },
                );
                self.push_undo();
                self.scenes.push(scene);
                let new_index = self.scenes.len() - 1;
                self.selected = Some(new_index);
                self.selection.clear();
                self.selection.insert(new_index);
                self.selection_primary = Some(new_index);
                // Immediately updates the parallel arrays (matrices and visibility).
                // Without this, some actions after the import could query
                // an index that didn't exist yet until the next update cycle.
                self.refresh_world_transforms();
                self.write_post_uniform();
                self.gizmo.cancel();
                self.shadow_dirty = true;
                println!("Model added to the scene: {}", path.display());
            }
            Err(e) => eprintln!("could not import the model {}: {e}", path.display()),
        }
    }

    fn duplicate_selected(&mut self) {
        self.sync_selection();
        let mut indices: Vec<usize> = self
            .selection
            .iter()
            .copied()
            .filter(|&i| self.scenes.get(i).is_some_and(|scene| !scene.is_ground))
            .collect();
        if indices.is_empty() {
            return;
        }
        indices.sort_unstable();
        self.push_undo();
        let mut created: Vec<usize> = Vec::with_capacity(indices.len());
        for index in indices {
            if let Some(new_index) = self.duplicate_scene(index) {
                created.push(new_index);
            }
        }
        let last = created.last().copied();
        if last.is_some() {
            self.set_selection(created, last);
        }
        self.gizmo.cancel();
        self.write_post_uniform();
    }

    /// Duplicates an object (shared mesh) without touching undo or the selection.
    /// Returns the index of the duplicate.
    fn duplicate_scene(&mut self, index: usize) -> Option<usize> {
        self.refresh_world_transforms();
        let original = self.scenes.get(index)?;
        let original_name = original.name.clone();
        let original_world = self.world_matrices.get(index).copied().unwrap_or_else(|| original.transform.matrix());
        let visible = original.visible;
        let parent = original.parent;
        let offset = (original.world_sphere_with_matrix(original_world).1 * 1.35).max(0.65);
        let (camera_right, _) = self.camera.ground_axes();
        let mut duplicate_world = original_world;
        let (world_scale, world_rotation, mut world_position) = duplicate_world.to_scale_rotation_translation();
        world_position += camera_right * offset;
        duplicate_world = Transform { position: world_position, rotation: world_rotation, scale: world_scale }.matrix();
        let parent_world = parent.and_then(|p| self.world_matrices.get(p).copied()).unwrap_or(Mat4::IDENTITY);
        let local = parent_world.inverse() * duplicate_world;
        let (local_scale, local_rotation, local_position) = local.to_scale_rotation_translation();
        let transform = Transform { position: local_position, rotation: local_rotation, scale: local_scale };
        if original.is_ground {
            eprintln!("the ground cannot be duplicated from the Outliner");
            return None;
        }
        let mut duplicate = original.duplicate_shared(&self.device, &self.object_layout);
        duplicate.name = format!("{original_name} Copy");
        duplicate.visible = visible;
        duplicate.parent = parent;
        duplicate.set_transform(&self.queue, transform);
        self.scenes.push(duplicate);
        self.refresh_world_transforms();
        self.shadow_dirty = true;
        println!("Object duplicated (shared mesh): {}", self.scenes.last().unwrap().name);
        Some(self.scenes.len() - 1)
    }

    fn scene_document_contents(&self) -> String {
        let base = without_verbatim_prefix(PathBuf::from(env!("CARGO_MANIFEST_DIR")));
        let mut contents = String::from("RUSTENGINE_SCENE|2\n# SELECTED|index (- = none)\n");
        contents.push_str(&format!("SELECTED|{}\n", self.selected.map_or_else(|| "-".to_string(), |index| index.to_string())));
        // Current view, to reopen the scene just as it was being worked on.
        let eye = self.camera.eye();
        let target = self.camera.target();
        contents.push_str(&format!(
            "# CAMERA|{:.9}|{:.9}|{:.9}|{:.9}|{:.9}|{:.9}\n",
            eye.x, eye.y, eye.z, target.x, target.y, target.z
        ));
        contents.push_str("# OBJ|source|visible|name_hex|px|py|pz|qx|qy|qz|qw|sx|sy|sz|parent_index\n");
        for scene in &self.scenes {
            let source = match &scene.source {
                SceneSource::Gltf(asset_path) => {
                    let asset = without_verbatim_prefix(asset_path.clone());
                    let stored_path = asset.strip_prefix(&base).unwrap_or(asset.as_path());
                    format!("M:{}", hex_encode(&stored_path.to_string_lossy()))
                }
                SceneSource::Primitive(kind) => format!("P:{}", primitive_code(*kind)),
                SceneSource::Ground => "G".to_string(),
                SceneSource::Sphere => "S".to_string(),
                SceneSource::Empty => "E".to_string(),
            };
            let t = scene.transform;
            let q = t.rotation;
            contents.push_str(&format!(
                "OBJ|{}|{}|{}|{:.9}|{:.9}|{:.9}|{:.9}|{:.9}|{:.9}|{:.9}|{:.9}|{:.9}|{:.9}\n",
                source, u8::from(scene.visible), hex_encode(&scene.name),
                t.position.x, t.position.y, t.position.z,
                q.x, q.y, q.z, q.w,
                t.scale.x, t.scale.y, t.scale.z,
            ));
            let _ = contents.pop();
            contents.push_str(&format!("{}\n", scene.parent.map_or_else(|| "-".to_string(), |p| p.to_string())));
        }
        contents
    }

    fn restore_scene_document(&mut self, contents: &str, base: &Path, focus_camera: bool) -> Result<(), String> {
        let stored = parse_scene_document(contents)?;
        let stored_selected = stored.selected;
        let has_selection_record = stored.has_selection_record;
        let stored_camera = stored.camera;
        let mut loaded: Vec<Scene> = Vec::with_capacity(stored.objects.len());
        // The same GLB file is imported once. The following objects reuse
        // vertex/index buffers and material bind groups through Arc.
        let mut gltf_templates: std::collections::HashMap<PathBuf, usize> = std::collections::HashMap::new();
        for object in stored.objects {
            let source = object.source.as_str();
            let result: Result<Scene, String> = if source == "G" {
                Ok(Scene::ground(
                    &self.device, &self.queue, &self.material_layout, &self.object_layout,
                    object.transform.position.y + 0.0015,
                ))
            } else if source == "S" {
                Ok(Scene::sphere(&self.device, &self.queue, &self.material_layout, &self.object_layout))
            } else if source == "E" {
                Ok(Scene::empty("Empty Group"))
            } else if let Some(code) = source.strip_prefix("P:") {
                match code.parse::<u8>().ok().and_then(primitive_from_code) {
                    Some(kind) => Ok(Scene::primitive(&self.device, &self.queue, &self.material_layout, &self.object_layout, kind)),
                    None => Err("unknown primitive type".to_string()),
                }
            } else if let Some(encoded_path) = source.strip_prefix("M:") {
                match hex_decode(encoded_path) {
                    Ok(path_text) => {
                        let mut asset_path = PathBuf::from(path_text);
                        if asset_path.is_relative() {
                            // Paths are saved relative to the project, but the scene may
                            // live in `scenes/`: it is tried next to the scene, at the root of the
                            // project and in the scene's parent folder.
                            let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
                            let candidates = [
                                base.join(&asset_path),
                                manifest.join(&asset_path),
                                base.parent().map_or_else(PathBuf::new, |dir| dir.join(&asset_path)),
                            ];
                            asset_path = candidates
                                .into_iter()
                                .find(|candidate| candidate.is_file())
                                .unwrap_or_else(|| base.join(&asset_path));
                        } else if !asset_path.is_file() {
                            // Scene saved in another folder or machine (absolute paths used to be
                            // written). The same file is searched by name in `assets/`.
                            if let Some(name) = asset_path.file_name() {
                                let candidate = base.join("assets").join(name);
                                if candidate.is_file() {
                                    asset_path = candidate;
                                }
                            }
                        }
                        let cache_key = asset_path.canonicalize().unwrap_or_else(|_| asset_path.clone());
                        if let Some(&template_index) = gltf_templates.get(&cache_key) {
                            Ok(loaded[template_index].duplicate_shared(&self.device, &self.object_layout))
                        } else {
                            match Scene::load_gltf(&self.device, &self.queue, &asset_path, &self.material_layout, &self.object_layout) {
                                Ok(scene) => {
                                    gltf_templates.insert(cache_key, loaded.len());
                                    Ok(scene)
                                }
                                Err(error) => Err(format!("{}: {error}", asset_path.display())),
                            }
                        }
                    }
                    Err(error) => Err(error),
                }
            } else {
                Err("unknown object type".to_string())
            };

            match result {
                Ok(mut scene) => {
                    scene.name = object.name;
                    scene.visible = object.visible;
                    scene.set_transform(&self.queue, object.transform);
                    scene.parent = object.parent;
                    loaded.push(scene);
                }
                Err(error) => return Err(format!("could not rebuild an object: {error}")),
            }
        }

        self.ground_enabled = loaded.iter().any(|scene| scene.is_ground && scene.visible);
        let restored_ground_y = loaded
            .iter()
            .find(|scene| scene.is_ground)
            .map(|ground| ground.transform.position.y + 0.0015)
            .or_else(|| {
                loaded
                    .iter()
                    .filter(|scene| !scene.is_ground)
                    .map(|scene| {
                        let world = scene.transform.matrix();
                        model::aabb_corners(scene.bounds.0, scene.bounds.1)
                            .iter()
                            .map(|corner| world.transform_point3(*corner).y)
                            .fold(f32::INFINITY, f32::min)
                    })
                    .filter(|height| height.is_finite())
                    .reduce(f32::min)
            })
            .unwrap_or(0.0);
        self.ground_y = restored_ground_y;
        self.scenes = loaded;
        self.refresh_world_transforms();
        self.selected = if has_selection_record {
            stored_selected.filter(|&index| self.scenes.get(index).is_some() && self.effective_visibility.get(index).copied().unwrap_or(false))
        } else {
            self.scenes.iter().position(|scene| scene.visible && !scene.is_ground)
                .or_else(|| self.scenes.iter().position(|scene| scene.visible))
        };
        self.gizmo.cancel();
        self.edit_history_active = false;
        self.write_post_uniform();
        self.shadow_dirty = true;
        if focus_camera {
            if let Some((eye, target)) = stored_camera {
                // The scene stores the view that was being worked with.
                self.camera = OrbitCamera::new(eye, target);
            } else if let Some(index) = self.selected {
                let world = self.world_matrices.get(index).copied().unwrap_or(Mat4::IDENTITY);
                let (center, radius) = self.scenes[index].world_sphere_with_matrix(world);
                let aspect = self.config.width as f32 / self.config.height.max(1) as f32;
                self.camera.focus(center, radius, aspect);
            }
        }
        Ok(())
    }

    fn push_undo(&mut self) {
        self.undo_stack.push(self.scene_document_contents());
        if self.undo_stack.len() > 64 { self.undo_stack.remove(0); }
        self.redo_stack.clear();
    }

    fn undo_scene(&mut self) {
        let Some(snapshot) = self.undo_stack.pop() else { return; };
        let current = self.scene_document_contents();
        match self.restore_scene_document(&snapshot, Path::new(env!("CARGO_MANIFEST_DIR")), false) {
            Ok(()) => {
                self.redo_stack.push(current);
                println!("Undo");
            }
            Err(error) => {
                self.undo_stack.push(snapshot);
                eprintln!("could not undo: {error}");
            }
        }
    }

    fn redo_scene(&mut self) {
        let Some(snapshot) = self.redo_stack.pop() else { return; };
        let current = self.scene_document_contents();
        match self.restore_scene_document(&snapshot, Path::new(env!("CARGO_MANIFEST_DIR")), false) {
            Ok(()) => {
                self.undo_stack.push(current);
                println!("Redo");
            }
            Err(error) => {
                self.redo_stack.push(snapshot);
                eprintln!("could not redo: {error}");
            }
        }
    }

    /// Saves to the current file (Ctrl+S).
    fn save_scene_document(&mut self) {
        let path = self.document_path.clone();
        self.save_scene_to(path);
    }

    /// Saves to `path` and makes it the scene's current file.
    fn save_scene_to(&mut self, path: PathBuf) {
        match write_scene_file(&path, &self.scene_document_contents()) {
            Ok(()) => {
                self.document_path = path;
                println!("Scene saved: {}", self.document_path.display());
            }
            Err(error) => eprintln!("could not save the scene {}: {error}", path.display()),
        }
    }

    /// Save as (Ctrl+Shift+S): each `.vscene` file is an independent scene.
    fn save_scene_as(&mut self) {
        let mut dialog = rfd::FileDialog::new()
            .set_title("Save scene as")
            .add_filter("Engine scene", &["vscene"])
            .set_directory(self.document_directory());
        if let Some(name) = self.document_path.file_name().and_then(|name| name.to_str()) {
            dialog = dialog.set_file_name(name);
        }
        if let Some(mut path) = dialog.save_file() {
            if path.extension().is_none() {
                path.set_extension("vscene");
            }
            self.save_scene_to(path);
        }
    }

    /// Scenes folder: the current file's or `scenes/` in the project. If the current
    /// scene is the default one (project root) it starts in `scenes/` to group
    /// the named scenes.
    fn document_directory(&self) -> PathBuf {
        let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        match self.document_path.parent() {
            Some(dir) if dir.is_dir() && dir != manifest => dir.to_path_buf(),
            _ => scenes_dir(),
        }
    }

    /// Open scene (Ctrl+O): picks a `.vscene` from any folder.
    fn open_scene_dialog(&mut self) {
        let dialog = rfd::FileDialog::new()
            .set_title("Open scene")
            .add_filter("Engine scene", &["vscene"])
            .set_directory(self.document_directory());
        if let Some(path) = dialog.pick_file() {
            self.load_scene_from(path);
        }
    }

    fn load_scene_from(&mut self, path: PathBuf) {
        let contents = match fs::read_to_string(&path) {
            Ok(contents) => contents,
            Err(error) => {
                eprintln!("could not open {}: {error}", path.display());
                return;
            }
        };
        self.push_undo();
        if let Err(error) = self.restore_scene_document(
            &contents,
            path.parent().unwrap_or_else(|| Path::new(".")),
            true,
        ) {
            self.undo_stack.pop();
            eprintln!("could not load {}: {error}", path.display());
            return;
        }
        self.document_path = path;
        println!("Scene loaded: {} objects ({})", self.scenes.len(), self.document_path.display());
    }

    /// New scene: empties the scene leaving only the editor ground.
    fn new_scene(&mut self) {
        self.push_undo();
        self.scenes.retain(|scene| scene.is_ground);
        for scene in &mut self.scenes {
            scene.parent = None;
        }
        self.selected = None;
        self.selection.clear();
        self.gizmo.cancel();
        self.edit_history_active = false;
        self.ground_enabled = self.scenes.iter().any(|scene| scene.is_ground && scene.visible);
        self.refresh_world_transforms();
        self.shadow_dirty = true;
        self.document_path = scene_document_path();
        println!("New scene");
    }

    /// Creates a primitive as a normal editor object (selection, gizmo and shadows).
    fn create_primitive(&mut self, kind: PrimitiveKind) {
        let mut scene = Scene::primitive(
            &self.device,
            &self.queue,
            &self.material_layout,
            &self.object_layout,
            kind,
        );
        // Places the object to the right of the current target, on the horizontal plane
        // of the camera. Avoids depending on the world X axis if the camera is rotated.
        let (camera_right, _) = self.camera.ground_axes();
        let target = self.camera.target();
        let position_xz = target + camera_right * 2.15;
        // Rests the object's base on the measured height of the ground (normalized model included).
        let y = self.ground_y - scene.bounds.0.y;
        scene.set_transform(
            &self.queue,
            Transform {
                position: Vec3::new(position_xz.x, y, position_xz.z),
                ..Default::default()
            },
        );
        scene.name = kind.label().to_string();
        self.push_undo();
        self.scenes.push(scene);
        let new_index = self.scenes.len() - 1;
        self.selected = Some(new_index);
        let (center, radius) = self.scenes[new_index].world_sphere();
        let aspect = self.config.width as f32 / self.config.height.max(1) as f32;
        self.camera.focus(center, radius, aspect);
        self.write_post_uniform();
        self.gizmo.cancel();
        self.shadow_dirty = true;
        println!("Created: {}", kind.label());
    }

    /// `dt` = seconds elapsed since the previous frame.
    fn update(&mut self, dt: f32) {
        self.last_dt = dt;
        self.sync_selection();
        self.edit_selected(dt);
        self.refresh_world_transforms();
        self.camera.update(dt);
        let aspect = self.config.width as f32 / self.config.height as f32;
        let eye = self.camera.eye();

        self.sun_azimuth =
            (self.sun_azimuth + SUN_ORBIT_DEG_PER_SEC.to_radians() * dt) % std::f32::consts::TAU;
        let elevation = SUN_ELEVATION_DEG.to_radians();
        let (sin_az, cos_az) = self.sun_azimuth.sin_cos();
        // Direction TOWARD the sun (the same spherical convention as camera.rs).
        let sun_dir = Vec3::new(elevation.cos() * sin_az, elevation.sin(), elevation.cos() * cos_az);

        // The light projection and the mesh list are recomputed only when
        // something that affects the shadows changes. The camera doesn't invalidate the map.
        if self.shadows_enabled {
            if SUN_ORBIT_DEG_PER_SEC != 0.0 {
                self.shadow_dirty = true;
            }
            // The framing follows the camera: if it moves or turns enough it must be redone.
            // The threshold is proportional to the framing size, so the map is reused for several
            // consecutive frames instead of being rebuilt at every step.
            if !self.shadow_dirty {
                let threshold = (self.shadow_fit_extent * SHADOW_FIT_MOVE_FRACTION).max(0.25);
                let moved = self
                    .camera
                    .eye()
                    .distance(self.shadow_fit_eye)
                    .max(self.camera.target().distance(self.shadow_fit_target));
                let aspect_changed = self.shadow_fit_aspect > 0.0
                    && (aspect / self.shadow_fit_aspect - 1.0).abs() > 0.1;
                if moved > threshold || aspect_changed {
                    self.shadow_dirty = true;
                }
            }
            // The frequency is only limited if the shadow pass is really expensive (triangles
            // drawn, not number of objects): with instancing, thousands of cheap copies don't count.
            let shadows_throttled = self.shadow_tris > SHADOW_HEAVY_TRIS
                && self
                    .last_shadow_build
                    .map_or(false, |t| t.elapsed() < shadow_rebuild_interval(self.shadow_tris));
            if self.shadow_dirty && !shadows_throttled {
                self.shadow_pass_due = true;
                self.last_shadow_build = Some(Instant::now());
                // Framing on what the camera sees, bounded: each texel covers less world.
                let resolution = SHADOW_RESOLUTIONS[self.shadow_quality_index] as f32;
                let scene_radius = visible_scene_radius(
                    &self.scenes,
                    &self.world_matrices,
                    &self.effective_visibility,
                );
                // The camera's distance to the target enters the framing: when moving away to
                // see the whole scene the shadows can't end up outside the map.
                let eye_distance = self.camera.eye().distance(self.camera.target());
                let view_span = scene_radius * 1.2 + eye_distance;
                let fit_distance = view_span.clamp(SHADOW_FIT_MIN_DISTANCE, SHADOW_FIT_MAX_DISTANCE);
                // Two cascades: the near one reaches a bit beyond the target (where the
                // subject is) and the far one the rest. This one starts before the cutoff so the blend
                // band has data from both.
                let split = (eye_distance * SHADOW_NEAR_SPLIT_EYE_FACTOR).clamp(
                    fit_distance * SHADOW_NEAR_SPLIT_MIN_FRACTION,
                    fit_distance * SHADOW_NEAR_SPLIT_MAX_FRACTION,
                );
                let far_start = split * (1.0 - SHADOW_CASCADE_OVERLAP);
                let (near_lvp, _near_extent) = directional_light_view_proj_fitted(
                    &self.camera,
                    aspect,
                    sun_dir,
                    0.05,
                    split,
                    resolution,
                );
                let (far_lvp, far_extent) = directional_light_view_proj_fitted(
                    &self.camera,
                    aspect,
                    sun_dir,
                    far_start,
                    fit_distance,
                    resolution,
                );
                self.light_view_proj = near_lvp;
                self.light_view_proj_far = far_lvp;
                self.shadow_split = split;
                self.shadow_fit_eye = self.camera.eye();
                self.shadow_fit_target = self.camera.target();
                self.shadow_fit_aspect = aspect;
                // The total visible framing is dictated by the far cascade: it decides when to redo.
                self.shadow_fit_extent = far_extent;
                for (cascade, matrix) in [near_lvp, far_lvp].into_iter().enumerate() {
                    self.queue.write_buffer(
                        &self.shadow_frame_buffers[cascade],
                        0,
                        bytemuck::cast_slice(&matrix.to_cols_array_2d()),
                    );
                }
                // Casters of each cascade, with the shadow LOD corresponding to its texel
                // (the light projection is orthographic: clip x and y go from -1 to 1).
                let shadow_lod_tolerance = self.lod_error_px * SHADOW_LOD_TEXEL_FACTOR;
                let shadow_lod_enabled = self.lod_enabled;
                let mut orders: [Vec<(usize, usize)>; 2] = [Vec::new(), Vec::new()];
                let mut lods: [Vec<u8>; 2] = [Vec::new(), Vec::new()];
                let mut tris = 0u64;
                for (cascade, matrix) in [near_lvp, far_lvp].into_iter().enumerate() {
                    let row_x = Vec3::new(matrix.x_axis.x, matrix.y_axis.x, matrix.z_axis.x).length();
                    let row_y = Vec3::new(matrix.x_axis.y, matrix.y_axis.y, matrix.z_axis.y).length();
                    let texels_per_unit = 0.5 * resolution * row_x.max(row_y);
                    for (si, scene) in self.scenes.iter().enumerate() {
                        if !self.effective_visibility.get(si).copied().unwrap_or(false)
                            || scene.is_ground || scene.draws.is_empty()
                        {
                            continue;
                        }
                        let scene_world = self.world_matrices.get(si).copied().unwrap_or(Mat4::IDENTITY);
                        // Alpha-mask keeps holes; alpha-blend is excluded for cost.
                        for (di, draw) in scene.draws.iter().enumerate().take(scene.first_blend) {
                            let world = scene_world * draw.local;
                            if aabb_visible(matrix, world, draw.local_min, draw.local_max) {
                                orders[cascade].push((si, di));
                                let shadow_lod = if shadow_lod_enabled {
                                    draw.select_shadow_lod(scene_world, texels_per_unit, shadow_lod_tolerance)
                                } else {
                                    0
                                };
                                lods[cascade].push(shadow_lod);
                                tris += u64::from(draw.counts_for_lod(shadow_lod).1 / 3);
                            }
                        }
                    }
                }
                self.shadow_order = orders;
                self.shadow_lods = lods;
                self.shadow_tris = tris;
                for cascade in 0..2 {
                    self.build_shadow_batches(cascade);
                }
            }
        }

        let light_view_proj = self.light_view_proj;
        let light_view_proj_far = self.light_view_proj_far;
        // Bias in texels -> NDC depth with each cascade's light framing.
        let shadow_resolution = SHADOW_RESOLUTIONS[self.shadow_quality_index] as f32;
        let cascade_texel = |matrix: Mat4| -> (f32, f32) {
            let row_x = Vec3::new(matrix.x_axis.x, matrix.y_axis.x, matrix.z_axis.x).length();
            let row_y = Vec3::new(matrix.x_axis.y, matrix.y_axis.y, matrix.z_axis.y).length();
            let texel_world = 2.0 / (shadow_resolution * row_x.max(row_y)).max(1e-6);
            let depth_range = 1.0 / Vec3::new(
                matrix.x_axis.z,
                matrix.y_axis.z,
                matrix.z_axis.z,
            ).length().max(1e-9);
            (texel_world, texel_world / depth_range)
        };
        let (near_texel_world, near_texel_ndc) = cascade_texel(light_view_proj);
        let (far_texel_world, far_texel_ndc) = cascade_texel(light_view_proj_far);
        let view_proj = self.camera.view_proj(aspect);
        // Sun shafts: where the sun lands on screen and with how much strength (once per frame).
        let rays_base = settings::RAYS_INTENSITIES
            [self.rays_intensity_index.min(settings::RAYS_INTENSITIES.len() - 1)];
        self.rays_sun_screen = [0.5, 0.5];
        self.rays_strength = 0.0;
        let sun_point = eye + sun_dir * 2000.0;
        let sun_clip = view_proj * sun_point.extend(1.0);
        if self.rays_enabled && rays_base > 0.0 && sun_clip.w > 1.0e-4 {
            self.rays_sun_screen = [
                sun_clip.x / sun_clip.w * 0.5 + 0.5,
                0.5 - sun_clip.y / sun_clip.w * 0.5,
            ];
            let dx = (self.rays_sun_screen[0] - 0.5) * aspect;
            let dy = self.rays_sun_screen[1] - 0.5;
            // It turns off when the sun leaves the framing and when it is below the horizon.
            let away = (((dx * dx + dy * dy).sqrt() - 0.55) / 0.80).clamp(0.0, 1.0);
            let down = ((sun_dir.y + 0.10) / 0.14).clamp(0.0, 1.0);
            self.rays_strength = rays_base
                * (1.0 - away * away * (3.0 - 2.0 * away))
                * (down * down * (3.0 - 2.0 * down));
        }
        // SSR needs the current camera matrices; they are updated every frame.
        if self.ssr_enabled { self.write_post_uniform(); }
        let frame = FrameUniform {
            view_proj: view_proj.to_cols_array_2d(),
            camera_pos: eye.extend(1.0).to_array(),
            sun_dir: sun_dir.extend(0.0).to_array(),
            sun_color: [
                SUN_COLOR[0], SUN_COLOR[1], SUN_COLOR[2],
                SUN_INTENSITY * SUN_INTENSITY_SCALES[self.sun_intensity_index],
            ],
            sky_ambient: SKY_AMBIENT,
            ground_ambient: GROUND_AMBIENT,
            inv_view_proj: view_proj.inverse().to_cols_array_2d(),
            light_view_proj: light_view_proj.to_cols_array_2d(),
            light_view_proj_far: light_view_proj_far.to_cols_array_2d(),
            shadow_params: [
                if self.shadows_enabled { 1.0 } else { 0.0 },
                SHADOW_BIASES[self.shadow_bias_index] * near_texel_ndc,
                SHADOW_SLOPE_BIASES[self.shadow_bias_index] * near_texel_ndc,
                SHADOW_STRENGTH,
            ],
            shadow_texel: [
                near_texel_world,
                self.shadow_split,
                near_texel_world * SHADOW_NORMAL_OFFSET_TEXELS,
                far_texel_world * SHADOW_NORMAL_OFFSET_TEXELS,
            ],
            shadow_params_far: [
                SHADOW_BIASES[self.shadow_bias_index] * far_texel_ndc,
                SHADOW_SLOPE_BIASES[self.shadow_bias_index] * far_texel_ndc,
                SHADOW_CASCADE_BLEND,
                0.0,
            ],
            fog_params: [
                FOG_DENSITIES[self.fog_density_index],
                FOG_HEIGHT_FALLOFFS[self.fog_height_index],
                if self.fog_enabled { 1.0 } else { 0.0 },
                0.0,
            ],
        };
        self.queue.write_buffer(&self.frame_buffer, 0, bytemuck::bytes_of(&frame));

        // Data to choose the LOD: size in pixels of the internal render resolution.
        let render_height = self.config.height as f32 * RENDER_SCALES[self.render_scale_index];
        let proj_scale = (view_proj.x_axis.y * view_proj.x_axis.y
            + view_proj.y_axis.y * view_proj.y_axis.y
            + view_proj.z_axis.y * view_proj.z_axis.y)
            .sqrt();
        let focal_px = 0.5 * render_height * proj_scale;
        let lod_enabled = self.lod_enabled;
        let lod_error_px = self.lod_error_px;
        let lod_min_tri_px = if self.lod_density_enabled { LOD_MIN_TRI_PIXELS } else { 0.0 };

        // If neither the camera, nor the scene, nor the LOD settings have changed, the lists and
        // batches of the previous frame are still valid: this avoids sorting, grouping and re-uploading
        // thousands of matrices every frame (static scene = 0 bytes uploaded).
        let signature = self.scene_signature(view_proj, eye);
        if signature != self.batch_signature {
            self.batch_signature = signature;
            self.refresh_visible_lists(view_proj, eye, focal_px, lod_enabled, lod_error_px, lod_min_tri_px);
        }
    }

    /// Frustum culling, per-object LOD, sorted and grouped into instanced batches.
    /// Only runs when the scene/camera signature changes (`scene_signature`).
    fn refresh_visible_lists(
        &mut self,
        view_proj: Mat4,
        eye: Vec3,
        focal_px: f32,
        lod_enabled: bool,
        lod_error_px: f32,
        lod_min_tri_px: f32,
    ) {
        // Frustum culling by AABB: avoids preparing draw calls for meshes
        // completely outside the camera. Separates opaque and transparent.
        let scenes = &self.scenes;
        self.opaque_order.clear();
        self.blend_order.clear();
        for (si, scene) in scenes.iter().enumerate() {
            if !self.effective_visibility.get(si).copied().unwrap_or(false) {
                continue;
            }
            let scene_world = self.world_matrices.get(si).copied().unwrap_or(Mat4::IDENTITY);
            for (di, draw) in scene.draws.iter().enumerate() {
                let world = scene_world * draw.local;
                if !aabb_visible(view_proj, world, draw.local_min, draw.local_max) {
                    continue;
                }
                let lod = if lod_enabled {
                    draw.select_lod(
                        scene_world,
                        view_proj,
                        focal_px,
                        lod_error_px,
                        lod_min_tri_px,
                        LOD_DENSITY_MAX_ERROR_PIXELS,
                        draw.lod.load(AtomicOrdering::Relaxed),
                    )
                } else {
                    0
                };
                draw.lod.store(lod, AtomicOrdering::Relaxed);
                if di < scene.first_blend {
                    self.opaque_order.push((si, di));
                } else {
                    self.blend_order.push((si, di));
                }
            }
        }
        // Opaque from near to far within each pipeline: early-z discards
        // the fragments that end up hidden and saves fragment shader work.
        self.opaque_order.sort_by(|&(sa, da), &(sb, db)| {
            let a = &scenes[sa].draws[da];
            let b = &scenes[sb].draws[db];
            let pipeline_a = scenes[sa].materials[a.material].pipeline_index();
            let pipeline_b = scenes[sb].materials[b.material].pipeline_index();
            pipeline_a.cmp(&pipeline_b).then_with(|| {
                a.center.distance_squared(eye).total_cmp(&b.center.distance_squared(eye))
            })
        });
        // Transparent: from far to near, so the blend composes correctly.
        self.blend_order.sort_by(|&(sa, da), &(sb, db)| {
            let a = scenes[sa].draws[da].center.distance_squared(eye);
            let b = scenes[sb].draws[db].center.distance_squared(eye);
            b.total_cmp(&a)
        });

        // Opaque objects that share mesh, material, pipeline and LOD are grouped into a single draw call.
        self.build_instance_batches();
    }

    /// Signature (hash) of everything that determines the visible lists: camera, world matrices,
    /// visibility and LOD settings. Changing the internal resolution also invalidates it because
    /// the LOD's projection to pixels depends on it.
    fn scene_signature(&self, view_proj: Mat4, eye: Vec3) -> u64 {
        let mut h = SIGNATURE_SEED;
        hash_floats(&mut h, [eye.x, eye.y, eye.z]);
        hash_floats(&mut h, view_proj.to_cols_array());
        hash_floats(
            &mut h,
            [
                self.lod_error_px,
                LOD_MIN_TRI_PIXELS,
                self.config.height as f32,
                RENDER_SCALES[self.render_scale_index],
            ],
        );
        h = hash_u64(h, self.instancing_enabled as u64);
        h = hash_u64(h, self.lod_enabled as u64);
        h = hash_u64(h, self.lod_density_enabled as u64);
        for matrix in &self.world_matrices {
            hash_floats(&mut h, matrix.to_cols_array());
        }
        for visible in &self.effective_visibility {
            h = hash_u64(h, *visible as u64);
        }
        h
    }

    /// Groups `opaque_order` into instanced batches and uploads this frame's matrices.
    /// Batch key: (vertex buffer, index buffer, material, pipeline, LOD level).
    /// Each batch is one `draw_indexed` with N instances instead of N draw calls with their uniform.
    fn build_instance_batches(&mut self) {
        self.instance_batches.clear();
        self.instance_data.clear();
        self.instance_pairs.clear();
        if !self.instancing_enabled || self.opaque_order.is_empty() {
            return;
        }
        let mut lookup: std::collections::HashMap<(usize, usize, usize, usize, u8), usize> =
            std::collections::HashMap::with_capacity(64);
        for &(scene_index, draw_index) in &self.opaque_order {
            let scene = &self.scenes[scene_index];
            let draw = &scene.draws[draw_index];
            let material = &scene.materials[draw.material];
            let lod = draw.lod.load(AtomicOrdering::Relaxed);
            let key = (
                Arc::as_ptr(&draw.vertex_buffer) as usize,
                Arc::as_ptr(&draw.index_buffer) as usize,
                Arc::as_ptr(&material.bind_group) as usize,
                material.pipeline_index(),
                lod,
            );
            let batch = match lookup.get(&key) {
                Some(&batch) => batch,
                None => {
                    let batch = self.instance_batches.len();
                    self.instance_batches.push(InstanceBatch { scene_index, draw_index, lod, first: 0, count: 0 });
                    lookup.insert(key, batch);
                    batch
                }
            };
            self.instance_batches[batch].count += 1;
            // Same matrix that `set_world_matrix` uploads to the object's uniform.
            let scene_world = self.world_matrices.get(scene_index).copied().unwrap_or(Mat4::IDENTITY);
            let world = scene_world * draw.local;
            self.instance_pairs.push((batch as u32, model::InstanceRaw { model: world.to_cols_array_2d() }));
        }

        // Position of each batch in the buffer (contiguous) and distribution of the instances.
        let mut total = 0u32;
        for batch in &mut self.instance_batches {
            batch.first = total;
            total += batch.count;
        }
        self.instance_data.resize(total as usize, model::InstanceRaw::default());
        let mut cursors: Vec<u32> = self.instance_batches.iter().map(|batch| batch.first).collect();
        for &(batch, raw) in &self.instance_pairs {
            let slot = &mut cursors[batch as usize];
            self.instance_data[*slot as usize] = raw;
            *slot += 1;
        }

        if self.instance_data.len() > self.instance_capacity {
            self.instance_capacity = self.instance_data.len().next_power_of_two().max(INSTANCE_BUFFER_MIN);
            self.instance_buffer = create_instance_buffer(&self.device, self.instance_capacity);
        }
        self.queue.write_buffer(&self.instance_buffer, 0, bytemuck::cast_slice(&self.instance_data));
    }

    /// Groups `shadow_order` into instanced batches for the shadow map and uploads their matrices.
    /// Same idea as `build_instance_batches`, but the key uses each caster's SHADOW LOD
    /// (`shadow_lods`) and only distinguishes double-sided (the shadow pass doesn't use the scene's 8 pipelines).
    fn build_shadow_batches(&mut self, cascade: usize) {
        self.shadow_batches[cascade].clear();
        if !self.instancing_enabled || self.shadow_order[cascade].is_empty() {
            return;
        }
        let mut lookup: std::collections::HashMap<(usize, usize, usize, bool, u8), usize> =
            std::collections::HashMap::with_capacity(64);
        let mut batch_of: Vec<u32> = Vec::with_capacity(self.shadow_order[cascade].len());
        for (order_index, &(scene_index, draw_index)) in self.shadow_order[cascade].iter().enumerate() {
            let scene = &self.scenes[scene_index];
            let draw = &scene.draws[draw_index];
            let material = &scene.materials[draw.material];
            let lod = self.shadow_lods[cascade].get(order_index).copied().unwrap_or(0);
            let key = (
                Arc::as_ptr(&draw.vertex_buffer) as usize,
                Arc::as_ptr(&draw.index_buffer) as usize,
                Arc::as_ptr(&material.bind_group) as usize,
                material.double_sided,
                lod,
            );
            let batch = match lookup.get(&key) {
                Some(&batch) => batch,
                None => {
                    let batch = self.shadow_batches[cascade].len();
                    self.shadow_batches[cascade].push(InstanceBatch { scene_index, draw_index, lod, first: 0, count: 0 });
                    lookup.insert(key, batch);
                    batch
                }
            };
            self.shadow_batches[cascade][batch].count += 1;
            batch_of.push(batch as u32);
        }

        // Contiguous instances per batch, in the order of `shadow_order`.
        let mut total = 0u32;
        for batch in &mut self.shadow_batches[cascade] {
            batch.first = total;
            total += batch.count;
        }
        let mut data = vec![model::InstanceRaw::default(); total as usize];
        let mut cursors: Vec<u32> = self.shadow_batches[cascade].iter().map(|batch| batch.first).collect();
        for (order_index, &(scene_index, draw_index)) in self.shadow_order[cascade].iter().enumerate() {
            let batch = batch_of[order_index] as usize;
            // Same matrix that `set_world_matrix` uploads to the object's uniform.
            let scene_world = self.world_matrices.get(scene_index).copied().unwrap_or(Mat4::IDENTITY);
            let world = scene_world * self.scenes[scene_index].draws[draw_index].local;
            data[cursors[batch] as usize] = model::InstanceRaw { model: world.to_cols_array_2d() };
            cursors[batch] += 1;
        }

        if data.len() > self.shadow_instance_capacities[cascade] {
            self.shadow_instance_capacities[cascade] = data.len().next_power_of_two().max(INSTANCE_BUFFER_MIN);
            self.shadow_instance_buffers[cascade] =
                create_instance_buffer(&self.device, self.shadow_instance_capacities[cascade]);
        }
        if !data.is_empty() {
            self.queue
                .write_buffer(&self.shadow_instance_buffers[cascade], 0, bytemuck::cast_slice(&data));
        }
    }

    /// Draws the `(model, draw)` objects, grouping pipeline and material changes.
    /// Sets the frame (group 0) and the IBL (group 3); the material and the object, per draw.
    fn draw_objects(&self, pass: &mut wgpu::RenderPass<'_>, items: impl Iterator<Item = (usize, usize)>) {
        pass.set_bind_group(0, &self.frame_bind_group, &[]);
        pass.set_bind_group(3, &self.ibl.bind_group, &[]);
        let mut current_pipeline = usize::MAX;
        // Copies of a GLB share Arc for their immutable resources. We compare
        // resource identity so as not to re-bind material/mesh between consecutive houses.
        let mut current_material: Option<*const wgpu::BindGroup> = None;
        let mut current_vertex: Option<*const wgpu::Buffer> = None;
        let mut current_index: Option<*const wgpu::Buffer> = None;
        for (scene_index, draw_index) in items {
            let scene = &self.scenes[scene_index];
            let draw = &scene.draws[draw_index];
            let material = &scene.materials[draw.material];

            let pipeline = material.pipeline_index() + if self.ssr_enabled { 0 } else { 8 };
            if pipeline != current_pipeline {
                pass.set_pipeline(&self.pipelines[pipeline]);
                current_pipeline = pipeline;
            }
            let material_ptr = Arc::as_ptr(&material.bind_group);
            if current_material != Some(material_ptr) {
                pass.set_bind_group(1, material.bind_group.as_ref(), &[]);
                current_material = Some(material_ptr);
            }
            pass.set_bind_group(2, &draw.object_bind_group, &[]);
            let vertex_ptr = Arc::as_ptr(&draw.vertex_buffer);
            if current_vertex != Some(vertex_ptr) {
                pass.set_vertex_buffer(0, draw.vertex_buffer.slice(..));
                current_vertex = Some(vertex_ptr);
            }
            let (index_buffer, num_indices) = draw.index_for_lod(draw.lod.load(AtomicOrdering::Relaxed));
            let index_ptr = index_buffer as *const wgpu::Buffer;
            if current_index != Some(index_ptr) {
                pass.set_index_buffer(index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                current_index = Some(index_ptr);
            }
            pass.draw_indexed(0..num_indices, 0, 0..1);
        }
    }

    /// Draws the opaque objects with GPU instancing: one `draw_indexed` per batch (see `build_instance_batches`).
    fn draw_instanced(&self, pass: &mut wgpu::RenderPass<'_>) {
        pass.set_bind_group(0, &self.frame_bind_group, &[]);
        pass.set_bind_group(3, &self.ibl.bind_group, &[]);
        pass.set_vertex_buffer(1, self.instance_buffer.slice(..));
        let mut object_bound = false;
        let mut current_pipeline = usize::MAX;
        let mut current_material: Option<*const wgpu::BindGroup> = None;
        let mut current_vertex: Option<*const wgpu::Buffer> = None;
        let mut current_index: Option<*const wgpu::Buffer> = None;
        for batch in &self.instance_batches {
            let scene = &self.scenes[batch.scene_index];
            let draw = &scene.draws[batch.draw_index];
            let material = &scene.materials[draw.material];

            let pipeline = material.pipeline_index() + if self.ssr_enabled { 0 } else { 8 };
            if pipeline != current_pipeline {
                pass.set_pipeline(&self.instanced_pipelines[pipeline]);
                current_pipeline = pipeline;
            }
            if !object_bound {
                // `vs_instanced` doesn't read the object uniform, but the pipeline layout
                // includes group 2: any one is bound to satisfy validation.
                pass.set_bind_group(2, &draw.object_bind_group, &[]);
                object_bound = true;
            }
            let material_ptr = Arc::as_ptr(&material.bind_group);
            if current_material != Some(material_ptr) {
                pass.set_bind_group(1, material.bind_group.as_ref(), &[]);
                current_material = Some(material_ptr);
            }
            let vertex_ptr = Arc::as_ptr(&draw.vertex_buffer);
            if current_vertex != Some(vertex_ptr) {
                pass.set_vertex_buffer(0, draw.vertex_buffer.slice(..));
                current_vertex = Some(vertex_ptr);
            }
            let (index_buffer, num_indices) = draw.index_for_lod(batch.lod);
            let index_ptr = index_buffer as *const wgpu::Buffer;
            if current_index != Some(index_ptr) {
                pass.set_index_buffer(index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                current_index = Some(index_ptr);
            }
            pass.draw_indexed(0..num_indices, 0, batch.first..batch.first + batch.count);
        }
    }

    /// Writes into the mask the id of each selected object in its visible pixels.
    /// Uses the scene's depth as a test: the parts hidden by other objects
    /// are not marked. The orange outline is composited later in post-processing.
    fn draw_selection_mask(&self, pass: &mut wgpu::RenderPass<'_>) {
        // Depends only on `selection`, not on the primary: this way the outline is kept on
        // all the objects even if `selected` (the one carrying the gizmo) changes or is missing.
        if self.selection.is_empty() { return; }

        // Id per object (1..=255) in index order: post-processing uses it to draw
        // the outline also between two selected objects that touch, not only against the background.
        let mut selected_ids: Vec<usize> = self.selection.iter().copied()
            .filter(|&index| index < self.scenes.len())
            .collect();
        selected_ids.sort_unstable();

        pass.set_bind_group(0, &self.frame_bind_group, &[]);
        let mut current_pipeline = usize::MAX;
        // The bind group is compared by pointer: `draw.material` is a local index
        // to each `Scene` and with several selected models it matched by chance,
        // leaving the previous model's material bound.
        let mut current_material: Option<*const wgpu::BindGroup> = None;
        for &(scene_index, draw_index) in &self.opaque_order {
            let Ok(slot) = selected_ids.binary_search(&scene_index) else {
                continue;
            };
            let scene = &self.scenes[scene_index];
            let draw = &scene.draws[draw_index];
            let material = &scene.materials[draw.material];
            let pipeline_index = if material.double_sided { 1 } else { 0 };
            if pipeline_index != current_pipeline {
                pass.set_pipeline(&self.selection_mask_pipelines[pipeline_index]);
                current_pipeline = pipeline_index;
            }
            let material_ptr = Arc::as_ptr(&material.bind_group);
            if current_material != Some(material_ptr) {
                pass.set_bind_group(1, material.bind_group.as_ref(), &[]);
                current_material = Some(material_ptr);
            }
            pass.set_bind_group(2, &draw.object_bind_group, &[]);
            // With more than 254 selected the ids repeat; it only matters if in addition
            // two of those objects touch on screen.
            pass.set_blend_constant(wgpu::Color {
                r: (slot + 1).min(255) as f64 / 255.0,
                g: 0.0,
                b: 0.0,
                a: 1.0,
            });
            let (index_buffer, num_indices) = draw.index_for_lod(draw.lod.load(AtomicOrdering::Relaxed));
            pass.set_vertex_buffer(0, draw.vertex_buffer.slice(..));
            pass.set_index_buffer(index_buffer.slice(..), wgpu::IndexFormat::Uint32);
            pass.draw_indexed(0..num_indices, 0, 0..1);
        }
    }

    fn recreate_shadow_target(&mut self) {
        self.shadow_target = ShadowTarget::new(
            &self.device,
            SHADOW_RESOLUTIONS[self.shadow_quality_index],
        );
        // The frame bind group also contains the shadow map view;
        // when the resolution changes it must be rebuilt to point to the new texture.
        self.frame_bind_group = create_frame_bind_group(
            &self.device,
            &self.frame_layout,
            &self.frame_buffer,
            &self.shadow_target.view,
            &self.shadow_sampler,
            &self.targets.scene_copy,
            &self.targets.scene_copy_sampler,
        );
        self.shadow_dirty = true;
    }

    fn set_render_scale(&mut self, index: usize) {
        let index = index.min(RENDER_SCALES.len() - 1);
        if self.render_scale_index == index {
            return;
        }
        self.render_scale_index = index;
        self.recreate_targets();
        println!(
            "Render scale: {:.0}% ({}x{} internal; window {}x{})",
            RENDER_SCALES[self.render_scale_index] * 100.0,
            self.targets.width,
            self.targets.height,
            self.config.width,
            self.config.height,
        );
    }

    fn apply_settings_action(&mut self, action: SettingsAction) {
        match action {
            SettingsAction::ToggleShadows => {
                self.shadows_enabled = !self.shadows_enabled;
                if self.shadows_enabled {
                    self.shadow_dirty = true;
                }
                println!("Dynamic shadows: {}", if self.shadows_enabled { "enabled" } else { "disabled" });
            }
            SettingsAction::ShadowQuality(index) => {
                let index = index.min(SHADOW_RESOLUTIONS.len() - 1);
                if self.shadow_quality_index != index {
                    self.shadow_quality_index = index;
                    self.recreate_shadow_target();
                    println!("Shadow resolution: {}x{}", SHADOW_RESOLUTIONS[index], SHADOW_RESOLUTIONS[index]);
                }
            }
            SettingsAction::ShadowBias(index) => {
                self.shadow_bias_index = index.min(SHADOW_BIASES.len() - 1);
                println!("Shadow bias: {}", ["low", "medium", "high"][self.shadow_bias_index]);
            }
            SettingsAction::RenderScale(index) => self.set_render_scale(index),
            SettingsAction::ToneMap(mode) => {
                self.tone_mode = mode.min((TONE_MODES.len() - 1) as u32);
                self.write_post_uniform();
            }
            SettingsAction::ToggleVsync => self.toggle_vsync(),
            SettingsAction::ToggleFxaa => {
                self.fxaa_enabled = !self.fxaa_enabled;
                self.write_post_uniform();
                println!("FXAA: {}", if self.fxaa_enabled { "enabled" } else { "disabled" });
            }
            SettingsAction::ToggleAutoExposure => {
                self.auto_exposure = !self.auto_exposure;
                self.write_post_uniform();
                println!(
                    "Auto exposure: {}",
                    if self.auto_exposure { "on" } else { "manual" }
                );
            }
            SettingsAction::ExposureKey(index) => {
                self.exposure_key_index = index.min(settings::EXPOSURE_KEYS.len() - 1);
                self.write_post_uniform();
                println!(
                    "Exposure key: {:.2}",
                    settings::EXPOSURE_KEYS[self.exposure_key_index]
                );
            }
            SettingsAction::ToggleRays => {
                self.rays_enabled = !self.rays_enabled;
                // If they are turned off, the next frame writes the texture to zero (no stale shafts).
                self.rays_clear_pending = !self.rays_enabled;
                println!(
                    "Sun shafts: {}",
                    if self.rays_enabled { "on" } else { "off" }
                );
            }
            SettingsAction::RaysIntensity(index) => {
                self.rays_intensity_index = index.min(settings::RAYS_INTENSITIES.len() - 1);
                println!(
                    "Sun shafts intensity: {:.2}",
                    settings::RAYS_INTENSITIES[self.rays_intensity_index]
                );
            }
            SettingsAction::ExposureStrength(index) => {
                self.exposure_strength_index = index.min(settings::EXPOSURE_STRENGTHS.len() - 1);
                self.write_post_uniform();
                println!(
                    "Auto exposure strength: {:.2}",
                    settings::EXPOSURE_STRENGTHS[self.exposure_strength_index]
                );
            }
            SettingsAction::ToggleGround => {
                self.push_undo();
                if let Some(ground) = self.scenes.iter_mut().find(|scene| scene.is_ground) {
                    self.ground_enabled = !ground.visible;
                    ground.visible = self.ground_enabled;
                    println!("Ground: {}", if self.ground_enabled { "visible" } else { "hidden" });
                } else {
                    // If the ground was deleted with Del, F1 lets you restore it.
                    let mut ground = Scene::ground(
                        &self.device,
                        &self.queue,
                        &self.material_layout,
                        &self.object_layout,
                        self.ground_y,
                    );
                    ground.visible = true;
                    self.scenes.push(ground);
                    self.ground_enabled = true;
                    self.shadow_dirty = true;
                    println!("Ground restored");
                }
            }
            SettingsAction::SunIntensity(index) => {
                self.sun_intensity_index = index.min(SUN_INTENSITY_SCALES.len() - 1);
            }
            SettingsAction::RotateSun(direction) => {
                self.sun_azimuth = (self.sun_azimuth + (direction as f32 * 15.0_f32.to_radians()))
                    .rem_euclid(std::f32::consts::TAU);
                self.shadow_dirty = true;
            }
            SettingsAction::ImportModel => self.open_model_dialog(),
            SettingsAction::Create(kind) => self.create_primitive(kind),
            SettingsAction::CreateEmptyGroup => self.create_empty_group(),
            SettingsAction::SelectObject(index) => {
                if self.scenes.get(index).is_some() && self.effective_visibility.get(index).copied().unwrap_or(false) {
                    self.set_selection(vec![index], Some(index));
                }
            }
            SettingsAction::SetSelection(items, primary, additive) => {
                self.sync_selection();
                let mut set: HashSet<usize> = if additive { self.selection.clone() } else { HashSet::new() };
                set.extend(items);
                self.set_selection(set.into_iter().collect(), Some(primary));
            }
            SettingsAction::ToggleSelect(index) => self.toggle_select(index),
            SettingsAction::FocusObject(index) => {
                if self.scenes.get(index).is_some() && self.effective_visibility.get(index).copied().unwrap_or(false) {
                    self.set_selection(vec![index], Some(index));
                    self.focus_model(index);
                }
            }
            SettingsAction::SelectAll => self.select_all(),
            SettingsAction::ToggleObjectVisibility(index) => {
                if self.scenes.get(index).is_some() {
                    self.push_undo();
                }
                let changed = self.scenes.get_mut(index).map(|scene| {
                    scene.visible = !scene.visible;
                    (scene.name.clone(), scene.visible, scene.is_ground)
                });
                if let Some((name, visible, is_ground)) = changed {
                    if is_ground {
                        self.ground_enabled = visible;
                    }
                    self.refresh_world_transforms();
                    if self.selected.is_some_and(|selected| !self.effective_visibility.get(selected).copied().unwrap_or(false)) {
                        self.selected = None;
                        self.gizmo.cancel();
                        self.write_post_uniform();
                    }
                    self.shadow_dirty = true;
                    println!("{}: {}", name, if visible { "visible" } else { "hidden" });
                }
            }
            SettingsAction::RenameObject(index, name) => {
                if self.scenes.get(index).is_some_and(|scene| scene.name != name) {
                    self.push_undo();
                }
                if let Some(scene) = self.scenes.get_mut(index) {
                    scene.name = name.clone();
                    println!("Object renamed: {name}");
                }
            }
            SettingsAction::ReparentObject(child, parent) => self.reparent_with_selection(child, parent),
            SettingsAction::NewScene => self.new_scene(),
            SettingsAction::SaveScene => self.save_scene_document(),
            SettingsAction::SaveSceneAs => self.save_scene_as(),
            SettingsAction::LoadScene => self.open_scene_dialog(),
            SettingsAction::Quit => self.quit_requested = true,
            SettingsAction::Undo => self.undo_scene(),
            SettingsAction::Redo => self.redo_scene(),
            SettingsAction::DuplicateSelected => self.duplicate_selected(),
            SettingsAction::RenameSelected => self.begin_rename_selected(),
            SettingsAction::DeleteSelected => self.remove_selected(),
            SettingsAction::ResetSelected => self.reset_selected(),
            SettingsAction::SelectNext => self.select_next(),
            SettingsAction::FocusSelected => {
                if let Some(index) = self.selected {
                    self.focus_model(index);
                }
            }
            SettingsAction::ToggleLod => self.toggle_lod(),
            SettingsAction::ToggleLodDensity => self.toggle_lod_density(),
            SettingsAction::LodDistance(direction) => self.step_lod_distance(if direction == 1 { 1 } else { -1 }),
            SettingsAction::ToggleInstancing => self.toggle_instancing(),
            SettingsAction::ToggleStats => self.toggle_stats(),
            SettingsAction::ToggleBloom => self.toggle_bloom(),
            SettingsAction::ToggleFog => self.toggle_fog(),
            SettingsAction::ToggleVignette => self.toggle_vignette(),
            SettingsAction::ToggleSsao => {
                self.ssao_enabled = !self.ssao_enabled;
                self.write_post_uniform();
                println!("SSAO: {}", if self.ssao_enabled { "enabled" } else { "disabled" });
            }
            SettingsAction::SsaoStrength(direction) => {
                self.ssao_strength_index = if direction == 1 { (self.ssao_strength_index + 1).min(5) } else { self.ssao_strength_index.saturating_sub(1) };
                self.write_post_uniform();
            }
            SettingsAction::SsaoRadius(direction) => {
                self.ssao_radius_index = if direction == 1 { (self.ssao_radius_index + 1).min(5) } else { self.ssao_radius_index.saturating_sub(1) };
                self.write_post_uniform();
            }
            SettingsAction::SsaoQuality(index) => {
                self.ssao_quality_index = index.min(2);
                self.write_post_uniform();
            }
            SettingsAction::ToggleSsr => {
                self.ssr_enabled = !self.ssr_enabled;
                self.write_post_uniform();
                println!("SSR: {}", if self.ssr_enabled { "enabled" } else { "disabled" });
            }
            SettingsAction::SsrQuality(index) => {
                self.ssr_quality_index = index.min(2);
                self.write_post_uniform();
            }
            SettingsAction::FogDensity(direction) => {
                self.fog_density_index = if direction == 1 { (self.fog_density_index + 1).min(FOG_DENSITIES.len() - 1) } else { self.fog_density_index.saturating_sub(1) };
            }
            SettingsAction::FogHeight(direction) => {
                self.fog_height_index = if direction == 1 { (self.fog_height_index + 1).min(FOG_HEIGHT_FALLOFFS.len() - 1) } else { self.fog_height_index.saturating_sub(1) };
            }
            SettingsAction::BloomIntensity(direction) => {
                self.bloom_intensity_index = if direction == 1 { (self.bloom_intensity_index + 1).min(BLOOM_INTENSITIES.len() - 1) } else { self.bloom_intensity_index.saturating_sub(1) };
                self.write_post_uniform();
            }
            SettingsAction::VignetteStrength(direction) => {
                self.vignette_strength_index = if direction == 1 { (self.vignette_strength_index + 1).min(VIGNETTE_STRENGTHS.len() - 1) } else { self.vignette_strength_index.saturating_sub(1) };
                self.write_post_uniform();
            }
            SettingsAction::SetEditMode(mode) => {
                self.edit_mode = match mode {
                    1 => EditMode::Rotate,
                    2 => EditMode::Scale,
                    _ => EditMode::Move,
                };
            }
        }
    }

    fn settings_values(&self) -> SettingsValues {
        SettingsValues {
            shadows_enabled: self.shadows_enabled,
            shadow_quality: self.shadow_quality_index,
            render_scale: self.render_scale_index,
            tone_mode: self.tone_mode,
            vsync: self.config.present_mode == wgpu::PresentMode::AutoVsync,
            fxaa_enabled: self.fxaa_enabled,
            auto_exposure: self.auto_exposure,
            exposure_key: self.exposure_key_index,
            exposure_strength: self.exposure_strength_index,
            rays_enabled: self.rays_enabled,
            rays_intensity: self.rays_intensity_index,
            ground_enabled: self.ground_enabled,
            shadow_bias: self.shadow_bias_index,
            sun_intensity: self.sun_intensity_index,
            lod_enabled: self.lod_enabled,
            lod_density_enabled: self.lod_density_enabled,
            lod_distance: self.lod_distance_index,
            instancing_enabled: self.instancing_enabled,
            stats_enabled: self.stats_visible,
            bloom_enabled: self.bloom_enabled,
            fog_enabled: self.fog_enabled,
            vignette_enabled: self.vignette_enabled,
            fog_density: self.fog_density_index,
            fog_height: self.fog_height_index,
            bloom_intensity: self.bloom_intensity_index,
            vignette_strength: self.vignette_strength_index,
            ssao_enabled: self.ssao_enabled,
            ssao_strength: self.ssao_strength_index,
            ssao_radius: self.ssao_radius_index,
            ssao_quality: self.ssao_quality_index,
            ssr_enabled: self.ssr_enabled,
            ssr_quality: self.ssr_quality_index,
            edit_mode: match self.edit_mode {
                EditMode::Move => 0,
                EditMode::Rotate => 1,
                EditMode::Scale => 2,
            },
        }
    }

    fn handle_settings_event(&mut self, event: &WindowEvent) -> bool {
        self.settings_ui.ctrl_down = self.keys_down.contains(&KeyCode::ControlLeft)
            || self.keys_down.contains(&KeyCode::ControlRight);
        self.settings_ui.shift_down = self.keys_down.contains(&KeyCode::ShiftLeft)
            || self.keys_down.contains(&KeyCode::ShiftRight);
        let (consumed, action) = self.settings_ui.handle_event(event);
        if let Some(action) = action {
            self.apply_settings_action(action);
        }
        consumed
    }

    /// Shadow pass with GPU instancing: one `draw_indexed` per batch (see `build_shadow_batches`).
    fn draw_shadow_instanced(&self, pass: &mut wgpu::RenderPass<'_>, cascade: usize) {
        pass.set_vertex_buffer(1, self.shadow_instance_buffers[cascade].slice(..));
        let mut object_bound = false;
        let mut current_pipeline = usize::MAX;
        let mut current_material: Option<*const wgpu::BindGroup> = None;
        let mut current_vertex: Option<*const wgpu::Buffer> = None;
        let mut current_index: Option<*const wgpu::Buffer> = None;
        for batch in &self.shadow_batches[cascade] {
            let scene = &self.scenes[batch.scene_index];
            let draw = &scene.draws[batch.draw_index];
            let material = &scene.materials[draw.material];
            let pipeline_index = material.shadow_pipeline_index();
            if pipeline_index != current_pipeline {
                pass.set_pipeline(&self.shadow_instanced_pipelines[pipeline_index]);
                current_pipeline = pipeline_index;
            }
            if !object_bound {
                // `vs_shadow_instanced` doesn't read the object uniform, but the pipeline layout
                // includes group 2: any one is bound to satisfy validation.
                pass.set_bind_group(2, &draw.object_bind_group, &[]);
                object_bound = true;
            }
            let material_ptr = Arc::as_ptr(&material.bind_group);
            if current_material != Some(material_ptr) {
                pass.set_bind_group(1, material.bind_group.as_ref(), &[]);
                current_material = Some(material_ptr);
            }
            let vertex_ptr = Arc::as_ptr(&draw.vertex_buffer);
            if current_vertex != Some(vertex_ptr) {
                pass.set_vertex_buffer(0, draw.vertex_buffer.slice(..));
                current_vertex = Some(vertex_ptr);
            }
            let (index_buffer, num_indices) = draw.index_for_lod(batch.lod);
            let index_ptr = index_buffer as *const wgpu::Buffer;
            if current_index != Some(index_ptr) {
                pass.set_index_buffer(index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                current_index = Some(index_ptr);
            }
            pass.draw_indexed(0..num_indices, 0, batch.first..batch.first + batch.count);
        }
    }

    fn draw_shadow_objects(&self, pass: &mut wgpu::RenderPass<'_>, cascade: usize) {
        pass.set_bind_group(0, &self.shadow_frame_bind_groups[cascade], &[]);
        // With instancing on, `build_shadow_batches` has already grouped the casters.
        if self.instancing_enabled && !self.shadow_batches[cascade].is_empty() {
            self.draw_shadow_instanced(pass, cascade);
            return;
        }
        let mut current_pipeline = usize::MAX;
        let mut current_material: Option<*const wgpu::BindGroup> = None;
        let mut current_vertex: Option<*const wgpu::Buffer> = None;
        let mut current_index: Option<*const wgpu::Buffer> = None;
        for (order_index, &(scene_index, draw_index)) in self.shadow_order[cascade].iter().enumerate() {
            let scene = &self.scenes[scene_index];
            let draw = &scene.draws[draw_index];
            let material = &scene.materials[draw.material];
            let pipeline_index = material.shadow_pipeline_index();
            if pipeline_index != current_pipeline {
                pass.set_pipeline(&self.shadow_pipelines[pipeline_index]);
                current_pipeline = pipeline_index;
            }
            let material_ptr = Arc::as_ptr(&material.bind_group);
            if current_material != Some(material_ptr) {
                pass.set_bind_group(1, material.bind_group.as_ref(), &[]);
                current_material = Some(material_ptr);
            }
            pass.set_bind_group(2, &draw.object_bind_group, &[]);
            let vertex_ptr = Arc::as_ptr(&draw.vertex_buffer);
            if current_vertex != Some(vertex_ptr) {
                pass.set_vertex_buffer(0, draw.vertex_buffer.slice(..));
                current_vertex = Some(vertex_ptr);
            }
            let shadow_lod = self.shadow_lods[cascade].get(order_index).copied().unwrap_or(0);
            let (index_buffer, num_indices) = draw.index_for_lod(shadow_lod);
            let index_ptr = index_buffer as *const wgpu::Buffer;
            if current_index != Some(index_ptr) {
                pass.set_index_buffer(index_buffer.slice(..), wgpu::IndexFormat::Uint32);
                current_index = Some(index_ptr);
            }
            pass.draw_indexed(0..num_indices, 0, 0..1);
        }
    }

    fn render(&mut self) {
        if self.minimized {
            return;
        }

        for (name, source) in self.shader_watcher.poll(Instant::now()) {
            self.reload_shader(name, source);
        }

        let frame = match self.surface.get_current_texture() {
            Ok(frame) => frame,
            Err(wgpu::SurfaceError::Lost | wgpu::SurfaceError::Outdated) => {
                self.surface.configure(&self.device, &self.config);
                return;
            }
            Err(e) => {
                eprintln!("surface error: {e:?}");
                return;
            }
        };

        let (dt, stats) = self.timer.tick(Instant::now());
        self.update(dt);
        if let Some(stats) = stats {
            self.show_stats(stats);
            self.last_frame_stats = Some(stats);
            self.stats_dirty = true;
        }
        if self.stats_visible && self.stats_dirty {
            let rows = self.collect_stats_rows();
            self.stats_ui.set_rows(&self.device, &self.queue, self.config.width, self.config.height, &rows);
            self.stats_dirty = false;
        }

        self.prepare_gizmo();
        let settings_values = self.settings_values();
        self.settings_ui.prepare(
            &self.device,
            &self.queue,
            self.config.width,
            self.config.height,
            settings_values,
            &self.scenes,
            self.selected,
            &self.selection,
        );

        let view = frame.texture.create_view(&wgpu::TextureViewDescriptor::default());
        let mut encoder = self
            .device
            .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("encoder") });

        // ---- Pass 0: shadow map (only updated when the scene changes) ----
        if self.shadows_enabled && self.shadow_pass_due {
            // Two depth-only passes (same culled caster list per cascade), one per layer.
            for cascade in 0..2 {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("directional shadow pass"),
                    color_attachments: &[],
                    depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                        view: &self.shadow_target.layer_views[cascade],
                        depth_ops: Some(wgpu::Operations {
                            load: wgpu::LoadOp::Clear(1.0),
                            store: wgpu::StoreOp::Store,
                        }),
                        stencil_ops: None,
                    }),
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                self.draw_shadow_objects(&mut pass, cascade);
            }
            self.shadow_dirty = false;
            self.shadow_pass_due = false;
        }

        // ---- Pass 1: scene directly in HDR (1x to prioritize performance) ----
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("scene pass"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &self.targets.hdr,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                r: 0.01,
                                g: 0.02,
                                b: 0.05,
                                a: 1.0,
                            }),
                            store: wgpu::StoreOp::Store,
                        },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &self.targets.ssr_material,
                        depth_slice: None,
                        resolve_target: None,
                        // The sky has no geometry; the reverse-Z depth discards it in SSR.
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color {
                                r: 0.04, g: 0.04, b: 0.04, a: 1.0,
                            }),
                            store: if self.ssr_enabled {
                                wgpu::StoreOp::Store
                            } else {
                                wgpu::StoreOp::Discard
                            },
                        },
                    }),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.targets.depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Clear(0.0), // Reverse-Z
                        // It is kept so that the mask pass can test visibility.
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });

            // 1) Opaque: they write depth.
            // With instancing, `update` has already grouped the opaque objects into batches; if for some reason there are no
            // batches (e.g. it was enabled between `update` and `render`), the normal path is used.
            if self.instancing_enabled && !self.instance_batches.is_empty() {
                self.draw_instanced(&mut pass);
            } else {
                self.draw_objects(&mut pass, self.opaque_order.iter().copied());
            }
            // 2) Skybox: only where there is no geometry (depth == 0.0 in reverse-Z).
            self.sky.draw(&mut pass, &self.frame_bind_group);
        }

        // The copy avoids reading and writing the same HDR during the transparent pass.
        // It contains opaque + sky, and serves as the background for transmission/refraction.
        // Only transparent/transmissive materials read it (they always go in `blend_order`),
        // so without them we save copying the whole HDR image at full resolution every frame.
        if !self.blend_order.is_empty() {
            encoder.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.targets._hdr_texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyTextureInfo {
                    texture: &self.targets._scene_copy_texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d {
                    width: self.targets.width,
                    height: self.targets.height,
                    depth_or_array_layers: 1,
                },
            );
        }

        // Separate pass: the transparent ones read the opaque copy and write to HDR.
        // They keep the depth test, but the blend pipeline doesn't write depth.
        if !self.blend_order.is_empty() {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("transparency and screen-space transmission pass"),
                color_attachments: &[
                    Some(wgpu::RenderPassColorAttachment {
                        view: &self.targets.hdr,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store },
                    }),
                    Some(wgpu::RenderPassColorAttachment {
                        view: &self.targets.ssr_material,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Load,
                            store: if self.ssr_enabled { wgpu::StoreOp::Store } else { wgpu::StoreOp::Discard },
                        },
                    }),
                ],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.targets.depth,
                    depth_ops: Some(wgpu::Operations { load: wgpu::LoadOp::Load, store: wgpu::StoreOp::Store }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            self.draw_objects(&mut pass, self.blend_order.iter().copied());
        }

        // ---- Bloom: downsample/upsample chain over the HDR (only if enabled) ----
        if self.bloom_enabled {
            self.targets.bloom.encode(&mut encoder, &self.bloom_pipelines);
        }

        // ---- Pass 2: mask of the visible pixels of the selected objects ----
        if !self.selection.is_empty() {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("visible selection mask pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.selection_mask,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: Some(wgpu::RenderPassDepthStencilAttachment {
                    view: &self.targets.depth,
                    depth_ops: Some(wgpu::Operations {
                        load: wgpu::LoadOp::Load,
                        store: wgpu::StoreOp::Store,
                    }),
                    stencil_ops: None,
                }),
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            self.draw_selection_mask(&mut pass);
        }

        // ---- Pass 3: AO at half resolution (only if enabled) ----
        if self.ssao_enabled {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("screen-space AO pass (half res)"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.ao,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&self.ao_pipeline);
            pass.set_bind_group(0, &self.targets.trace_bind_group, &[]);
            pass.draw(0..3, 0..1);
        }

        // ---- Pass 4: SSR reflections at half resolution (only if enabled) ----
        if self.ssr_enabled {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("screen-space reflections pass (half res)"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.ssr,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&self.ssr_pipeline);
            pass.set_bind_group(0, &self.targets.trace_bind_group, &[]);
            pass.draw(0..3, 0..1);
        }

        // ---- Sun shafts: sky mask + radial blur toward the sun (half res) ----
        // When turned off, a zeroed frame is run so as not to leave the last ones frozen.
        if self.rays_enabled || self.rays_clear_pending {
            self.rays_clear_pending = false;
            self.queue.write_buffer(
                &self.rays_uniform,
                0,
                bytemuck::bytes_of(&RaysUniform {
                    sun_screen: self.rays_sun_screen,
                    strength: self.rays_strength,
                    lobe: RAYS_LOBE,
                }),
            );
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("sun rays mask pass (half res)"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.targets.rays_mask,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                pass.set_pipeline(&self.rays_mask_pipeline);
                pass.set_bind_group(0, &self.targets.rays_mask_bind_group, &[]);
                pass.draw(0..3, 0..1);
            }
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("sun rays blur pass (half res)"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.targets.rays,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::TRANSPARENT),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                pass.set_pipeline(&self.rays_blur_pipeline);
                pass.set_bind_group(0, &self.targets.rays_blur_bind_group, &[]);
                pass.draw(0..3, 0..1);
            }
        }

        // ---- Auto exposure: logarithmic mean of the scene (1x1) ----
        // It goes after AO/SSR because it reads the HDR as is: the exposure is measured on the scene's
        // light, not on the post approximations. In manual mode it doesn't run.
        if self.auto_exposure {
            self.exposure_accum_dt += self.last_dt;
        }
        if self.auto_exposure && self.exposure_accum_dt >= EXPOSURE_MEASURE_INTERVAL {
            let measure_dt = std::mem::take(&mut self.exposure_accum_dt);
            self.queue.write_buffer(
                &self.exposure_uniform,
                0,
                bytemuck::bytes_of(&ExposureUniform {
                    dt: measure_dt,
                    tau: AUTO_EXPOSURE_TAU,
                    _padding: [0.0; 2],
                }),
            );
            {
                let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                    label: Some("auto exposure pass (1x1)"),
                    color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                        view: &self.targets.exposure,
                        depth_slice: None,
                        resolve_target: None,
                        ops: wgpu::Operations {
                            load: wgpu::LoadOp::Clear(wgpu::Color::WHITE),
                            store: wgpu::StoreOp::Store,
                        },
                    })],
                    depth_stencil_attachment: None,
                    timestamp_writes: None,
                    occlusion_query_set: None,
                });
                pass.set_pipeline(&self.exposure_pipeline);
                pass.set_bind_group(0, &self.targets.exposure_bind_group, &[]);
                pass.draw(0..3, 0..1);
            }
            // This frame's measurement becomes the next one's reference (1x1: null cost).
            encoder.copy_texture_to_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.targets.exposure_texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::TexelCopyTextureInfo {
                    texture: &self.targets.exposure_prev_texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                wgpu::Extent3d { width: 1, height: 1, depth_or_array_layers: 1 },
            );
        }

        // ---- Pass 5: tone mapping + AO + SSR + outline HDR -> LDR ----
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("composite pass (hdr -> ldr)"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.targets.ldr,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&self.composite_pipeline);
            pass.set_bind_group(0, &self.targets.post_bind_group, &[]);
            pass.draw(0..3, 0..1);
        }

        // ---- Pass 6: FXAA + dithering LDR -> swapchain ----
        {
            let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("final pass (fxaa)"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations {
                        load: wgpu::LoadOp::Clear(wgpu::Color::BLACK),
                        store: wgpu::StoreOp::Store,
                    },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            pass.set_pipeline(&self.post_pipeline);
            pass.set_bind_group(0, &self.targets.final_bind_group, &[]);
            pass.draw(0..3, 0..1);
            // Gizmo and settings panel: 2D overlays on the image already tone-mapped.
            self.gizmo.draw(&mut pass);
            if self.stats_visible {
                self.stats_ui.draw(&mut pass);
            }
            self.settings_ui.draw(&mut pass);
        }

        self.queue.submit(Some(encoder.finish()));
        self.window.pre_present_notify();
        frame.present();
    }
}

#[derive(Default)]
struct App {
    gfx: Option<Gfx>,
}

impl ApplicationHandler for App {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) {
        if self.gfx.is_some() {
            return;
        }
        let window = Arc::new(
            event_loop
                .create_window(Window::default_attributes().with_title(TITLE))
                .expect("could not create the window"),
        );
        self.gfx = Some(pollster::block_on(Gfx::new(window)));
    }

    fn window_event(&mut self, event_loop: &ActiveEventLoop, _id: WindowId, event: WindowEvent) {
        let Some(gfx) = self.gfx.as_mut() else {
            return;
        };

        // The settings panel captures clicks/wheel inside its rectangle.
        // Outside the panel the normal gizmo and camera interaction is kept.
        let settings_consumed = gfx.handle_settings_event(&event);
        if !settings_consumed {
            // The gizmo has priority over the camera: if it grabs the click, the camera doesn't rotate.
            let grabbed = gfx.handle_gizmo_event(&event);
            if !grabbed {
                gfx.camera.process_event(&event, gfx.config.height as f32);
            }
        }

        // Held keys (includes repeats): used by the continuous model editing.
        match &event {
            WindowEvent::KeyboardInput { event: key, .. } => {
                if let PhysicalKey::Code(code) = key.physical_key {
                    if key.state == ElementState::Pressed {
                        gfx.keys_down.insert(code);
                    } else {
                        gfx.keys_down.remove(&code);
                    }
                }
            }
            // On losing focus the "key release" may never arrive.
            WindowEvent::Focused(false) => {
                gfx.keys_down.clear();
                gfx.settings_ui.close_context_menu();
            }
            _ => {}
        }

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::Resized(size) => gfx.resize(size.width, size.height),
            WindowEvent::RedrawRequested => gfx.render(),
            // Dragging a .glb / .gltf onto the window adds it to the scene.
            WindowEvent::DroppedFile(path) => gfx.add_model(&path),
            WindowEvent::KeyboardInput { event, .. }
                if event.state == ElementState::Pressed && !event.repeat =>
            {
                if settings_consumed {
                    return;
                }
                let control = gfx.keys_down.contains(&KeyCode::ControlLeft)
                    || gfx.keys_down.contains(&KeyCode::ControlRight);
                let shift = gfx.keys_down.contains(&KeyCode::ShiftLeft)
                    || gfx.keys_down.contains(&KeyCode::ShiftRight);
                if control {
                    match event.physical_key {
                        PhysicalKey::Code(KeyCode::KeyI) => gfx.open_model_dialog(),
                        PhysicalKey::Code(KeyCode::KeyS) if shift => gfx.save_scene_as(),
                        PhysicalKey::Code(KeyCode::KeyS) => gfx.save_scene_document(),
                        PhysicalKey::Code(KeyCode::KeyO) => gfx.open_scene_dialog(),
                        PhysicalKey::Code(KeyCode::KeyN) => gfx.new_scene(),
                        PhysicalKey::Code(KeyCode::KeyZ) => gfx.undo_scene(),
                        PhysicalKey::Code(KeyCode::KeyA) => gfx.select_all(),
                        PhysicalKey::Code(KeyCode::KeyY) => gfx.redo_scene(),
                        _ => {}
                    }
                } else if shift && event.physical_key == PhysicalKey::Code(KeyCode::KeyD) {
                    gfx.duplicate_selected();
                } else {
                match event.physical_key {
                    PhysicalKey::Code(KeyCode::KeyV) => gfx.toggle_vsync(),
                    PhysicalKey::Code(KeyCode::KeyF) => gfx.limiter.cycle(Instant::now()),
                    PhysicalKey::Code(KeyCode::KeyT) => gfx.cycle_tone_mapping(),
                    PhysicalKey::Code(KeyCode::KeyB) => gfx.toggle_bloom(),
                    PhysicalKey::Code(KeyCode::KeyN) => gfx.toggle_fog(),
                    PhysicalKey::Code(KeyCode::KeyK) => gfx.toggle_vignette(),
                    PhysicalKey::Code(KeyCode::KeyL) => gfx.toggle_lod(),
                    PhysicalKey::Code(KeyCode::BracketLeft) => gfx.step_lod_distance(-1),
                    PhysicalKey::Code(KeyCode::BracketRight) => gfx.step_lod_distance(1),
                    PhysicalKey::Code(KeyCode::F2) => gfx.begin_rename_selected(),
                    PhysicalKey::Code(KeyCode::F3) => gfx.toggle_stats(),
                    PhysicalKey::Code(KeyCode::F1) => {
                        gfx.settings_ui.close_context_menu();
                        gfx.settings_ui.open = !gfx.settings_ui.open;
                    }
                    PhysicalKey::Code(KeyCode::Escape) if gfx.settings_ui.create_menu_open => gfx.settings_ui.close_context_menu(),
                    PhysicalKey::Code(KeyCode::Escape) if gfx.settings_ui.open => gfx.settings_ui.open = false,
                    PhysicalKey::Code(KeyCode::F6) => gfx.cycle_render_scale(),
                    PhysicalKey::Code(KeyCode::Digit1) => gfx.edit_mode = EditMode::Move,
                    PhysicalKey::Code(KeyCode::Digit2) => gfx.edit_mode = EditMode::Rotate,
                    PhysicalKey::Code(KeyCode::Digit3) => gfx.edit_mode = EditMode::Scale,
                    PhysicalKey::Code(KeyCode::Digit0) => gfx.reset_selected(),
                    PhysicalKey::Code(KeyCode::Tab) => gfx.select_next(),
                    PhysicalKey::Code(KeyCode::Delete) => gfx.remove_selected(),
                    _ => {}
                }
                }
            }
            _ => {}
        }
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) {
        let Some(gfx) = self.gfx.as_mut() else {
            return;
        };

        if gfx.quit_requested {
            event_loop.exit();
            return;
        }

        let control_flow = if gfx.minimized {
            ControlFlow::Wait
        } else if let Some(deadline) = gfx.limiter.wait_until(Instant::now()) {
            ControlFlow::WaitUntil(deadline)
        } else {
            gfx.window.request_redraw();
            ControlFlow::Poll
        };
        event_loop.set_control_flow(control_flow);
    }
}

fn main() {
    env_logger::init();
    let event_loop = EventLoop::new().unwrap();
    event_loop.run_app(&mut App::default()).unwrap();
}