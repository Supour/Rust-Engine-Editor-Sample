//! Visual gizmo to move / rotate / scale the selected model with the mouse.
//!
//!   - Move:   arrows per axis (drag = move along that axis) and a central square
//!              (drag = move in the screen plane).
//!   - Rotate: one ring per axis (drag = rotate around that axis).
//!   - Scale:  cubes on the model's LOCAL axes (per-axis scale) and a central
//!              cube (uniform scale: drag up / down).
//!
//! Drawn as a 2D overlay (vertices already in NDC, computed on the CPU) over the image
//! with tone mapping, in the same post-process pass: the colors come out exact and the
//! gizmo always measures the same in pixels, whether the model is near or far.
//! Interaction uses rays from the cursor: it is accurate with any camera.

use std::f32::consts::{PI, TAU};

use glam::{Quat, Vec2, Vec3, Vec4};

use crate::{
    camera::FOV_Y_DEGREES,
    model::Transform,
};

const MAX_VERTICES: usize = 16_384;
/// Length of the arrows / axes, in pixels.
const AXIS_PIXELS: f32 = 110.0;
/// Radius of the rotation rings, in pixels.
const RING_PIXELS: f32 = 85.0;
/// Maximum distance from the cursor to a line to "grab" it.
const HIT_PIXELS: f32 = 9.0;
const CENTER_HIT_PIXELS: f32 = 11.0;
const RING_SEGMENTS: usize = 72;
const MIN_SCALE: f32 = 0.01;
const MAX_SCALE: f32 = 100.0;

// Linear colors (the surface is sRGB, so they are converted when displayed).
const AXIS_COLORS: [[f32; 4]; 3] = [
    [0.85, 0.03, 0.03, 1.0], // X
    [0.10, 0.70, 0.05, 1.0], // Y
    [0.10, 0.25, 0.95, 1.0], // Z
];
const HOVER_COLOR: [f32; 4] = [1.0, 0.80, 0.05, 1.0];
const CENTER_COLOR: [f32; 4] = [0.85, 0.85, 0.85, 1.0];

#[derive(Clone, Copy, PartialEq, Eq)]
pub enum GizmoMode {
    Move,
    Rotate,
    Scale,
}

impl GizmoMode {
    pub fn label(self) -> &'static str {
        match self {
            GizmoMode::Move => "Mover",
            GizmoMode::Rotate => "Rotate",
            GizmoMode::Scale => "Scale",
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Handle {
    /// An axis (0 = X, 1 = Y, 2 = Z). In Rotate mode it is that axis's ring.
    Axis(usize),
    Center,
}

// ------------------------------------------------------------------ camera in pixels

/// What the gizmo needs to know about the camera and the window.
pub struct GizmoView {
    pub view_proj: glam::Mat4,
    pub eye: Vec3,
    /// Window size in physical pixels.
    pub size: Vec2,
}

impl GizmoView {
    /// World -> pixels. `None` if the point is behind the camera.
    fn project(&self, p: Vec3) -> Option<Vec2> {
        let c = self.view_proj * p.extend(1.0);
        if c.w <= 1e-4 {
            return None;
        }
        let ndc = Vec2::new(c.x, c.y) / c.w;
        Some(Vec2::new(
            (ndc.x * 0.5 + 0.5) * self.size.x,
            (0.5 - ndc.y * 0.5) * self.size.y,
        ))
    }

    /// Ray (origin, normalized direction) leaving the camera through pixel `px`.
    pub fn ray(&self, px: Vec2) -> (Vec3, Vec3) {
        let ndc = Vec2::new(px.x / self.size.x * 2.0 - 1.0, 1.0 - px.y / self.size.y * 2.0);
        // Reverse-Z: the near plane is z = 1 (the far one is at infinity).
        let near = self.view_proj.inverse() * Vec4::new(ndc.x, ndc.y, 1.0, 1.0);
        let near = near.truncate() / near.w;
        (self.eye, (near - self.eye).normalize())
    }

    /// World units that one pixel measures at the distance of `p`.
    fn world_per_pixel(&self, p: Vec3) -> f32 {
        let half_fov = FOV_Y_DEGREES.to_radians() * 0.5;
        2.0 * (p - self.eye).length() * half_fov.tan() / self.size.y.max(1.0)
    }
}

// ------------------------------------------------------------------ auxiliary geometry

/// Axes the gizmo acts on: the world's, except when scaling (local axes).
fn axes_for(mode: GizmoMode, t: &Transform) -> [Vec3; 3] {
    if mode == GizmoMode::Scale {
        [t.rotation * Vec3::X, t.rotation * Vec3::Y, t.rotation * Vec3::Z]
    } else {
        [Vec3::X, Vec3::Y, Vec3::Z]
    }
}

struct Frame {
    center: Vec3,
    axes: [Vec3; 3],
    axis_len: f32,
    ring_radius: f32,
}

impl Frame {
    fn new(view: &GizmoView, mode: GizmoMode, t: &Transform) -> Self {
        let wpp = view.world_per_pixel(t.position);
        Self {
            center: t.position,
            axes: axes_for(mode, t),
            axis_len: AXIS_PIXELS * wpp,
            ring_radius: RING_PIXELS * wpp,
        }
    }

    /// Angle of `hit` within the plane of ring `i` (u × v = axis, so it grows
    /// counterclockwise seen from the positive side of the axis).
    fn ring_angle(&self, i: usize, hit: Vec3) -> f32 {
        let rel = hit - self.center;
        let u = self.axes[(i + 1) % 3];
        let v = self.axes[(i + 2) % 3];
        rel.dot(v).atan2(rel.dot(u))
    }

    /// Segments (in pixels) of the half of ring `i` that faces the camera.
    fn ring_segments(&self, view: &GizmoView, i: usize) -> Vec<(Vec2, Vec2)> {
        let u = self.axes[(i + 1) % 3];
        let v = self.axes[(i + 2) % 3];
        let to_eye = view.eye - self.center;
        let point = |k: usize| {
            let a = k as f32 / RING_SEGMENTS as f32 * TAU;
            self.center + (u * a.cos() + v * a.sin()) * self.ring_radius
        };
        let mut out = Vec::with_capacity(RING_SEGMENTS);
        for k in 0..RING_SEGMENTS {
            let (p0, p1) = (point(k), point(k + 1));
            // Only the visible hemisphere: the back half would confuse and get in the way when grabbing.
            if ((p0 + p1) * 0.5 - self.center).dot(to_eye) < 0.0 {
                continue;
            }
            if let (Some(a), Some(b)) = (view.project(p0), view.project(p1)) {
                out.push((a, b));
            }
        }
        out
    }
}

fn distance_to_segment(p: Vec2, a: Vec2, b: Vec2) -> f32 {
    let ab = b - a;
    let len_sq = ab.length_squared();
    let t = if len_sq < 1e-6 {
        0.0
    } else {
        ((p - a).dot(ab) / len_sq).clamp(0.0, 1.0)
    };
    p.distance(a + ab * t)
}

/// Parameter `s` of the point on the line `p0 + s * axis` closest to the ray (`None` if parallel).
fn closest_on_axis(origin: Vec3, dir: Vec3, p0: Vec3, axis: Vec3) -> Option<f32> {
    let w0 = p0 - origin;
    let b = axis.dot(dir);
    let d = axis.dot(w0);
    let e = dir.dot(w0);
    let denom = 1.0 - b * b;
    if denom < 1e-4 {
        return None;
    }
    Some((b * e - d) / denom)
}

/// Point where the ray hits the plane through `point` with normal `normal`.
fn ray_plane(origin: Vec3, dir: Vec3, point: Vec3, normal: Vec3) -> Option<Vec3> {
    let denom = normal.dot(dir);
    if denom.abs() < 1e-5 {
        return None;
    }
    let t = (point - origin).dot(normal) / denom;
    (t > 0.0).then(|| origin + dir * t)
}

// ------------------------------------------------------------------ drawing

#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GizmoVertex {
    /// NDC.
    position: [f32; 2],
    color: [f32; 4],
}

impl GizmoVertex {
    const ATTRIBS: [wgpu::VertexAttribute; 2] = wgpu::vertex_attr_array![0 => Float32x2, 1 => Float32x4];

    fn layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<GizmoVertex>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &Self::ATTRIBS,
        }
    }
}

/// Accumulates 2D triangles in pixels.
struct Painter {
    vertices: Vec<GizmoVertex>,
    size: Vec2,
}

impl Painter {
    fn new(size: Vec2) -> Self {
        Self {
            vertices: Vec::new(),
            size,
        }
    }

    fn vertex(&self, p: Vec2, color: [f32; 4]) -> GizmoVertex {
        GizmoVertex {
            position: [p.x / self.size.x * 2.0 - 1.0, 1.0 - p.y / self.size.y * 2.0],
            color,
        }
    }

    fn tri(&mut self, a: Vec2, b: Vec2, c: Vec2, color: [f32; 4]) {
        if self.vertices.len() + 3 > MAX_VERTICES {
            return;
        }
        let verts = [self.vertex(a, color), self.vertex(b, color), self.vertex(c, color)];
        self.vertices.extend_from_slice(&verts);
    }

    fn line(&mut self, a: Vec2, b: Vec2, width: f32, color: [f32; 4]) {
        let d = b - a;
        let len = d.length();
        if len < 1e-3 {
            return;
        }
        let n = Vec2::new(-d.y, d.x) / len * (width * 0.5);
        self.tri(a + n, a - n, b + n, color);
        self.tri(a - n, b - n, b + n, color);
    }

    fn square(&mut self, center: Vec2, half: f32, color: [f32; 4]) {
        let h = Vec2::splat(half);
        let (a, b) = (center - h, center + h);
        self.tri(a, Vec2::new(b.x, a.y), b, color);
        self.tri(a, b, Vec2::new(a.x, b.y), color);
    }
}

// ------------------------------------------------------------------ gizmo

/// Drag in progress. Stores the state at the start: each mouse movement is computed
/// against that initial state (nothing accumulates, so there is no drift).
#[derive(Clone, Copy)]
struct Drag {
    handle: Handle,
    mode: GizmoMode,
    start: Transform,
    /// Move/Scale per axis: initial parameter along the axis. Rotate: initial angle.
    anchor: f32,
    /// Move with the center: initial point on the screen plane, and its normal.
    point: Vec3,
    normal: Vec3,
    cursor0: Vec2,
}

pub struct Gizmo {
    pipeline: wgpu::RenderPipeline,
    buffer: wgpu::Buffer,
    vertex_count: u32,
    /// Last cursor position, in pixels.
    pub cursor: Vec2,
    hover: Option<Handle>,
    drag: Option<Drag>,
}

impl Gizmo {
    pub fn new(device: &wgpu::Device, target_format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::include_wgsl!("gizmo.wgsl"));
        let layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("gizmo pipeline layout"),
            bind_group_layouts: &[],
            push_constant_ranges: &[],
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("gizmo pipeline"),
            layout: Some(&layout),
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[GizmoVertex::layout()],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format: target_format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState {
                topology: wgpu::PrimitiveTopology::TriangleList,
                ..Default::default()
            },
            depth_stencil: None,
            multisample: Default::default(),
            multiview: None,
            cache: None,
        });
        let buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("gizmo vertices"),
            size: (MAX_VERTICES * std::mem::size_of::<GizmoVertex>()) as wgpu::BufferAddress,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            pipeline,
            buffer,
            vertex_count: 0,
            cursor: Vec2::splat(-1000.0),
            hover: None,
            drag: None,
        }
    }

    pub fn is_dragging(&self) -> bool {
        self.drag.is_some()
    }

    /// Ends the drag. `true` if there was one.
    pub fn end_drag(&mut self) -> bool {
        self.drag.take().is_some()
    }

    pub fn cancel(&mut self) {
        self.drag = None;
        self.hover = None;
    }

    // -------------------------------------------------------------- interaction

    /// The gizmo piece under the cursor, if any.
    fn pick(&self, view: &GizmoView, mode: GizmoMode, t: &Transform) -> Option<Handle> {
        let f = Frame::new(view, mode, t);
        let cursor = self.cursor;
        let center_px = view.project(f.center);

        if mode != GizmoMode::Rotate {
            if let Some(c) = center_px {
                if c.distance(cursor) <= CENTER_HIT_PIXELS {
                    return Some(Handle::Center);
                }
            }
        }

        let mut best: Option<(Handle, f32)> = None;
        let mut consider = |handle: Handle, dist: f32| {
            if dist <= HIT_PIXELS && best.map_or(true, |(_, d)| dist < d) {
                best = Some((handle, dist));
            }
        };
        for i in 0..3 {
            if mode == GizmoMode::Rotate {
                for (a, b) in f.ring_segments(view, i) {
                    consider(Handle::Axis(i), distance_to_segment(cursor, a, b));
                }
            } else if let (Some(a), Some(b)) = (center_px, view.project(f.center + f.axes[i] * f.axis_len)) {
                consider(Handle::Axis(i), distance_to_segment(cursor, a, b));
            }
        }
        best.map(|(handle, _)| handle)
    }

    /// Tries to start dragging whatever is under the cursor. `true` if it grabbed something
    /// (in that case the camera must not receive the click).
    pub fn begin_drag(&mut self, view: &GizmoView, mode: GizmoMode, t: Transform) -> bool {
        let Some(handle) = self.pick(view, mode, &t) else {
            return false;
        };
        let f = Frame::new(view, mode, &t);
        let (origin, dir) = view.ray(self.cursor);
        let mut drag = Drag {
            handle,
            mode,
            start: t,
            anchor: 0.0,
            point: Vec3::ZERO,
            normal: (view.eye - f.center).normalize_or_zero(),
            cursor0: self.cursor,
        };
        let started = match (mode, handle) {
            (GizmoMode::Rotate, Handle::Axis(i)) => match ray_plane(origin, dir, f.center, f.axes[i]) {
                Some(hit) => {
                    drag.anchor = f.ring_angle(i, hit);
                    true
                }
                None => false,
            },
            (GizmoMode::Move | GizmoMode::Scale, Handle::Axis(i)) => {
                match closest_on_axis(origin, dir, f.center, f.axes[i]) {
                    Some(s) if s.abs() > 1e-3 => {
                        drag.anchor = s;
                        true
                    }
                    _ => false,
                }
            }
            (GizmoMode::Move, Handle::Center) => match ray_plane(origin, dir, f.center, drag.normal) {
                Some(hit) => {
                    drag.point = hit;
                    true
                }
                None => false,
            },
            (GizmoMode::Scale, Handle::Center) => true,
            (GizmoMode::Rotate, Handle::Center) => false,
        };
        if started {
            self.drag = Some(drag);
        }
        started
    }

    /// The new transformation while dragging (or `None` if there is no drag).
    pub fn drag_update(&self, view: &GizmoView, cursor: Vec2) -> Option<Transform> {
        let drag = self.drag?;
        let (origin, dir) = view.ray(cursor);
        let start = drag.start;
        let center = start.position;
        let axes = axes_for(drag.mode, &start);
        let mut t = start;

        match (drag.mode, drag.handle) {
            (GizmoMode::Move, Handle::Axis(i)) => {
                let s = closest_on_axis(origin, dir, center, axes[i])?;
                t.position = center + axes[i] * (s - drag.anchor);
            }
            (GizmoMode::Move, Handle::Center) => {
                let hit = ray_plane(origin, dir, center, drag.normal)?;
                t.position = start.position + (hit - drag.point);
            }
            (GizmoMode::Rotate, Handle::Axis(i)) => {
                let hit = ray_plane(origin, dir, center, axes[i])?;
                let frame = Frame {
                    center,
                    axes,
                    axis_len: 0.0,
                    ring_radius: 0.0,
                };
                // Angle difference wrapped to [-π, π): avoids jumps when crossing ±π.
                let delta = (frame.ring_angle(i, hit) - drag.anchor + PI).rem_euclid(TAU) - PI;
                t.rotation = (Quat::from_axis_angle(axes[i], delta) * start.rotation).normalize();
            }
            (GizmoMode::Scale, Handle::Axis(i)) => {
                let s = closest_on_axis(origin, dir, center, axes[i])?;
                let ratio = (s / drag.anchor).max(0.01);
                t.scale[i] = (start.scale[i] * ratio).clamp(MIN_SCALE, MAX_SCALE);
            }
            (GizmoMode::Scale, Handle::Center) => {
                // Dragging up enlarges, down shrinks.
                let factor = ((drag.cursor0.y - cursor.y) * 0.01).exp();
                t.scale = (start.scale * factor).clamp(Vec3::splat(MIN_SCALE), Vec3::splat(MAX_SCALE));
            }
            (GizmoMode::Rotate, Handle::Center) => return None,
        }
        Some(t)
    }

    // -------------------------------------------------------------- drawing

    /// Generates the frame's arrows / rings and uploads them to the GPU. The 3D outline
    /// of the selected mesh is drawn in the scene pass, not here.
    pub fn prepare(
        &mut self,
        queue: &wgpu::Queue,
        view: &GizmoView,
        mode: GizmoMode,
        selected: Option<Transform>,
    ) {
        let mut painter = Painter::new(view.size);
        match selected {
            Some(t) => {
                let mode = self.drag.map_or(mode, |d| d.mode);
                if self.drag.is_none() {
                    self.hover = self.pick(view, mode, &t);
                }
                self.draw_handles(&mut painter, view, mode, &t);
            }
            None => {
                self.hover = None;
                self.drag = None;
            }
        }
        self.vertex_count = painter.vertices.len() as u32;
        if !painter.vertices.is_empty() {
            queue.write_buffer(&self.buffer, 0, bytemuck::cast_slice(&painter.vertices));
        }
    }

    fn draw_handles(&self, painter: &mut Painter, view: &GizmoView, mode: GizmoMode, t: &Transform) {
        let f = Frame::new(view, mode, t);
        let active = self.drag.map(|d| d.handle).or(self.hover);
        let axis_color = |i: usize| {
            if active == Some(Handle::Axis(i)) {
                HOVER_COLOR
            } else {
                AXIS_COLORS[i]
            }
        };
        let center_color = if active == Some(Handle::Center) {
            HOVER_COLOR
        } else {
            CENTER_COLOR
        };

        if mode == GizmoMode::Rotate {
            for i in 0..3 {
                let width = if active == Some(Handle::Axis(i)) { 5.0 } else { 3.0 };
                for (a, b) in f.ring_segments(view, i) {
                    painter.line(a, b, width, axis_color(i));
                }
            }
            return;
        }

        let Some(c) = view.project(f.center) else {
            return;
        };
        for i in 0..3 {
            let color = axis_color(i);
            let Some(tip) = view.project(f.center + f.axes[i] * f.axis_len) else {
                continue;
            };
            if mode == GizmoMode::Move {
                // Line + arrowhead (triangle) over the last 20 %.
                let Some(base) = view.project(f.center + f.axes[i] * (f.axis_len * 0.8)) else {
                    continue;
                };
                painter.line(c, base, 3.0, color);
                let dir = (tip - base).normalize_or_zero();
                let perp = Vec2::new(-dir.y, dir.x);
                painter.tri(tip, base + perp * 7.0, base - perp * 7.0, color);
            } else {
                painter.line(c, tip, 3.0, color);
                painter.square(tip, 6.0, color);
            }
        }
        painter.square(c, if mode == GizmoMode::Scale { 7.0 } else { 5.0 }, center_color);
    }

    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>) {
        if self.vertex_count == 0 {
            return;
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_vertex_buffer(0, self.buffer.slice(..));
        pass.draw(0..self.vertex_count, 0..1);
    }
}
