//! Orbital camera: rotates around a point (`target`).
//!
//! Controles:
//!   - Left click + drag: rotate
//!   - Middle click + drag: pan
//!   - Right click: creation context menu
//!   - Mouse wheel: zoom in / out
//!   - R key: return to the initial view

use glam::{Mat4, Vec3};
use winit::{
    event::{ElementState, KeyEvent, MouseButton, MouseScrollDelta, WindowEvent},
    keyboard::{KeyCode, PhysicalKey},
};

pub const FOV_Y_DEGREES: f32 = 45.0;
/// With reverse-Z and an infinite far plane only `near` is needed.
const Z_NEAR: f32 = 0.05;

const ROTATE_SPEED: f32 = 0.005; // radians per pixel
const ZOOM_STEP: f32 = 0.9; // each wheel step leaves the distance at 90 %
const PIXELS_PER_STEP: f32 = 50.0; // for touchpads, which report in pixels
const MIN_DISTANCE: f32 = 0.2;
const MAX_DISTANCE: f32 = 100.0;
/// A bit less than 90°: right at the poles `look_at` breaks.
const MAX_PITCH: f32 = 1.55;
/// How fast the camera reaches its destination when focusing (higher = more abrupt).
const FOCUS_SPEED: f32 = 8.0;
/// Extra margin when framing: 1.2 = the object takes up ~83 % of the view height.
const FOCUS_MARGIN: f32 = 1.2;

pub struct OrbitCamera {
    /// Point the camera looks at.
    target: Vec3,
    /// Distance from the camera to `target`.
    distance: f32,
    /// Horizontal rotation (around the Y axis), in radians.
    yaw: f32,
    /// Vertical tilt, in radians.
    pitch: f32,

    rotating: bool,
    panning: bool,
    last_cursor: Option<(f64, f64)>,

    /// Initial view (eye, target), for the reset.
    home: (Vec3, Vec3),

    /// Destination of a focus animation: (target, distance).
    goal: Option<(Vec3, f32)>,
}

impl OrbitCamera {
    /// Creates the camera at `eye`, looking toward `target`.
    pub fn new(eye: Vec3, target: Vec3) -> Self {
        let offset = eye - target;
        let distance = offset.length().clamp(MIN_DISTANCE, MAX_DISTANCE);
        let yaw = offset.x.atan2(offset.z);
        let pitch = (offset.y / distance)
            .clamp(-1.0, 1.0)
            .asin()
            .clamp(-MAX_PITCH, MAX_PITCH);

        Self {
            target,
            distance,
            yaw,
            pitch,
            rotating: false,
            panning: false,
            last_cursor: None,
            home: (eye, target),
            goal: None,
        }
    }

    /// Camera position in the world (spherical -> Cartesian coordinates).
    pub fn eye(&self) -> Vec3 {
        let direction = Vec3::new(
            self.pitch.cos() * self.yaw.sin(),
            self.pitch.sin(),
            self.pitch.cos() * self.yaw.cos(),
        );
        self.target + direction * self.distance
    }

    /// Point the camera looks at; used to place new primitives near the viewport.
    pub fn target(&self) -> Vec3 {
        self.target
    }

    /// Horizontal axes of the camera in the world: (right, forward).
    /// Useful for moving the model "as seen on screen".
    pub fn ground_axes(&self) -> (Vec3, Vec3) {
        let (sin, cos) = self.yaw.sin_cos();
        (Vec3::new(cos, 0.0, -sin), Vec3::new(-sin, 0.0, -cos))
    }

    /// Frames a sphere (center, radius): the camera slides until it looks at it head-on
    /// at just the right distance for it to fit entirely. Keeps the current orbit angle.
    pub fn focus(&mut self, center: Vec3, radius: f32, aspect: f32) {
        let half_v = FOV_Y_DEGREES.to_radians() * 0.5;
        // In narrow windows the limit is the horizontal field of view.
        let half_h = (half_v.tan() * aspect).atan();
        let distance = radius.max(1e-3) / half_v.min(half_h).sin() * FOCUS_MARGIN;
        self.goal = Some((center, distance.clamp(MIN_DISTANCE, MAX_DISTANCE)));
    }

    /// Advances the focus animation. Call once per frame with the delta time.
    pub fn update(&mut self, dt: f32) {
        let Some((goal_target, goal_distance)) = self.goal else {
            return;
        };
        // Exponential smoothing: independent of FPS.
        let k = 1.0 - (-FOCUS_SPEED * dt).exp();
        self.target = self.target.lerp(goal_target, k);
        self.distance += (goal_distance - self.distance) * k;
        if self.target.distance(goal_target) < 1e-3 && (goal_distance - self.distance).abs() < 1e-3 {
            self.target = goal_target;
            self.distance = goal_distance;
            self.goal = None;
        }
    }

    pub fn view_proj(&self, aspect: f32) -> Mat4 {
        // Reverse-Z: near = 1.0, far = 0.0. Distributes the float depth's precision
        // much better. Requires `depth_compare: Greater` and a clear to 0.0.
        let proj = Mat4::perspective_infinite_reverse_rh(FOV_Y_DEGREES.to_radians(), aspect, Z_NEAR);
        let view = Mat4::look_at_rh(self.eye(), self.target, Vec3::Y);
        proj * view
    }

    /// Receives the window events and updates the camera.
    /// `viewport_height` is the window height in physical pixels.
    pub fn process_event(&mut self, event: &WindowEvent, viewport_height: f32) {
        match event {
            WindowEvent::MouseInput { state, button, .. } => {
                let pressed = *state == ElementState::Pressed;
                match button {
                    MouseButton::Left => self.rotating = pressed,
                    MouseButton::Middle => self.panning = pressed,
                    _ => {}
                }
            }
            WindowEvent::CursorMoved { position, .. } => {
                if let Some((last_x, last_y)) = self.last_cursor {
                    let dx = (position.x - last_x) as f32;
                    let dy = (position.y - last_y) as f32;

                    if self.rotating {
                        self.rotate(dx, dy);
                    } else if self.panning {
                        self.pan(dx, dy, viewport_height);
                    }
                }
                self.last_cursor = Some((position.x, position.y));
            }
            WindowEvent::CursorLeft { .. } => self.last_cursor = None,
            // If the window loses focus, the "button release" may never arrive.
            WindowEvent::Focused(false) => {
                self.rotating = false;
                self.panning = false;
            }
            WindowEvent::MouseWheel { delta, .. } => {
                let steps = match *delta {
                    MouseScrollDelta::LineDelta(_, y) => y,
                    MouseScrollDelta::PixelDelta(p) => p.y as f32 / PIXELS_PER_STEP,
                };
                self.zoom(steps);
            }
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(KeyCode::KeyR),
                        state: ElementState::Pressed,
                        ..
                    },
                ..
            } => self.reset(),
            _ => {}
        }
    }

    fn rotate(&mut self, dx: f32, dy: f32) {
        self.yaw -= dx * ROTATE_SPEED;
        self.pitch = (self.pitch + dy * ROTATE_SPEED).clamp(-MAX_PITCH, MAX_PITCH);
    }

    /// Moves the look-at point in the screen plane, so that the model
    /// "follows" the cursor regardless of the zoom.
    fn pan(&mut self, dx: f32, dy: f32, viewport_height: f32) {
        self.goal = None;
        let forward = (self.target - self.eye()).normalize();
        let right = forward.cross(Vec3::Y).normalize();
        let up = right.cross(forward);

        // How many world units one pixel measures at the target's distance.
        let half_fov = FOV_Y_DEGREES.to_radians() * 0.5;
        let units_per_pixel = 2.0 * self.distance * half_fov.tan() / viewport_height.max(1.0);

        // On screen Y grows downward; in the world, upward.
        self.target += (up * dy - right * dx) * units_per_pixel;
    }

    /// `steps` > 0 zooms in, `steps` < 0 zooms out.
    /// It is multiplicative: fine up close and fast far away.
    fn zoom(&mut self, steps: f32) {
        self.goal = None;
        self.distance = (self.distance * ZOOM_STEP.powf(steps)).clamp(MIN_DISTANCE, MAX_DISTANCE);
    }

    fn reset(&mut self) {
        *self = Self::new(self.home.0, self.home.1);
    }
}