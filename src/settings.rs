//! Graphics settings panel integrated into the viewport.
//! It uses no external GUI backend: it generates a small mesh of 2D triangles and
//! only draws it when the panel is open.


/// Fast hasher (FNV-1a over 8-byte blocks) for the hierarchy signature, which is computed
/// EVERY frame over all the names. SipHash (`DefaultHasher`) is several times slower and
/// malicious collision resistance is not needed.
struct FastHasher(u64);

impl FastHasher {
    fn new() -> Self {
        Self(0xcbf2_9ce4_8422_2325)
    }
}

impl Hasher for FastHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        let mut chunks = bytes.chunks_exact(8);
        for chunk in &mut chunks {
            let word = u64::from_le_bytes(chunk.try_into().unwrap());
            self.0 = (self.0 ^ word).wrapping_mul(0x0100_0000_01b3).rotate_left(23);
        }
        for &b in chunks.remainder() {
            self.0 = (self.0 ^ u64::from(b)).wrapping_mul(0x0100_0000_01b3);
        }
    }

    fn write_u8(&mut self, n: u8) {
        self.0 = (self.0 ^ u64::from(n)).wrapping_mul(0x0100_0000_01b3);
    }

    fn write_u64(&mut self, n: u64) {
        self.0 = (self.0 ^ n).wrapping_mul(0x0100_0000_01b3).rotate_left(23);
    }

    fn write_usize(&mut self, n: usize) {
        self.write_u64(n as u64);
    }
}
use std::collections::HashSet;
use std::hash::{Hash, Hasher};
use std::time::{Duration, Instant};

use bytemuck::{Pod, Zeroable};
use glam::Vec2;
use crate::model::PrimitiveKind;
use crate::model::{Scene, SceneSource};
use winit::{
    event::{ElementState, MouseButton, MouseScrollDelta, WindowEvent},
    keyboard::{Key, KeyCode, PhysicalKey},
};

const PANEL_X: f32 = 20.0;
const PANEL_Y: f32 = 42.0;
const PANEL_W: f32 = 440.0;
/// Tabs of the graphics settings panel.
const TAB_COUNT: usize = 3;
const TAB_LABELS: [&str; TAB_COUNT] = ["LIGHT", "IMAGE", "EFFECTS"];
/// Vertical positions relative to the top of the panel.
const TAB_BAR_Y: f32 = 52.0;
const TAB_H: f32 = 28.0;
const CONTENT_TOP: f32 = 98.0;
const SECTION_H: f32 = 26.0;
const SECTION_GAP: f32 = 14.0;
const ROW_H: f32 = 33.0;
const CTRL_H: f32 = 26.0;
const FOOTER_H: f32 = 40.0;
/// Initial height of the panel (recalculated on every draw according to the active tab).
const PANEL_H_DEFAULT: f32 = 520.0;
/// Multipliers of the distance at which the LOD starts simplifying meshes:
/// x2 = the reduced levels appear at twice the distance (more quality, less performance);
/// x0.5 = at half (more performance). Equivalent to dividing the pixel error tolerance.
pub const LOD_DISTANCE_SCALES: [f32; 9] = [0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0];
/// Default index in `LOD_DISTANCE_SCALES` (x1.0).
pub const LOD_DISTANCE_DEFAULT: usize = 2;
const FOG_DENSITY_LABELS: [f32; 6] = [0.001, 0.0025, 0.005, 0.008, 0.012, 0.020];
const FOG_HEIGHT_LABELS: [f32; 6] = [0.0, 0.10, 0.20, 0.35, 0.50, 0.75];
const BLOOM_LABELS: [f32; 6] = [0.0, 0.025, 0.05, 0.08, 0.12, 0.18];
/// Auto exposure keys (target average luminance). `main.rs` also uses it
/// for the composite factor, so the panel and the shader never get out of sync.
pub const EXPOSURE_KEYS: [f32; 5] = [0.30, 0.38, 0.45, 0.55, 0.75];
/// Part of the measured deviation that is corrected: 0.25 almost fixes the exposure, 1.0 follows it
/// completely (more correction and more lurching when the framing changes).
pub const EXPOSURE_STRENGTHS: [f32; 5] = [0.25, 0.40, 0.55, 0.75, 1.00];
/// Intensity of the sun shafts (`godrays.wgsl`). 0 is equivalent to turning them off.
pub const RAYS_INTENSITIES: [f32; 6] = [0.0, 0.10, 0.20, 0.35, 0.55, 0.85];
const VIGNETTE_LABELS: [f32; 6] = [0.0, 0.15, 0.25, 0.35, 0.50, 0.70];
const MENU_W: f32 = 188.0;
const MENU_H: f32 = 216.0;
const MENU_ROW_H: f32 = 28.0;
/// Height of the top menu bar (File, Edit, ...).
const MENU_BAR_H: f32 = 30.0;
/// Top Y of the hierarchy panel (just below the menu bar).
const HIER_Y: f32 = 40.0;

/// Menu entry: (text, displayed shortcut, action id; 0 = separator/no action).
type MenuEntry = (&'static str, &'static str, u8);
const MENU_TITLES: [&str; 5] = ["FILE", "EDIT", "CREATE", "VIEW", "HELP"];
const MODE_LABELS: [&str; 3] = ["MOVE", "ROTATE", "SCALE"];
const MENU_FILE: &[MenuEntry] = &[
    ("NEW SCENE", "CTRL+N", 40),
    ("-", "", 0),
    ("OPEN SCENE...", "CTRL+O", 2),
    ("SAVE", "CTRL+S", 1),
    ("SAVE AS...", "CTRL+SHIFT+S", 41),
    ("-", "", 0),
    ("IMPORT GLB/GLTF MODEL", "CTRL+I", 33),
    ("-", "", 0),
    ("EXIT", "", 3),
];
const MENU_EDIT: &[MenuEntry] = &[
    ("UNDO", "CTRL+Z", 4),
    ("REDO", "CTRL+Y", 5),
    ("SELECT ALL", "CTRL+A", 27),
    ("-", "", 0),
    ("DUPLICATE", "SHIFT+D", 6),
    ("RENAME", "F2", 7),
    ("DELETE", "DEL", 8),
    ("-", "", 0),
    ("RESET TRANSFORM", "0", 9),
];
const MENU_CREATE: &[MenuEntry] = &[
    ("EMPTY GROUP", "", 10),
    ("-", "", 0),
    ("PLANE", "", 11),
    ("CUBE", "", 12),
    ("SPHERE", "", 13),
    ("CYLINDER", "", 14),
    ("CONE", "", 15),
];
const MENU_VIEW: &[MenuEntry] = &[
    ("GRAPHICS SETTINGS", "F1", 17),
    ("-", "", 0),
    ("MOVE", "1", 18),
    ("ROTATE", "2", 19),
    ("SCALE", "3", 20),
    ("-", "", 0),
    ("NEXT OBJECT", "TAB", 21),
    ("FOCUS SELECTION", "", 22),
    ("-", "", 0),
    ("VERTICAL SYNC", "V", 23),
    ("AUTO LOD", "L", 25),
    ("STATISTICS", "F3", 26),
    ("-", "", 0),
    ("BLOOM", "B", 28),
    ("FOG", "N", 29),
    ("VIGNETTE", "K", 30),
    ("SSAO", "", 31),
    ("SSR", "", 32),
];
const MENU_HELP: &[MenuEntry] = &[("KEYBOARD SHORTCUTS", "", 24)];
const MENU_ENTRIES: [&[MenuEntry]; 5] = [MENU_FILE, MENU_EDIT, MENU_CREATE, MENU_VIEW, MENU_HELP];

const SHORTCUT_LINES: &[(&str, &str)] = &[
    ("F1", "GRAPHICS SETTINGS"),
    ("1 / 2 / 3", "MOVE / ROTATE / SCALE"),
    ("CTRL+I", "IMPORT GLB / GLTF MODEL"),
    ("CTRL+S / CTRL+O", "SAVE / OPEN SCENE"),
    ("CTRL+SHIFT+S", "SAVE SCENE AS"),
    ("CTRL+N", "NEW SCENE"),
    ("CTRL+Z / CTRL+Y", "UNDO / REDO"),
    ("CTRL+A", "SELECT ALL"),
    ("SHIFT+D", "DUPLICATE SELECTION"),
    ("F2", "RENAME"),
    ("DEL", "DELETE"),
    ("0", "RESET TRANSFORM"),
    ("TAB", "NEXT OBJECT"),
    ("V / T / F", "VSYNC / TONEMAP / FPS LIMIT"),
    ("L", "AUTO LOD"),
    ("B / N / K", "BLOOM / FOG / VIGNETTE"),
    ("F3", "STATISTICS"),
    ("DOUBLE CLICK", "FOCUS OBJECT"),
    ("CTRL/SHIFT+CLICK", "MULTI SELECT"),
    ("RIGHT CLICK", "CREATE MENU"),
    ("DRAG GLB", "IMPORT MODEL"),
];

fn text_width(label: &str, scale: f32) -> f32 {
    if crate::font::available() {
        return crate::font::measure(label, crate::font::px_for_scale(scale));
    }
    (label.chars().count() as f32 * 6.0 * scale - scale).max(0.0)
}

/// Trims `text` so it fits in `max_w` pixels, adding «…» if it had to be cut.
fn fit_text(text: &str, scale: f32, max_w: f32) -> String {
    if text_width(text, scale) <= max_w {
        return text.to_string();
    }
    let mut out = String::new();
    for ch in text.chars() {
        out.push(ch);
        if text_width(&out, scale) + text_width("…", scale) > max_w {
            out.pop();
            break;
        }
    }
    out.push('…');
    out
}

fn bar_menu_rects() -> [Rect; 5] {
    let mut rects = [Rect { x: 0.0, y: 0.0, w: 0.0, h: 0.0 }; 5];
    let mut x = 6.0;
    for (i, title) in MENU_TITLES.iter().enumerate() {
        let w = text_width(title, 1.6) + 24.0;
        rects[i] = Rect { x, y: 3.0, w, h: MENU_BAR_H - 6.0 };
        x += w + 2.0;
    }
    rects
}

fn bar_mode_rects(width: f32) -> [Rect; 3] {
    let widths = [66.0_f32, 66.0, 82.0];
    let total: f32 = widths.iter().sum::<f32>() + 8.0;
    let mut x = (width - total - 10.0).max(0.0);
    let mut rects = [Rect { x: 0.0, y: 0.0, w: 0.0, h: 0.0 }; 3];
    for i in 0..3 {
        rects[i] = Rect { x, y: 4.0, w: widths[i], h: MENU_BAR_H - 8.0 };
        x += widths[i] + 4.0;
    }
    rects
}

fn dropdown_width(entries: &[MenuEntry]) -> f32 {
    let mut w = 0.0_f32;
    for (label, shortcut, _) in entries {
        w = w.max(text_width(label, 1.5) + text_width(shortcut, 1.3) + 56.0);
    }
    w.max(170.0)
}

fn entry_height(entry: &MenuEntry) -> f32 {
    if entry.0 == "-" { 9.0 } else { 26.0 }
}

fn dropdown_height(entries: &[MenuEntry]) -> f32 {
    entries.iter().map(entry_height).sum::<f32>() + 8.0
}

/// Maps accented letters to their unaccented version (the 5x7 font only has A-Z).
fn fold_char(c: char) -> char {
    match c {
        'á' | 'à' | 'ä' | 'Á' | 'À' | 'Ä' => 'A',
        'é' | 'è' | 'ë' | 'É' | 'È' | 'Ë' => 'E',
        'í' | 'ì' | 'ï' | 'Í' | 'Ì' | 'Ï' => 'I',
        'ó' | 'ò' | 'ö' | 'Ó' | 'Ò' | 'Ö' => 'O',
        'ú' | 'ù' | 'ü' | 'Ú' | 'Ù' | 'Ü' => 'U',
        'ñ' | 'Ñ' => 'N',
        '…' => '.',
        other => other,
    }
}

#[derive(Clone, Debug)]
pub enum SettingsAction {
    ImportModel,
    ToggleShadows,
    ShadowQuality(usize),
    RenderScale(usize),
    ToneMap(u32),
    ToggleVsync,
    ToggleFxaa,
    ToggleAutoExposure,
    /// Auto exposure key: 0 subtracts, 1 adds.
    ExposureKey(usize),
    /// Auto exposure strength: 0 subtracts, 1 adds.
    ExposureStrength(usize),
    ToggleRays,
    /// Sun shafts intensity: 0 subtracts, 1 adds.
    RaysIntensity(usize),
    ToggleGround,
    ShadowBias(usize),
    SunIntensity(usize),
    RotateSun(i32),
    Create(PrimitiveKind),
    CreateEmptyGroup,
    SelectObject(usize),
    ToggleObjectVisibility(usize),
    RenameObject(usize, String),
    /// Drag and drop in the hierarchy: (object, new parent; `None` = scene root).
    ReparentObject(usize, Option<usize>),
    NewScene,
    SaveScene,
    SaveSceneAs,
    LoadScene,
    Quit,
    Undo,
    Redo,
    DuplicateSelected,
    RenameSelected,
    DeleteSelected,
    ResetSelected,
    SelectNext,
    FocusSelected,
    /// 0 = move, 1 = rotate, 2 = scale.
    SetEditMode(u8),
    ToggleLod,
    ToggleLodDensity,
    /// 0 = bring the LOD closer (more performance), 1 = push it away (more quality).
    LodDistance(usize),
    ToggleInstancing,
    ToggleStats,
    ToggleBloom,
    ToggleFog,
    ToggleVignette,
    FogDensity(usize),
    FogHeight(usize),
    BloomIntensity(usize),
    VignetteStrength(usize),
    ToggleSsao,
    SsaoStrength(usize),
    SsaoRadius(usize),
    SsaoQuality(usize),
    ToggleSsr,
    SsrQuality(usize),
    /// Multi-selection from the hierarchy: (objects, primary, add to the current selection).
    SetSelection(Vec<usize>, usize, bool),
    /// Ctrl+click: adds or removes an object from the selection.
    ToggleSelect(usize),
    /// Double click in the hierarchy: selects only that object and centers the camera.
    FocusObject(usize),
    SelectAll,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub struct SettingsValues {
    pub shadows_enabled: bool,
    pub shadow_quality: usize,
    pub render_scale: usize,
    pub tone_mode: u32,
    pub vsync: bool,
    pub fxaa_enabled: bool,
    pub auto_exposure: bool,
    pub exposure_key: usize,
    pub exposure_strength: usize,
    pub rays_enabled: bool,
    pub rays_intensity: usize,
    pub ground_enabled: bool,
    pub shadow_bias: usize,
    pub sun_intensity: usize,
    pub edit_mode: u8,
    pub lod_enabled: bool,
    pub lod_density_enabled: bool,
    pub lod_distance: usize,
    pub instancing_enabled: bool,
    pub stats_enabled: bool,
    pub bloom_enabled: bool,
    pub fog_enabled: bool,
    pub vignette_enabled: bool,
    pub fog_density: usize,
    pub fog_height: usize,
    pub bloom_intensity: usize,
    pub vignette_strength: usize,
    pub ssao_enabled: bool,
    pub ssao_strength: usize,
    pub ssao_radius: usize,
    pub ssao_quality: usize,
    pub ssr_enabled: bool,
    pub ssr_quality: usize,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct UiVertex {
    position: [f32; 2],
    color: [f32; 4],
    uv: [f32; 2],
}

impl UiVertex {
    const ATTRIBS: [wgpu::VertexAttribute; 3] =
        wgpu::vertex_attr_array![0 => Float32x2, 1 => Float32x4, 2 => Float32x2];

    fn layout() -> wgpu::VertexBufferLayout<'static> {
        wgpu::VertexBufferLayout {
            array_stride: std::mem::size_of::<Self>() as wgpu::BufferAddress,
            step_mode: wgpu::VertexStepMode::Vertex,
            attributes: &Self::ATTRIBS,
        }
    }
}

#[derive(Clone, Copy)]
struct Rect {
    x: f32,
    y: f32,
    w: f32,
    h: f32,
}

impl Rect {
    fn contains(self, p: Vec2) -> bool {
        p.x >= self.x && p.x <= self.x + self.w && p.y >= self.y && p.y <= self.y + self.h
    }
}

/// A visible row of the hierarchy tree.
#[derive(Clone, Copy)]
struct HierEntry {
    index: usize,
    depth: usize,
    has_children: bool,
    collapsed: bool,
}

/// Drop target when dragging a hierarchy row.
#[derive(Clone, Copy, PartialEq, Eq)]
enum DropTarget {
    None,
    /// No parent (scene root).
    Root,
    /// Child of the indicated object.
    OnRow(usize),
}

/// Indentation per depth level, in pixels.
const HIER_INDENT: f32 = 14.0;
const HIER_MAX_DEPTH: usize = 8;

/// Returns the hierarchy flattened in tree order, without the descendants of collapsed nodes.
/// Orphan objects or invalid references are kept as roots so they are not lost.
fn hierarchy_entries(scenes: &[Scene], collapsed: &HashSet<usize>) -> Vec<HierEntry> {
    /// Marks as seen all the descendants of a collapsed node, so the
    /// final orphan pass doesn't show them as roots.
    fn skip(index: usize, children: &[Vec<usize>], seen: &mut [bool]) {
        for &child in &children[index] {
            if !seen[child] {
                seen[child] = true;
                skip(child, children, seen);
            }
        }
    }
    fn visit(
        index: usize,
        depth: usize,
        children: &[Vec<usize>],
        collapsed: &HashSet<usize>,
        seen: &mut [bool],
        out: &mut Vec<HierEntry>,
    ) {
        if index >= children.len() || seen[index] { return; }
        seen[index] = true;
        let has_children = !children[index].is_empty();
        let is_collapsed = has_children && collapsed.contains(&index);
        out.push(HierEntry { index, depth, has_children, collapsed: is_collapsed });
        if is_collapsed {
            skip(index, children, seen);
            return;
        }
        for &child in &children[index] {
            visit(child, depth + 1, children, collapsed, seen, out);
        }
    }
    let mut children = vec![Vec::new(); scenes.len()];
    let mut roots = Vec::new();
    for (index, scene) in scenes.iter().enumerate() {
        match scene.parent {
            Some(parent) if parent < scenes.len() && parent != index => children[parent].push(index),
            _ => roots.push(index),
        }
    }
    let mut seen = vec![false; scenes.len()];
    let mut out = Vec::with_capacity(scenes.len());
    for index in roots {
        visit(index, 0, &children, collapsed, &mut seen, &mut out);
    }
    for index in 0..scenes.len() {
        if !seen[index] { visit(index, 0, &children, collapsed, &mut seen, &mut out); }
    }
    out
}

struct Painter {
    vertices: Vec<UiVertex>,
    size: Vec2,
    transform_scale: f32,
    transform_origin: Vec2,
    /// UV of the white texel in the font atlas (for flat-color rectangles).
    white: [f32; 2],
}

impl Painter {
    fn new(width: u32, height: u32) -> Self {
        Self {
            vertices: Vec::with_capacity(4096),
            size: Vec2::new(width.max(1) as f32, height.max(1) as f32),
            transform_scale: 1.0,
            transform_origin: Vec2::ZERO,
            white: crate::font::white_uv(),
        }
    }

    fn set_transform(&mut self, scale: f32, origin: Vec2) {
        self.transform_scale = scale;
        self.transform_origin = origin;
    }

    fn vertex(&self, x: f32, y: f32, color: [f32; 4]) -> UiVertex {
        self.vertex_uv(x, y, color, self.white)
    }

    fn vertex_uv(&self, x: f32, y: f32, color: [f32; 4], uv: [f32; 2]) -> UiVertex {
        let transformed = self.transform_origin
            + (Vec2::new(x, y) - self.transform_origin) * self.transform_scale;
        UiVertex {
            position: [transformed.x / self.size.x * 2.0 - 1.0, 1.0 - transformed.y / self.size.y * 2.0],
            color,
            uv,
        }
    }

    fn rect(&mut self, rect: Rect, color: [f32; 4]) {
        let x0 = rect.x;
        let y0 = rect.y;
        let x1 = rect.x + rect.w;
        let y1 = rect.y + rect.h;
        let a = self.vertex(x0, y0, color);
        let b = self.vertex(x1, y0, color);
        let c = self.vertex(x1, y1, color);
        let d = self.vertex(x0, y1, color);
        self.vertices.extend_from_slice(&[a, b, c, a, c, d]);
    }

    fn line(&mut self, x: f32, y: f32, width: f32, color: [f32; 4]) {
        self.rect(Rect { x, y, w: width, h: 1.0 }, color);
    }

    /// Text with smoothed TrueType font. `y` is the top edge of the capital letters.
    fn text_ttf(&mut self, x: f32, y: f32, text: &str, scale: f32, color: [f32; 4]) {
        let ts = self.transform_scale.max(0.01);
        // Rasterized at the final on-screen size (logical size * panel scale): always sharp.
        let raster_px = crate::font::px_for_scale(scale) * ts;
        let baseline = y + 7.0 * scale;
        let snap = (ts - 1.0).abs() < 1e-3;
        let mut pen = x;
        for ch in text.chars() {
            let Some(g) = crate::font::glyph(ch, raster_px) else { continue };
            if g.w > 0.0 && g.h > 0.0 {
                let mut gx = pen + g.xmin / ts;
                let mut gy = baseline - (g.ymin + g.h) / ts;
                if snap {
                    gx = gx.round();
                    gy = gy.round();
                }
                let (gw, gh) = (g.w / ts, g.h / ts);
                let [u0, v0, u1, v1] = g.uv;
                let a = self.vertex_uv(gx, gy, color, [u0, v0]);
                let b = self.vertex_uv(gx + gw, gy, color, [u1, v0]);
                let c = self.vertex_uv(gx + gw, gy + gh, color, [u1, v1]);
                let d = self.vertex_uv(gx, gy + gh, color, [u0, v1]);
                self.vertices.extend_from_slice(&[a, b, c, a, c, d]);
            }
            pen += g.advance / ts;
        }
    }

    fn text(&mut self, x: f32, y: f32, text: &str, scale: f32, color: [f32; 4]) {
        if crate::font::available() {
            self.text_ttf(x, y, text, scale, color);
            return;
        }
        let advance = 6.0 * scale;
        let mut pen_x = x;
        for ch in text.chars() {
            let rows = glyph(fold_char(ch).to_ascii_uppercase());
            for (row, bits) in rows.iter().enumerate() {
                for col in 0..5 {
                    if bits & (1 << (4 - col)) != 0 {
                        self.rect(
                            Rect {
                                x: pen_x + col as f32 * scale,
                                y: y + row as f32 * scale,
                                w: scale,
                                h: scale,
                            },
                            color,
                        );
                    }
                }
            }
            pen_x += advance;
        }
    }

    fn button(&mut self, rect: Rect, label: &str, selected: bool) {
        let fill = if selected {
            [0.10, 0.34, 0.40, 0.98]
        } else {
            [0.095, 0.115, 0.15, 0.96]
        };
        let edge = if selected {
            [0.28, 0.78, 0.84, 1.0]
        } else {
            [0.25, 0.30, 0.36, 1.0]
        };
        self.rect(rect, fill);
        self.rect(Rect { x: rect.x, y: rect.y, w: rect.w, h: 1.0 }, edge);
        self.rect(Rect { x: rect.x, y: rect.y + rect.h - 1.0, w: rect.w, h: 1.0 }, edge);
        self.rect(Rect { x: rect.x, y: rect.y, w: 1.0, h: rect.h }, edge);
        self.rect(Rect { x: rect.x + rect.w - 1.0, y: rect.y, w: 1.0, h: rect.h }, edge);
        let scale = 1.65;
        let text_w = text_width(label, scale);
        let text_h = 7.0 * scale;
        let tx = rect.x + ((rect.w - text_w) * 0.5).max(3.0);
        let ty = rect.y + (rect.h - text_h) * 0.5;
        self.text(tx, ty, label, scale, [0.92, 0.95, 0.98, 1.0]);
    }

    /// Fold arrow: points right if collapsed and down if expanded.
    fn foldout(&mut self, x: f32, y: f32, open: bool, color: [f32; 4]) {
        let k = 1.5;
        for i in 0..4 {
            let f = i as f32;
            if open {
                self.rect(Rect { x: x + f * k, y: y + f * k, w: (7.0 - 2.0 * f) * k, h: k }, color);
            } else {
                self.rect(Rect { x: x + f * k, y: y + f * k, w: k, h: (7.0 - 2.0 * f) * k }, color);
            }
        }
    }

    fn outline(&mut self, rect: Rect, color: [f32; 4]) {
        self.rect(Rect { x: rect.x, y: rect.y, w: rect.w, h: 1.0 }, color);
        self.rect(Rect { x: rect.x, y: rect.y + rect.h - 1.0, w: rect.w, h: 1.0 }, color);
        self.rect(Rect { x: rect.x, y: rect.y, w: 1.0, h: rect.h }, color);
        self.rect(Rect { x: rect.x + rect.w - 1.0, y: rect.y, w: 1.0, h: rect.h }, color);
    }

    fn section(&mut self, x: f32, y: f32, label: &str) {
        self.text(x, y, label, 1.75, [0.34, 0.82, 0.88, 1.0]);
    }
}

/// 5x7 bitmap font: enough for the panel and doesn't require loading fonts.
fn glyph(c: char) -> [u8; 7] {
    match c {
        'A' => [0b01110, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'B' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10001, 0b10001, 0b11110],
        'C' => [0b01111, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b01111],
        'D' => [0b11110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b11110],
        'E' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b11111],
        'F' => [0b11111, 0b10000, 0b10000, 0b11110, 0b10000, 0b10000, 0b10000],
        'G' => [0b01111, 0b10000, 0b10000, 0b10111, 0b10001, 0b10001, 0b01111],
        'H' => [0b10001, 0b10001, 0b10001, 0b11111, 0b10001, 0b10001, 0b10001],
        'I' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b11111],
        'J' => [0b00111, 0b00010, 0b00010, 0b00010, 0b10010, 0b10010, 0b01100],
        'K' => [0b10001, 0b10010, 0b10100, 0b11000, 0b10100, 0b10010, 0b10001],
        'L' => [0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b10000, 0b11111],
        'M' => [0b10001, 0b11011, 0b10101, 0b10101, 0b10001, 0b10001, 0b10001],
        'N' => [0b10001, 0b11001, 0b10101, 0b10011, 0b10001, 0b10001, 0b10001],
        'O' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'P' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10000, 0b10000, 0b10000],
        'Q' => [0b01110, 0b10001, 0b10001, 0b10001, 0b10101, 0b10010, 0b01101],
        'R' => [0b11110, 0b10001, 0b10001, 0b11110, 0b10100, 0b10010, 0b10001],
        'S' => [0b01111, 0b10000, 0b10000, 0b01110, 0b00001, 0b00001, 0b11110],
        'T' => [0b11111, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0b00100],
        'U' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01110],
        'V' => [0b10001, 0b10001, 0b10001, 0b10001, 0b10001, 0b01010, 0b00100],
        'W' => [0b10001, 0b10001, 0b10001, 0b10101, 0b10101, 0b10101, 0b01010],
        'X' => [0b10001, 0b10001, 0b01010, 0b00100, 0b01010, 0b10001, 0b10001],
        'Y' => [0b10001, 0b10001, 0b01010, 0b00100, 0b00100, 0b00100, 0b00100],
        'Z' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b10000, 0b11111],
        '0' => [0b01110, 0b10001, 0b10011, 0b10101, 0b11001, 0b10001, 0b01110],
        '1' => [0b00100, 0b01100, 0b00100, 0b00100, 0b00100, 0b00100, 0b01110],
        '2' => [0b01110, 0b10001, 0b00001, 0b00010, 0b00100, 0b01000, 0b11111],
        '3' => [0b11110, 0b00001, 0b00001, 0b01110, 0b00001, 0b00001, 0b11110],
        '4' => [0b00010, 0b00110, 0b01010, 0b10010, 0b11111, 0b00010, 0b00010],
        '5' => [0b11111, 0b10000, 0b10000, 0b11110, 0b00001, 0b00001, 0b11110],
        '6' => [0b01110, 0b10000, 0b10000, 0b11110, 0b10001, 0b10001, 0b01110],
        '7' => [0b11111, 0b00001, 0b00010, 0b00100, 0b01000, 0b01000, 0b01000],
        '8' => [0b01110, 0b10001, 0b10001, 0b01110, 0b10001, 0b10001, 0b01110],
        '9' => [0b01110, 0b10001, 0b10001, 0b01111, 0b00001, 0b00001, 0b01110],
        ':' => [0, 0b00100, 0b00100, 0, 0b00100, 0b00100, 0],
        '.' => [0, 0, 0, 0, 0, 0b00110, 0b00110],
        '%' => [0b11001, 0b11010, 0b00100, 0b01000, 0b10110, 0b00110, 0b00000],
        '-' => [0, 0, 0, 0b11111, 0, 0, 0],
        '/' => [0b00001, 0b00010, 0b00010, 0b00100, 0b01000, 0b01000, 0b10000],
        '+' => [0, 0b00100, 0b00100, 0b11111, 0b00100, 0b00100, 0],
        '[' => [0b01110, 0b01000, 0b01000, 0b01000, 0b01000, 0b01000, 0b01110],
        ']' => [0b01110, 0b00010, 0b00010, 0b00010, 0b00010, 0b00010, 0b01110],
        '(' => [0b00010, 0b00100, 0b01000, 0b01000, 0b01000, 0b00100, 0b00010],
        ')' => [0b01000, 0b00100, 0b00010, 0b00010, 0b00010, 0b00100, 0b01000],
        ',' => [0, 0, 0, 0, 0b00110, 0b00100, 0b01000],
        '_' => [0, 0, 0, 0, 0, 0, 0b11111],
        '=' => [0, 0, 0b11111, 0, 0b11111, 0, 0],
        '>' => [0b01000, 0b00100, 0b00010, 0b00001, 0b00010, 0b00100, 0b01000],
        '<' => [0b00010, 0b00100, 0b01000, 0b10000, 0b01000, 0b00100, 0b00010],
        '*' => [0, 0b10101, 0b01110, 0b11111, 0b01110, 0b10101, 0],
        '!' => [0b00100, 0b00100, 0b00100, 0b00100, 0b00100, 0, 0b00100],
        '?' => [0b01110, 0b10001, 0b00001, 0b00110, 0b00100, 0, 0b00100],
        ' ' => [0; 7],
        _ => [0b11111, 0b10001, 0b00110, 0b00100, 0b00100, 0, 0b00100],
    }
}

/// A row of the settings panel. It is the ONLY description of each control: the drawing and the
/// click detection come from here, so they can never get out of sync.
enum PanelRow {
    Section(&'static str),
    Toggle {
        label: &'static str,
        on: bool,
        texts: (&'static str, &'static str),
        action: SettingsAction,
    },
    Choice {
        label: &'static str,
        options: &'static [&'static str],
        selected: usize,
        make: fn(usize) -> SettingsAction,
    },
    Stepper {
        label: String,
        minus_label: &'static str,
        plus_label: &'static str,
        minus: SettingsAction,
        plus: SettingsAction,
    },
}

/// Rows of each tab, in top-to-bottom order.
fn panel_rows(tab: usize, v: &SettingsValues) -> Vec<PanelRow> {
    let toggle = |label: &'static str, on: bool, texts: (&'static str, &'static str), action: SettingsAction| {
        PanelRow::Toggle { label, on, texts, action }
    };
    let stepper = |label: String, minus: SettingsAction, plus: SettingsAction| PanelRow::Stepper {
        label,
        minus_label: "-",
        plus_label: "+",
        minus,
        plus,
    };
    match tab {
        0 => vec![
            PanelRow::Section("SHADOWS"),
            toggle("DYNAMIC SHADOWS", v.shadows_enabled, ("ON", "OFF"), SettingsAction::ToggleShadows),
            PanelRow::Choice {
                label: "RESOLUTION",
                options: &["512", "1024", "2048"],
                selected: v.shadow_quality,
                make: SettingsAction::ShadowQuality,
            },
            PanelRow::Choice {
                label: "BIAS",
                options: &["LOW", "MEDIUM", "HIGH"],
                selected: v.shadow_bias,
                make: SettingsAction::ShadowBias,
            },
            PanelRow::Section("SUN AND GROUND"),
            PanelRow::Choice {
                label: "SUN INTENSITY",
                options: &["0.5X", "1X", "1.5X", "2X"],
                selected: v.sun_intensity,
                make: SettingsAction::SunIntensity,
            },
            PanelRow::Stepper {
                label: "ROTATE LIGHT".to_string(),
                minus_label: "-15",
                plus_label: "+15",
                minus: SettingsAction::RotateSun(-1),
                plus: SettingsAction::RotateSun(1),
            },
            toggle("GROUND + GRID", v.ground_enabled, ("VISIBLE", "HIDDEN"), SettingsAction::ToggleGround),
            PanelRow::Section("FOG"),
            toggle("ATMOSPHERIC FOG", v.fog_enabled, ("ON", "OFF"), SettingsAction::ToggleFog),
            stepper(
                format!("DENSITY  {:.4}", FOG_DENSITY_LABELS[v.fog_density.min(5)]),
                SettingsAction::FogDensity(0),
                SettingsAction::FogDensity(1),
            ),
            stepper(
                format!("HEIGHT FALLOFF  {:.2}", FOG_HEIGHT_LABELS[v.fog_height.min(5)]),
                SettingsAction::FogHeight(0),
                SettingsAction::FogHeight(1),
            ),
        ],
        1 => vec![
            PanelRow::Section("IMAGE"),
            PanelRow::Choice {
                label: "INTERNAL SCALE",
                options: &["100%", "75%", "50%"],
                selected: v.render_scale,
                make: SettingsAction::RenderScale,
            },
            PanelRow::Choice {
                label: "TONEMAPPING",
                options: &["ACES", "KHRONOS", "NONE"],
                selected: v.tone_mode as usize,
                make: |i| SettingsAction::ToneMap(i as u32),
            },
            toggle(
                "AUTO EXPOSURE",
                v.auto_exposure,
                ("ON", "MANUAL"),
                SettingsAction::ToggleAutoExposure,
            ),
            stepper(
                format!("EXPOSURE KEY  {:.2}", EXPOSURE_KEYS[v.exposure_key.min(4)]),
                SettingsAction::ExposureKey(0),
                SettingsAction::ExposureKey(1),
            ),
            stepper(
                format!("EXPOSURE STRENGTH  {:.2}", EXPOSURE_STRENGTHS[v.exposure_strength.min(4)]),
                SettingsAction::ExposureStrength(0),
                SettingsAction::ExposureStrength(1),
            ),
            toggle("SUN RAYS", v.rays_enabled, ("ON", "OFF"), SettingsAction::ToggleRays),
            stepper(
                format!("RAYS INTENSITY  {:.2}", RAYS_INTENSITIES[v.rays_intensity.min(5)]),
                SettingsAction::RaysIntensity(0),
                SettingsAction::RaysIntensity(1),
            ),
            toggle("FXAA", v.fxaa_enabled, ("ON", "OFF"), SettingsAction::ToggleFxaa),
            toggle("VERTICAL SYNC", v.vsync, ("ON", "OFF"), SettingsAction::ToggleVsync),
            PanelRow::Section("POST-PROCESSING"),
            toggle("BLOOM", v.bloom_enabled, ("ON", "OFF"), SettingsAction::ToggleBloom),
            stepper(
                format!("BLOOM INTENSITY  {:.3}", BLOOM_LABELS[v.bloom_intensity.min(5)]),
                SettingsAction::BloomIntensity(0),
                SettingsAction::BloomIntensity(1),
            ),
            toggle("VIGNETTE", v.vignette_enabled, ("ON", "OFF"), SettingsAction::ToggleVignette),
            stepper(
                format!("VIGNETTE INTENSITY  {:.2}", VIGNETTE_LABELS[v.vignette_strength.min(5)]),
                SettingsAction::VignetteStrength(0),
                SettingsAction::VignetteStrength(1),
            ),
        ],
        _ => vec![
            PanelRow::Section("AMBIENT OCCLUSION (SSAO)"),
            toggle("SSAO", v.ssao_enabled, ("ON", "OFF"), SettingsAction::ToggleSsao),
            stepper(
                format!("INTENSITY  {}", ["0.35", "0.60", "0.85", "1.10", "1.35", "1.60"][v.ssao_strength.min(5)]),
                SettingsAction::SsaoStrength(0),
                SettingsAction::SsaoStrength(1),
            ),
            stepper(
                format!("RADIO  {}", ["1.0", "1.5", "2.0", "2.75", "3.5", "4.5"][v.ssao_radius.min(5)]),
                SettingsAction::SsaoRadius(0),
                SettingsAction::SsaoRadius(1),
            ),
            PanelRow::Choice {
                label: "SSAO QUALITY",
                options: &["LOW", "MEDIUM", "HIGH"],
                selected: v.ssao_quality,
                make: SettingsAction::SsaoQuality,
            },
            PanelRow::Section("SCREEN-SPACE REFLECTIONS (SSR)"),
            toggle("SSR REFLECTIONS", v.ssr_enabled, ("ON", "OFF"), SettingsAction::ToggleSsr),
            PanelRow::Choice {
                label: "SSR QUALITY",
                options: &["LOW", "MEDIUM", "HIGH"],
                selected: v.ssr_quality,
                make: SettingsAction::SsrQuality,
            },
            PanelRow::Section("LOD E INSTANCING"),
            toggle("AUTO LOD", v.lod_enabled, ("ON", "OFF"), SettingsAction::ToggleLod),
            toggle("DENSITY LOD", v.lod_density_enabled, ("ON", "OFF"), SettingsAction::ToggleLodDensity),
            stepper(
                format!("LOD DISTANCE  x{:.2}", LOD_DISTANCE_SCALES[v.lod_distance.min(LOD_DISTANCE_SCALES.len() - 1)]),
                SettingsAction::LodDistance(0),
                SettingsAction::LodDistance(1),
            ),
            toggle("GPU INSTANCING", v.instancing_enabled, ("ON", "OFF"), SettingsAction::ToggleInstancing),
        ],
    }
}

/// Lays out the rows top to bottom. Returns each row with its Y relative to the panel and the total height.
fn layout_panel_rows(rows: Vec<PanelRow>) -> (Vec<(f32, PanelRow)>, f32) {
    let mut y = CONTENT_TOP;
    let mut placed = Vec::with_capacity(rows.len());
    for (i, row) in rows.into_iter().enumerate() {
        let is_section = matches!(row, PanelRow::Section(_));
        if is_section {
            if i > 0 {
                y += SECTION_GAP;
            }
            placed.push((y, row));
            y += SECTION_H;
        } else {
            placed.push((y, row));
            y += ROW_H;
        }
    }
    (placed, y + FOOTER_H)
}

/// Clickable rectangles of a row (`x`, `y` = top-left corner of the panel and of the row).
fn row_rects(row: &PanelRow, x: f32, y: f32) -> Vec<Rect> {
    let right = x + PANEL_W - 16.0;
    match row {
        PanelRow::Section(_) => Vec::new(),
        PanelRow::Toggle { .. } => vec![Rect { x: right - 112.0, y, w: 112.0, h: CTRL_H }],
        PanelRow::Choice { options, .. } => {
            let n = options.len();
            let w = if n >= 4 { 60.0 } else { 80.0 };
            let total = n as f32 * w + n.saturating_sub(1) as f32 * 6.0;
            (0..n)
                .map(|i| Rect { x: right - total + i as f32 * (w + 6.0), y, w, h: CTRL_H })
                .collect()
        }
        PanelRow::Stepper { .. } => vec![
            Rect { x: right - 112.0, y, w: 52.0, h: CTRL_H },
            Rect { x: right - 52.0, y, w: 52.0, h: CTRL_H },
        ],
    }
}

/// Rectangles of the tabs.
fn tab_rects(x: f32, y: f32) -> [Rect; TAB_COUNT] {
    let gap = 6.0;
    let w = (PANEL_W - 32.0 - gap * (TAB_COUNT as f32 - 1.0)) / TAB_COUNT as f32;
    std::array::from_fn(|i| Rect {
        x: x + 16.0 + i as f32 * (w + gap),
        y: y + TAB_BAR_Y,
        w,
        h: TAB_H,
    })
}

pub struct SettingsOverlay {
    pub open: bool,
    cursor: Vec2,
    pipeline: wgpu::RenderPipeline,
    font_gpu: crate::font::FontGpu,
    vertex_buffer: wgpu::Buffer,
    vertex_capacity: usize,
    vertex_count: u32,
    last_values: Option<SettingsValues>,
    last_size: (u32, u32),
    pub create_menu_open: bool,
    create_menu_pos: Vec2,
    last_menu_state: Option<(bool, [i32; 2])>,
    panel_scale: f32,
    /// Active tab of the settings panel and the one that was drawn last.
    tab: usize,
    last_tab: usize,
    /// Panel height for the active tab (recalculated on every draw).
    panel_h: f32,
    hierarchy_scroll: usize,
    hierarchy_count: usize,
    hierarchy_rows: Vec<HierEntry>,
    /// Parent of each object in the last draw (to validate drop targets).
    hierarchy_parents: Vec<Option<usize>>,
    /// Objects with the branch collapsed (by scene index).
    collapsed: HashSet<usize>,
    last_scene_count: usize,
    drag_source: Option<usize>,
    drag_origin: Vec2,
    dragging: bool,
    last_hierarchy_signature: u64,
    last_hierarchy_scroll: usize,
    last_selected: Option<usize>,
    last_open: bool,
    rename_target: Option<usize>,
    rename_buffer: String,
    menu_open_idx: Option<usize>,
    bar_hover: Option<usize>,
    menu_hover_row: Option<usize>,
    shortcuts_open: bool,
    ui_press: bool,
    last_bar_state: Option<(Option<usize>, Option<usize>, Option<usize>, bool)>,
    /// Ctrl and Shift state (`main` updates them before each event).
    pub ctrl_down: bool,
    pub shift_down: bool,
    /// Reference row for selecting ranges with Shift+click.
    anchor: Option<usize>,
    /// Last click on a row (to detect the double click).
    last_row_click: Option<(Instant, usize)>,
    last_selection_sig: u64,
    /// Copy of the current selection (to drag several objects at once).
    selection_snapshot: HashSet<usize>,
    /// Row pressed inside a multi-selection: if there is no drag, on release only it remains.
    pending_collapse: Option<usize>,
}

impl SettingsOverlay {
    pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("settings overlay shader"),
            source: wgpu::ShaderSource::Wgsl(crate::font::UI_SHADER.into()),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("settings overlay pipeline"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[UiVertex::layout()],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        let font_gpu = crate::font::FontGpu::new(device, &pipeline.get_bind_group_layout(0));
        let vertex_capacity = 8192;
        let vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("settings overlay vertices"),
            size: (vertex_capacity * std::mem::size_of::<UiVertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        });
        Self {
            open: false,
            cursor: Vec2::ZERO,
            pipeline,
            font_gpu,
            vertex_buffer,
            vertex_capacity,
            vertex_count: 0,
            last_values: None,
            last_size: (0, 0),
            create_menu_open: false,
            create_menu_pos: Vec2::ZERO,
            last_menu_state: None,
            panel_scale: 1.0,
            tab: 0,
            last_tab: usize::MAX,
            panel_h: PANEL_H_DEFAULT,
            hierarchy_scroll: 0,
            hierarchy_count: 0,
            hierarchy_rows: Vec::new(),
            hierarchy_parents: Vec::new(),
            collapsed: HashSet::new(),
            last_scene_count: 0,
            drag_source: None,
            drag_origin: Vec2::ZERO,
            dragging: false,
            last_hierarchy_signature: u64::MAX,
            last_hierarchy_scroll: usize::MAX,
            last_selected: None,
            last_open: false,
            rename_target: None,
            rename_buffer: String::new(),
            menu_open_idx: None,
            bar_hover: None,
            menu_hover_row: None,
            shortcuts_open: false,
            ui_press: false,
            last_bar_state: None,
            ctrl_down: false,
            shift_down: false,
            anchor: None,
            last_row_click: None,
            last_selection_sig: u64::MAX,
            selection_snapshot: HashSet::new(),
            pending_collapse: None,
        }
    }

    pub fn prepare(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        values: SettingsValues,
        scenes: &[Scene],
        selected: Option<usize>,
        selection: &HashSet<usize>,
    ) {
        if width == 0 || height == 0 {
            self.vertex_count = 0;
            self.last_values = None;
            self.last_menu_state = None;
            return;
        }
        let menu_x = self.create_menu_pos.x
            .clamp(4.0, (width as f32 - MENU_W - 4.0).max(4.0));
        let menu_y = self.create_menu_pos.y
            .clamp(4.0, (height as f32 - MENU_H - 4.0).max(4.0));
        self.create_menu_pos = Vec2::new(menu_x, menu_y);
        let menu_state = (self.create_menu_open, [menu_x as i32, menu_y as i32]);
        // Signature without assignments or clones: the panel must not create Strings every frame.
        let mut hierarchy_hasher = FastHasher::new();
        scenes.len().hash(&mut hierarchy_hasher);
        for scene in scenes {
            scene.name.hash(&mut hierarchy_hasher);
            scene.visible.hash(&mut hierarchy_hasher);
            scene.is_ground.hash(&mut hierarchy_hasher);
            scene.parent.hash(&mut hierarchy_hasher);
            let type_tag = match &scene.source {
                SceneSource::Ground => 0_u8,
                SceneSource::Gltf(_) => 1,
                SceneSource::Sphere => 2,
                SceneSource::Empty => 8,
                SceneSource::Primitive(kind) => 3_u8 + match kind {
                    crate::model::PrimitiveKind::Plane => 0_u8,
                    crate::model::PrimitiveKind::Cube => 1_u8,
                    crate::model::PrimitiveKind::Sphere => 2_u8,
                    crate::model::PrimitiveKind::Cylinder => 3_u8,
                    crate::model::PrimitiveKind::Cone => 4_u8,
                },
            };
            type_tag.hash(&mut hierarchy_hasher);
        }
        let hierarchy_signature = hierarchy_hasher.finish();
        // Multi-selection signature (independent of the order of the elements).
        let selection_sig = selection
            .iter()
            .fold(selection.len() as u64, |acc, &i| acc ^ (i as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        if self.last_selection_sig != selection_sig {
            self.selection_snapshot = selection.clone();
        }
        if self.vertex_count > 0
            && self.last_values == Some(values)
            && self.last_size == (width, height)
            && self.last_menu_state == Some(menu_state)
            && self.last_hierarchy_signature == hierarchy_signature
            && self.last_hierarchy_scroll == self.hierarchy_scroll
            && self.last_selected == selected
            && self.last_selection_sig == selection_sig
            && self.last_open == self.open
            && self.last_tab == self.tab
            && self.last_bar_state == Some((self.menu_open_idx, self.bar_hover, self.menu_hover_row, self.shortcuts_open))
            && self.rename_target.is_none()
        {
            return;
        }

        // When deleting objects the indices shift: the saved collapsed states are discarded.
        if scenes.len() < self.last_scene_count {
            self.collapsed.clear();
        }
        self.last_scene_count = scenes.len();
        // When selecting an object (e.g. from the viewport) its ancestors are expanded.
        if self.last_selected != selected {
            if let Some(mut current) = selected {
                let mut steps = 0;
                while let Some(parent) = scenes.get(current).and_then(|scene| scene.parent) {
                    self.collapsed.remove(&parent);
                    current = parent;
                    steps += 1;
                    if steps > scenes.len() { break; }
                }
            }
        }

        let mut painter = Painter::new(width, height);
        let (placed_rows, panel_h) = layout_panel_rows(panel_rows(self.tab, &values));
        self.panel_h = panel_h;
        self.panel_scale = if self.open {
            ((height as f32 - PANEL_Y - 8.0) / panel_h)
                .min((width as f32 - PANEL_X - 8.0) / PANEL_W)
                .clamp(0.60, 1.0)
        } else {
            1.0
        };
        if self.open {
            painter.set_transform(self.panel_scale, Vec2::new(PANEL_X, PANEL_Y));
            let x = PANEL_X;
            let y = PANEL_Y;
            let label_color = [0.80, 0.85, 0.90, 1.0];
            let sub_label_color = [0.70, 0.78, 0.86, 1.0];
            painter.rect(Rect { x, y, w: PANEL_W, h: panel_h }, [0.035, 0.047, 0.065, 0.97]);
            painter.rect(Rect { x, y, w: PANEL_W, h: 2.0 }, [0.22, 0.66, 0.72, 1.0]);
            painter.rect(Rect { x, y, w: PANEL_W, h: 42.0 }, [0.065, 0.085, 0.115, 0.99]);
            painter.text(x + 16.0, y + 13.0, "GRAPHICS SETTINGS", 2.0, [0.94, 0.97, 1.0, 1.0]);

            // Tabs.
            for (i, rect) in tab_rects(x, y).iter().enumerate() {
                painter.button(*rect, TAB_LABELS[i], self.tab == i);
            }
            painter.line(x + 16.0, y + CONTENT_TOP - 12.0, PANEL_W - 32.0, [0.20, 0.25, 0.30, 1.0]);

            // Rows of the active tab.
            for (row_y, row) in placed_rows.iter() {
                let ry = y + *row_y;
                let rects = row_rects(row, x, ry);
                match row {
                    PanelRow::Section(title) => {
                        if *row_y > CONTENT_TOP {
                            painter.line(x + 16.0, ry - 8.0, PANEL_W - 32.0, [0.20, 0.25, 0.30, 1.0]);
                        }
                        painter.section(x + 16.0, ry, title);
                    }
                    PanelRow::Toggle { label, on, texts, .. } => {
                        painter.text(x + 16.0, ry + (CTRL_H - 7.0 * 1.5) * 0.5, label, 1.5, label_color);
                        painter.button(rects[0], if *on { texts.0 } else { texts.1 }, *on);
                    }
                    PanelRow::Choice { label, options, selected, .. } => {
                        let max_w = rects[0].x - (x + 16.0) - 10.0;
                        let text = fit_text(label, 1.5, max_w);
                        painter.text(x + 16.0, ry + (CTRL_H - 7.0 * 1.5) * 0.5, &text, 1.5, label_color);
                        for (i, rect) in rects.iter().enumerate() {
                            painter.button(*rect, options[i], *selected == i);
                        }
                    }
                    PanelRow::Stepper { label, minus_label, plus_label, .. } => {
                        let max_w = rects[0].x - (x + 16.0) - 10.0;
                        let text = fit_text(label, 1.4, max_w);
                        painter.text(x + 16.0, ry + (CTRL_H - 7.0 * 1.4) * 0.5, &text, 1.4, sub_label_color);
                        painter.button(rects[0], minus_label, false);
                        painter.button(rects[1], plus_label, false);
                    }
                }
            }
            painter.text(x + 16.0, y + panel_h - 26.0, "F1: CLOSE SETTINGS", 1.05, [0.62, 0.72, 0.80, 1.0]);
        }

        painter.set_transform(1.0, Vec2::ZERO);
        // Docked hierarchy panel: engine-editor style (Outliner), always visible.
        let hx = (width as f32 - 278.0).max(8.0);
        let hy = HIER_Y;
        let hw = 270.0_f32.min((width as f32 - 16.0).max(180.0));
        let hh = (height as f32 - HIER_Y - 20.0).max(150.0).min(560.0);
        painter.rect(Rect { x: hx, y: hy, w: hw, h: hh }, [0.035, 0.047, 0.065, 0.96]);
        painter.rect(Rect { x: hx, y: hy, w: hw, h: 2.0 }, [0.20, 0.62, 0.69, 1.0]);
        painter.rect(Rect { x: hx, y: hy, w: hw, h: 36.0 }, [0.065, 0.085, 0.115, 0.99]);
        painter.text(hx + 12.0, hy + 12.0, "HIERARCHY", 1.8, [0.94, 0.97, 1.0, 1.0]);
        painter.text(hx + hw - 69.0, hy + 13.0, &format!("{:02}", scenes.len()), 1.35, [0.48, 0.82, 0.86, 1.0]);
        painter.button(
            Rect { x: hx + hw - 31.0, y: hy + 7.0, w: 22.0, h: 22.0 },
            "+",
            false,
        );
        let row_h = 25.0;
        let list_top = hy + 72.0;
        let visible_rows = ((hh - 112.0) / row_h).floor().max(1.0) as usize;
        let entries = hierarchy_entries(scenes, &self.collapsed);
        self.hierarchy_rows = entries.clone();
        self.hierarchy_parents = scenes.iter().map(|scene| scene.parent).collect();
        self.hierarchy_count = entries.len();
        self.hierarchy_scroll = self.hierarchy_scroll.min(entries.len().saturating_sub(visible_rows));
        let drop_target = self.drop_target();

        // Bar "SCENE ROOT": it is also a drop zone to take an object out of its parent.
        let root_bar = Rect { x: hx + 8.0, y: hy + 43.0, w: hw - 16.0, h: 25.0 };
        painter.rect(root_bar, if drop_target == DropTarget::Root { [0.12, 0.36, 0.43, 0.98] } else { [0.075, 0.095, 0.13, 0.98] });
        if drop_target == DropTarget::Root {
            painter.outline(root_bar, [0.35, 0.86, 0.92, 1.0]);
        }
        painter.text(hx + 17.0, hy + 52.0, "SCENE ROOT", 1.55, [0.66, 0.76, 0.84, 1.0]);

        for visible_index in 0..visible_rows {
            let entry_index = self.hierarchy_scroll + visible_index;
            let Some(&entry) = entries.get(entry_index) else { break; };
            let (index, depth) = (entry.index, entry.depth);
            let Some(scene) = scenes.get(index) else { continue; };
            let y = list_top + visible_index as f32 * row_h;
            let selected_row = selection.contains(&index) || selected == Some(index);
            // With several selected, the primary one (the gizmo's) is highlighted more.
            let primary_row = selected == Some(index) || selection.len() <= 1;
            let row_rect = Rect { x: hx + 5.0, y, w: hw - 10.0, h: row_h - 1.0 };
            if selected_row {
                painter.rect(row_rect, if primary_row { [0.10, 0.28, 0.34, 0.98] } else { [0.075, 0.19, 0.25, 0.98] });
                painter.rect(Rect { x: hx + 5.0, y, w: 2.0, h: row_h - 1.0 }, [0.25, 0.78, 0.84, 1.0]);
            } else if visible_index % 2 == 1 {
                painter.rect(row_rect, [0.047, 0.060, 0.080, 0.70]);
            }
            // Row onto which it will be dropped: highlighted entirely (it will be the parent).
            if drop_target == DropTarget::OnRow(index) {
                painter.rect(row_rect, [0.18, 0.52, 0.62, 0.55]);
                painter.outline(row_rect, [0.35, 0.86, 0.92, 1.0]);
            }
            let (icon, icon_color) = match &scene.source {
                SceneSource::Ground => ("G", [0.22, 0.35, 0.43, 1.0]),
                SceneSource::Gltf(_) => ("M", [0.20, 0.40, 0.62, 1.0]),
                SceneSource::Sphere => ("S", [0.18, 0.48, 0.67, 1.0]),
                SceneSource::Empty => ("E", [0.62, 0.64, 0.70, 1.0]),
                SceneSource::Primitive(crate::model::PrimitiveKind::Plane) => ("P", [0.27, 0.48, 0.45, 1.0]),
                SceneSource::Primitive(crate::model::PrimitiveKind::Cube) => ("C", [0.66, 0.34, 0.22, 1.0]),
                SceneSource::Primitive(crate::model::PrimitiveKind::Sphere) => ("S", [0.18, 0.48, 0.67, 1.0]),
                SceneSource::Primitive(crate::model::PrimitiveKind::Cylinder) => ("Y", [0.24, 0.52, 0.35, 1.0]),
                SceneSource::Primitive(crate::model::PrimitiveKind::Cone) => ("N", [0.62, 0.48, 0.20, 1.0]),
            };
            let indent = (depth.min(HIER_MAX_DEPTH) as f32) * HIER_INDENT;
            // Fold arrow (only if it has children).
            if entry.has_children {
                painter.foldout(hx + 11.0 + indent, y + 7.0, !entry.collapsed, [0.62, 0.74, 0.82, 1.0]);
            }
            painter.rect(Rect { x: hx + 27.0 + indent, y: y + 5.0, w: 16.0, h: 15.0 }, icon_color);
            painter.text(hx + 32.0 + indent, y + 9.0, icon, 1.25, [0.80, 0.88, 0.94, 1.0]);
            let display_name = if self.rename_target == Some(index) {
                self.rename_buffer.as_str()
            } else {
                scene.name.as_str()
            };
            let max_w = (hw - 60.0 - (50.0 + indent)).max(24.0);
            let label = fit_text(display_name, 1.18, max_w);
            painter.text(hx + 50.0 + indent, y + 9.0, &label, 1.18,
                if scene.visible { [0.82, 0.87, 0.92, 1.0] } else { [0.40, 0.46, 0.53, 1.0] });
            painter.button(
                Rect { x: hx + hw - 43.0, y: y + 3.0, w: 34.0, h: 19.0 },
                if scene.visible { "ON" } else { "OFF" },
                scene.visible,
            );
            // The row being dragged is dimmed.
            if self.dragging && self.drag_source == Some(index) {
                painter.rect(row_rect, [0.02, 0.03, 0.04, 0.55]);
            }
        }
        painter.text(hx + 12.0, hy + hh - 57.0, "DRAG ONTO OBJECT: MAKE CHILD", 0.95, [0.54, 0.65, 0.73, 1.0]);
        painter.text(hx + 12.0, hy + hh - 42.0, "DRAG TO SCENE ROOT: UNPARENT", 0.95, [0.54, 0.65, 0.73, 1.0]);
        painter.line(hx + 9.0, hy + hh - 29.0, hw - 18.0, [0.20, 0.25, 0.30, 1.0]);
        painter.text(hx + 12.0, hy + hh - 19.0, "F2 RENAME  DEL REMOVE", 1.0, [0.54, 0.65, 0.73, 1.0]);

        // Label that follows the cursor while a row is dragged.
        if self.dragging {
            if let Some(source) = self.drag_source.and_then(|i| scenes.get(i)) {
                let label = fit_text(&source.name, 1.18, 220.0);
                let gw = text_width(&label, 1.18) + 18.0;
                let gx = (self.cursor.x + 14.0).min(width as f32 - gw - 4.0).max(4.0);
                let gy = (self.cursor.y + 10.0).min(height as f32 - 26.0).max(4.0);
                let ghost = Rect { x: gx, y: gy, w: gw, h: 21.0 };
                painter.rect(ghost, [0.10, 0.28, 0.34, 0.94]);
                painter.outline(ghost, [0.35, 0.86, 0.92, 1.0]);
                painter.text(gx + 9.0, gy + 6.0, &label, 1.18, [0.92, 0.96, 0.98, 1.0]);
            }
        }

        if self.create_menu_open {
            let x = self.create_menu_pos.x;
            let y = self.create_menu_pos.y;
            painter.rect(Rect { x, y, w: MENU_W, h: MENU_H }, [0.035, 0.047, 0.065, 0.98]);
            painter.rect(Rect { x, y, w: MENU_W, h: 2.0 }, [0.95, 0.47, 0.12, 1.0]);
            painter.rect(Rect { x, y, w: MENU_W, h: 34.0 }, [0.065, 0.085, 0.115, 0.99]);
            painter.text(x + 12.0, y + 10.0, "CREATE / HIERARCHY", 1.55, [0.96, 0.97, 1.0, 1.0]);
            for (i, label) in ["EMPTY GROUP", "PLANE", "CUBE", "SPHERE", "CYLINDER", "CONE"].iter().enumerate() {
                painter.button(
                    Rect { x: x + 8.0, y: y + 39.0 + i as f32 * MENU_ROW_H, w: MENU_W - 16.0, h: 25.0 },
                    label,
                    false,
                );
            }
        }

        // --- Top menu bar ---
        let wf = width as f32;
        let hf = height as f32;
        painter.rect(Rect { x: 0.0, y: 0.0, w: wf, h: MENU_BAR_H }, [0.040, 0.052, 0.072, 0.99]);
        painter.rect(Rect { x: 0.0, y: MENU_BAR_H - 1.0, w: wf, h: 1.0 }, [0.20, 0.25, 0.30, 1.0]);
        for (i, rect) in bar_menu_rects().iter().enumerate() {
            if self.menu_open_idx == Some(i) {
                painter.rect(*rect, [0.10, 0.30, 0.36, 0.98]);
            } else if self.bar_hover == Some(i) {
                painter.rect(*rect, [0.09, 0.12, 0.16, 0.98]);
            }
            painter.text(rect.x + 12.0, rect.y + (rect.h - 7.0 * 1.6) * 0.5, MENU_TITLES[i], 1.6, [0.90, 0.94, 0.98, 1.0]);
        }
        for (i, rect) in bar_mode_rects(wf).iter().enumerate() {
            painter.button(*rect, MODE_LABELS[i], values.edit_mode as usize == i);
        }

        // --- Open menu dropdown ---
        if let Some(menu) = self.menu_open_idx {
            let rect = self.dropdown_rect(menu);
            painter.rect(Rect { x: rect.x + 3.0, y: rect.y + 3.0, w: rect.w, h: rect.h }, [0.0, 0.0, 0.0, 0.35]);
            painter.rect(rect, [0.035, 0.047, 0.065, 0.99]);
            painter.outline(rect, [0.25, 0.30, 0.36, 1.0]);
            painter.rect(Rect { x: rect.x, y: rect.y, w: rect.w, h: 2.0 }, [0.22, 0.66, 0.72, 1.0]);
            let mut y = rect.y + 4.0;
            for (row, entry) in MENU_ENTRIES[menu].iter().enumerate() {
                let h = entry_height(entry);
                if entry.0 == "-" {
                    painter.line(rect.x + 8.0, y + 4.0, rect.w - 16.0, [0.20, 0.25, 0.30, 1.0]);
                } else {
                    if self.menu_hover_row == Some(row) {
                        painter.rect(Rect { x: rect.x + 3.0, y, w: rect.w - 6.0, h: h - 1.0 }, [0.10, 0.28, 0.34, 0.98]);
                    }
                    let checked = match entry.2 {
                        17 => self.open,
                        18 => values.edit_mode == 0,
                        19 => values.edit_mode == 1,
                        20 => values.edit_mode == 2,
                        23 => values.vsync,
                        25 => values.lod_enabled,
                        26 => values.stats_enabled,
                        28 => values.bloom_enabled,
                        29 => values.fog_enabled,
                        30 => values.vignette_enabled,
                        31 => values.ssao_enabled,
                        32 => values.ssr_enabled,
                        _ => false,
                    };
                    if checked {
                        painter.rect(Rect { x: rect.x + 9.0, y: y + h * 0.5 - 3.0, w: 6.0, h: 6.0 }, [0.34, 0.82, 0.88, 1.0]);
                    }
                    painter.text(rect.x + 22.0, y + (h - 7.0 * 1.5) * 0.5, entry.0, 1.5, [0.88, 0.92, 0.96, 1.0]);
                    if !entry.1.is_empty() {
                        let sw = text_width(entry.1, 1.3);
                        painter.text(rect.x + rect.w - sw - 12.0, y + (h - 7.0 * 1.3) * 0.5, entry.1, 1.3, [0.52, 0.64, 0.72, 1.0]);
                    }
                }
                y += h;
            }
        }

        // --- Keyboard shortcuts modal panel ---
        if self.shortcuts_open {
            let w = 470.0_f32.min((wf - 16.0).max(200.0));
            let h = 56.0 + SHORTCUT_LINES.len() as f32 * 22.0 + 30.0;
            let x = ((wf - w) * 0.5).max(8.0);
            let y = ((hf - h) * 0.5).max(MENU_BAR_H + 8.0);
            painter.rect(Rect { x: 0.0, y: MENU_BAR_H, w: wf, h: (hf - MENU_BAR_H).max(0.0) }, [0.0, 0.0, 0.0, 0.45]);
            painter.rect(Rect { x, y, w, h }, [0.035, 0.047, 0.065, 0.99]);
            painter.outline(Rect { x, y, w, h }, [0.25, 0.30, 0.36, 1.0]);
            painter.rect(Rect { x, y, w, h: 2.0 }, [0.22, 0.66, 0.72, 1.0]);
            painter.rect(Rect { x, y, w, h: 38.0 }, [0.065, 0.085, 0.115, 0.99]);
            painter.text(x + 16.0, y + 12.0, "KEYBOARD SHORTCUTS", 1.9, [0.94, 0.97, 1.0, 1.0]);
            for (i, (key, desc)) in SHORTCUT_LINES.iter().enumerate() {
                let ly = y + 52.0 + i as f32 * 22.0;
                painter.text(x + 16.0, ly, key, 1.5, [0.34, 0.82, 0.88, 1.0]);
                painter.text(x + 190.0, ly, desc, 1.5, [0.82, 0.87, 0.92, 1.0]);
            }
            painter.text(x + 16.0, y + h - 22.0, "CLICK OR ESC TO CLOSE", 1.3, [0.54, 0.65, 0.73, 1.0]);
        }
        self.last_bar_state = Some((self.menu_open_idx, self.bar_hover, self.menu_hover_row, self.shortcuts_open));

        let vertices = painter.vertices;
        self.vertex_count = vertices.len() as u32;
        self.last_values = Some(values);
        self.last_size = (width, height);
        self.last_menu_state = Some(menu_state);
        self.last_hierarchy_signature = hierarchy_signature;
        self.last_hierarchy_scroll = self.hierarchy_scroll;
        self.last_selected = selected;
        self.last_selection_sig = selection_sig;
        self.last_open = self.open;
        self.last_tab = self.tab;
        self.font_gpu.sync(queue);
        if vertices.len() > self.vertex_capacity {
            self.vertex_capacity = vertices.len().next_power_of_two();
            self.vertex_buffer = device.create_buffer(&wgpu::BufferDescriptor {
                label: Some("settings overlay vertices resized"),
                size: (self.vertex_capacity * std::mem::size_of::<UiVertex>()) as u64,
                usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
                mapped_at_creation: false,
            });
        }
        if !vertices.is_empty() {
            queue.write_buffer(&self.vertex_buffer, 0, bytemuck::cast_slice(&vertices));
        }
    }

    pub fn draw<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>) {
        if self.vertex_count == 0 {
            return;
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.font_gpu.bind_group, &[]);
        pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
        pass.draw(0..self.vertex_count, 0..1);
    }

    pub fn handle_event(&mut self, event: &WindowEvent) -> (bool, Option<SettingsAction>) {
        if self.rename_target.is_some() {
            if matches!(event, WindowEvent::Focused(false)) {
                self.rename_target = None;
                self.rename_buffer.clear();
                self.last_hierarchy_signature = u64::MAX;
                return (true, None);
            }
            if let WindowEvent::KeyboardInput { event: key, .. } = event {
                if key.state != ElementState::Pressed {
                    return (true, None);
                }
                let target = self.rename_target.unwrap();
                match key.physical_key {
                    PhysicalKey::Code(KeyCode::Enter) => {
                        let name = self.rename_buffer.trim().to_string();
                        self.rename_target = None;
                        self.rename_buffer.clear();
                        self.last_hierarchy_signature = u64::MAX;
                        if name.is_empty() {
                            return (true, None);
                        }
                        return (true, Some(SettingsAction::RenameObject(target, name)));
                    }
                    PhysicalKey::Code(KeyCode::Escape) => {
                        self.rename_target = None;
                        self.rename_buffer.clear();
                        self.last_hierarchy_signature = u64::MAX;
                        return (true, None);
                    }
                    PhysicalKey::Code(KeyCode::Backspace) => {
                        self.rename_buffer.pop();
                        self.last_hierarchy_signature = u64::MAX;
                        return (true, None);
                    }
                    _ => {}
                }
                if let Key::Character(value) = &key.logical_key {
                    let text = value.to_string();
                    if !text.chars().any(char::is_control) && self.rename_buffer.len() < 48 {
                        self.rename_buffer.push_str(&text);
                        self.last_hierarchy_signature = u64::MAX;
                    }
                }
                return (true, None);
            }
            return (true, None);
        }

        // Shortcuts modal panel: captures everything until it is closed.
        if self.shortcuts_open {
            match event {
                WindowEvent::CursorMoved { position, .. } => {
                    self.cursor = Vec2::new(position.x as f32, position.y as f32);
                    return (true, None);
                }
                WindowEvent::MouseInput { state, .. } => {
                    if *state == ElementState::Pressed {
                        self.shortcuts_open = false;
                    }
                    return (true, None);
                }
                WindowEvent::MouseWheel { .. } => return (true, None),
                WindowEvent::KeyboardInput { event: key, .. } => {
                    if key.state == ElementState::Pressed
                        && key.physical_key == PhysicalKey::Code(KeyCode::Escape)
                    {
                        self.shortcuts_open = false;
                    }
                    return (true, None);
                }
                _ => {}
            }
        }

        // Top menu bar and its dropdowns (priority over everything else).
        match event {
            WindowEvent::CursorMoved { position, .. } => {
                self.cursor = Vec2::new(position.x as f32, position.y as f32);
                let over_bar = self.bar_contains_cursor();
                self.bar_hover = if over_bar { self.bar_hit(self.cursor) } else { None };
                if self.menu_open_idx.is_some() {
                    if let Some(i) = self.bar_hover {
                        if i < MENU_TITLES.len() {
                            self.menu_open_idx = Some(i);
                        }
                    }
                }
                let mut over_dropdown = false;
                self.menu_hover_row = None;
                if let Some(menu) = self.menu_open_idx {
                    over_dropdown = self.dropdown_rect(menu).contains(self.cursor);
                    self.menu_hover_row = self.dropdown_row_at(menu, self.cursor);
                }
                if over_bar || over_dropdown {
                    return (true, None);
                }
            }
            WindowEvent::MouseInput { state, button, .. } => {
                if *state == ElementState::Released {
                    if self.ui_press {
                        self.ui_press = false;
                        return (true, None);
                    }
                } else {
                    let over_bar = self.bar_contains_cursor();
                    let over_dropdown = match self.menu_open_idx {
                        Some(menu) => self.dropdown_rect(menu).contains(self.cursor),
                        None => false,
                    };
                    if over_bar || over_dropdown || self.menu_open_idx.is_some() {
                        self.ui_press = true;
                        if *button == MouseButton::Left {
                            if over_bar {
                                match self.bar_hit(self.cursor) {
                                    Some(i) if i < MENU_TITLES.len() => {
                                        let was_open = self.menu_open_idx == Some(i);
                                        self.close_context_menu();
                                        self.menu_open_idx = if was_open { None } else { Some(i) };
                                        self.menu_hover_row = None;
                                    }
                                    Some(i) => {
                                        self.close_context_menu();
                                        return (true, Some(SettingsAction::SetEditMode((i - MENU_TITLES.len()) as u8)));
                                    }
                                    None => self.close_context_menu(),
                                }
                            } else if let Some(menu) = self.menu_open_idx {
                                if let Some(row) = self.dropdown_row_at(menu, self.cursor) {
                                    let id = MENU_ENTRIES[menu][row].2;
                                    self.close_context_menu();
                                    return (true, self.menu_action(id));
                                } else if !over_dropdown {
                                    self.close_context_menu();
                                }
                            }
                        } else {
                            self.close_context_menu();
                        }
                        return (true, None);
                    }
                }
            }
            WindowEvent::MouseWheel { .. } if self.bar_contains_cursor() || self.menu_open_idx.is_some() => {
                return (true, None);
            }
            WindowEvent::KeyboardInput { event: key, .. } if self.menu_open_idx.is_some() => {
                if key.state == ElementState::Pressed
                    && key.physical_key == PhysicalKey::Code(KeyCode::Escape)
                {
                    self.close_context_menu();
                }
                return (true, None);
            }
            _ => {}
        }

        match event {
            // Dropping a dragged row: it is captured even if the cursor has left the panel.
            WindowEvent::MouseInput { state: ElementState::Released, button: MouseButton::Left, .. }
                if self.drag_source.is_some() =>
            {
                // The target is computed before forgetting the dragged object.
                let target = self.drop_target();
                let source = self.drag_source.take().unwrap_or(0);
                let was_dragging = self.dragging;
                self.dragging = false;
                self.last_hierarchy_signature = u64::MAX;
                let collapse = self.pending_collapse.take();
                if !was_dragging {
                    // Simple click on a row of the multi-selection: only it remains.
                    return (true, collapse.filter(|&index| index == source).map(SettingsAction::SelectObject));
                }
                let action = match target {
                    DropTarget::OnRow(parent) => {
                        // When dropping onto an object, its branch is expanded to show the child.
                        self.collapsed.remove(&parent);
                        Some(SettingsAction::ReparentObject(source, Some(parent)))
                    }
                    DropTarget::Root => Some(SettingsAction::ReparentObject(source, None)),
                    DropTarget::None => None,
                };
                (true, action)
            }
            WindowEvent::CursorMoved { position, .. } => {
                self.cursor = Vec2::new(position.x as f32, position.y as f32);
                if self.drag_source.is_some() {
                    if !self.dragging && (self.cursor - self.drag_origin).length() > 5.0 {
                        self.dragging = true;
                    }
                    if self.dragging {
                        // The target highlight and the label follow the cursor.
                        self.last_hierarchy_signature = u64::MAX;
                        return (true, None);
                    }
                }
                let over_panel = self.open && self.panel_contains_cursor();
                let over_menu = self.create_menu_open && self.context_menu_contains_cursor();
                let over_hierarchy = self.hierarchy_contains_cursor();
                (over_panel || over_menu || over_hierarchy, None)
            }
            WindowEvent::MouseInput { state: ElementState::Pressed, button: MouseButton::Right, .. }
                if !self.create_menu_open && (!self.open || !self.panel_contains_cursor()) && !self.hierarchy_contains_cursor() =>
            {
                self.create_menu_open = true;
                self.create_menu_pos = self.cursor;
                self.last_menu_state = None;
                (true, None)
            }
            WindowEvent::MouseInput { button: MouseButton::Right, .. }
                if self.create_menu_open || (self.open && self.panel_contains_cursor()) || self.hierarchy_contains_cursor() => (true, None),
            // The Create menu has priority, since it can overlap the hierarchy panel.
            WindowEvent::MouseInput { state: ElementState::Pressed, button: MouseButton::Left, .. }
                if self.create_menu_open =>
            {
                let action = self.create_hit_test();
                self.create_menu_open = false;
                self.last_menu_state = None;
                match action {
                    Some(action) => (true, Some(action)),
                    None => (true, None),
                }
            }
            WindowEvent::MouseInput { button: MouseButton::Left, .. } if self.create_menu_open => (true, None),
            WindowEvent::MouseInput { state, button: MouseButton::Left, .. }
                if self.open && self.panel_contains_cursor() =>
            {
                let action = if *state == ElementState::Pressed {
                    match self.tab_hit() {
                        Some(tab) => {
                            self.tab = tab;
                            None
                        }
                        None => self.hit_test(),
                    }
                } else {
                    None
                };
                (true, action)
            }
            WindowEvent::MouseInput { state: ElementState::Pressed, button: MouseButton::Left, .. }
                if self.hierarchy_contains_cursor() =>
            {
                if self.hierarchy_add_contains_cursor() {
                    let rect = self.hierarchy_rect();
                    self.create_menu_open = true;
                    self.create_menu_pos = Vec2::new(
                        (rect.x + rect.w - MENU_W).max(4.0),
                        rect.y + 38.0,
                    );
                    self.last_menu_state = None;
                    (true, None)
                } else {
                    (true, self.hierarchy_press())
                }
            }
            WindowEvent::MouseInput { button: MouseButton::Left, .. }
                if self.hierarchy_contains_cursor() => (true, None),
            WindowEvent::MouseWheel { .. } if self.open && self.panel_contains_cursor() => (true, None),
            WindowEvent::MouseWheel { delta, .. } if self.hierarchy_contains_cursor() => {
                let amount = match delta {
                    MouseScrollDelta::LineDelta(_, y) => *y,
                    MouseScrollDelta::PixelDelta(p) => (p.y / 30.0) as f32,
                };
                if amount < 0.0 {
                    self.hierarchy_scroll = (self.hierarchy_scroll + amount.abs().ceil() as usize)
                        .min(self.hierarchy_count.saturating_sub(1));
                } else if amount > 0.0 {
                    self.hierarchy_scroll = self.hierarchy_scroll.saturating_sub(amount.ceil() as usize);
                }
                self.last_hierarchy_signature = u64::MAX;
                (true, None)
            }
            _ => (false, None),
        }
    }

    pub fn begin_rename(&mut self, index: usize, current_name: &str) {
        self.rename_target = Some(index);
        self.rename_buffer = current_name.to_string();
        self.last_hierarchy_signature = u64::MAX;
    }

    fn hierarchy_rect(&self) -> Rect {
        let width = self.last_size.0 as f32;
        let height = self.last_size.1 as f32;
        let w = 270.0_f32.min((width - 16.0).max(180.0));
        Rect {
            x: (width - w - 8.0).max(8.0),
            y: HIER_Y,
            w,
            h: (height - HIER_Y - 20.0).max(150.0).min(560.0),
        }
    }

    fn hierarchy_contains_cursor(&self) -> bool {
        self.hierarchy_rect().contains(self.cursor)
    }

    fn hierarchy_add_contains_cursor(&self) -> bool {
        let rect = self.hierarchy_rect();
        Rect { x: rect.x + rect.w - 31.0, y: rect.y + 7.0, w: 22.0, h: 22.0 }
            .contains(self.cursor)
    }

    /// Click on the list: ON/OFF, fold arrow, or select and prepare a possible drag.
    fn hierarchy_press(&mut self) -> Option<SettingsAction> {
        let rect = self.hierarchy_rect();
        let list_top = rect.y + 72.0;
        let row_h = 25.0;
        let visible_rows = ((rect.h - 112.0) / row_h).floor().max(1.0) as usize;
        if self.cursor.y < list_top || self.cursor.y >= list_top + visible_rows as f32 * row_h {
            return None;
        }
        let visible_row = ((self.cursor.y - list_top) / row_h).floor() as usize;
        let row = self.hierarchy_scroll + visible_row;
        let entry = *self.hierarchy_rows.get(row)?;
        if self.cursor.x >= rect.x + rect.w - 48.0 {
            return Some(SettingsAction::ToggleObjectVisibility(entry.index));
        }
        let indent = (entry.depth.min(HIER_MAX_DEPTH) as f32) * HIER_INDENT;
        let arrow_x = rect.x + 8.0 + indent;
        if entry.has_children && self.cursor.x >= arrow_x && self.cursor.x < arrow_x + 18.0 {
            if !self.collapsed.remove(&entry.index) {
                self.collapsed.insert(entry.index);
            }
            self.last_hierarchy_signature = u64::MAX;
            return None;
        }
        let now = Instant::now();
        let is_double = matches!(
            self.last_row_click,
            Some((time, index)) if index == entry.index
                && now.duration_since(time) < Duration::from_millis(400)
        );
        // Double click: selects only that object and centers the camera on it.
        if is_double && !self.ctrl_down && !self.shift_down {
            self.last_row_click = None;
            self.anchor = Some(entry.index);
            return Some(SettingsAction::FocusObject(entry.index));
        }
        self.last_row_click = Some((now, entry.index));
        // Shift+click: range from the reference row (Ctrl+Shift adds it to what is already selected).
        if self.shift_down {
            let anchor_pos = self
                .anchor
                .and_then(|a| self.hierarchy_rows.iter().position(|e| e.index == a));
            return match anchor_pos {
                Some(from) => {
                    let (lo, hi) = (from.min(row), from.max(row));
                    let items: Vec<usize> = self.hierarchy_rows[lo..=hi].iter().map(|e| e.index).collect();
                    Some(SettingsAction::SetSelection(items, entry.index, self.ctrl_down))
                }
                None => {
                    self.anchor = Some(entry.index);
                    Some(SettingsAction::SelectObject(entry.index))
                }
            };
        }
        // Ctrl+click: toggles that object without touching the rest.
        if self.ctrl_down {
            self.anchor = Some(entry.index);
            return Some(SettingsAction::ToggleSelect(entry.index));
        }
        // It may be a normal click or the start of a drag (decided when the mouse moves).
        self.anchor = Some(entry.index);
        self.drag_source = Some(entry.index);
        self.drag_origin = self.cursor;
        self.dragging = false;
        // Row that is already part of a multi-selection: the selection is kept in order to
        // be able to drag it whole; if on release there was no drag, only that row remains.
        if self.selection_snapshot.len() > 1 && self.selection_snapshot.contains(&entry.index) {
            self.pending_collapse = Some(entry.index);
            return None;
        }
        self.pending_collapse = None;
        Some(SettingsAction::SelectObject(entry.index))
    }

    /// `true` if `node` is `ancestor` or hangs from it (to avoid cycles when reparenting).
    fn hierarchy_is_under(&self, node: usize, ancestor: usize) -> bool {
        let mut current = Some(node);
        let mut steps = 0;
        while let Some(index) = current {
            if index == ancestor {
                return true;
            }
            current = self.hierarchy_parents.get(index).copied().flatten();
            steps += 1;
            if steps > self.hierarchy_parents.len() {
                break;
            }
        }
        false
    }

    /// Where the dragged row would land if it were dropped now.
    fn drop_target(&self) -> DropTarget {
        let Some(source) = self.drag_source else { return DropTarget::None; };
        if !self.dragging {
            return DropTarget::None;
        }
        let rect = self.hierarchy_rect();
        if !rect.contains(self.cursor) {
            return DropTarget::None;
        }
        let source_parent = self.hierarchy_parents.get(source).copied().flatten();
        let root_ok = source_parent.is_some();
        // Bar "SCENE ROOT".
        if self.cursor.y >= rect.y + 43.0 && self.cursor.y < rect.y + 68.0 {
            return if root_ok { DropTarget::Root } else { DropTarget::None };
        }
        let list_top = rect.y + 72.0;
        let row_h = 25.0;
        let visible_rows = ((rect.h - 112.0) / row_h).floor().max(1.0) as usize;
        let list_bottom = list_top + visible_rows as f32 * row_h;
        if self.cursor.y < list_top || self.cursor.y >= list_bottom {
            return DropTarget::None;
        }
        let visible_row = ((self.cursor.y - list_top) / row_h).floor() as usize;
        let row = self.hierarchy_scroll + visible_row;
        match self.hierarchy_rows.get(row) {
            Some(entry) => {
                let target = entry.index;
                // Not onto itself, nor onto a descendant (cycle), nor onto its current parent.
                if self.hierarchy_is_under(target, source) || source_parent == Some(target) {
                    DropTarget::None
                } else {
                    DropTarget::OnRow(target)
                }
            }
            // Empty space below the last row: equivalent to dropping on the root.
            None => if root_ok { DropTarget::Root } else { DropTarget::None },
        }
    }

    pub fn close_context_menu(&mut self) {
        self.create_menu_open = false;
        self.last_menu_state = None;
        self.menu_open_idx = None;
        self.menu_hover_row = None;
    }

    fn bar_contains_cursor(&self) -> bool {
        self.cursor.y >= 0.0 && self.cursor.y < MENU_BAR_H
    }

    /// 0..5 = menu title, 5..8 = mode button (move/rotate/scale).
    fn bar_hit(&self, p: Vec2) -> Option<usize> {
        for (i, rect) in bar_menu_rects().iter().enumerate() {
            if rect.contains(p) {
                return Some(i);
            }
        }
        for (i, rect) in bar_mode_rects(self.last_size.0 as f32).iter().enumerate() {
            if rect.contains(p) {
                return Some(MENU_TITLES.len() + i);
            }
        }
        None
    }

    fn dropdown_rect(&self, menu: usize) -> Rect {
        let entries = MENU_ENTRIES[menu];
        let w = dropdown_width(entries);
        let bar = bar_menu_rects()[menu];
        let max_x = (self.last_size.0 as f32 - w - 4.0).max(4.0);
        Rect { x: bar.x.min(max_x), y: MENU_BAR_H, w, h: dropdown_height(entries) }
    }

    fn dropdown_row_at(&self, menu: usize, p: Vec2) -> Option<usize> {
        let rect = self.dropdown_rect(menu);
        if !rect.contains(p) {
            return None;
        }
        let mut y = rect.y + 4.0;
        for (row, entry) in MENU_ENTRIES[menu].iter().enumerate() {
            let h = entry_height(entry);
            if p.y >= y && p.y < y + h {
                return if entry.2 == 0 { None } else { Some(row) };
            }
            y += h;
        }
        None
    }

    fn menu_action(&mut self, id: u8) -> Option<SettingsAction> {
        match id {
            33 => Some(SettingsAction::ImportModel),
            40 => Some(SettingsAction::NewScene),
            41 => Some(SettingsAction::SaveSceneAs),
            1 => Some(SettingsAction::SaveScene),
            2 => Some(SettingsAction::LoadScene),
            3 => Some(SettingsAction::Quit),
            4 => Some(SettingsAction::Undo),
            5 => Some(SettingsAction::Redo),
            6 => Some(SettingsAction::DuplicateSelected),
            7 => Some(SettingsAction::RenameSelected),
            8 => Some(SettingsAction::DeleteSelected),
            9 => Some(SettingsAction::ResetSelected),
            10 => Some(SettingsAction::CreateEmptyGroup),
            11 => Some(SettingsAction::Create(PrimitiveKind::Plane)),
            12 => Some(SettingsAction::Create(PrimitiveKind::Cube)),
            13 => Some(SettingsAction::Create(PrimitiveKind::Sphere)),
            14 => Some(SettingsAction::Create(PrimitiveKind::Cylinder)),
            15 => Some(SettingsAction::Create(PrimitiveKind::Cone)),
            17 => {
                self.open = !self.open;
                None
            }
            18 => Some(SettingsAction::SetEditMode(0)),
            19 => Some(SettingsAction::SetEditMode(1)),
            20 => Some(SettingsAction::SetEditMode(2)),
            21 => Some(SettingsAction::SelectNext),
            22 => Some(SettingsAction::FocusSelected),
            23 => Some(SettingsAction::ToggleVsync),
            25 => Some(SettingsAction::ToggleLod),
            26 => Some(SettingsAction::ToggleStats),
            28 => Some(SettingsAction::ToggleBloom),
            29 => Some(SettingsAction::ToggleFog),
            30 => Some(SettingsAction::ToggleVignette),
            31 => Some(SettingsAction::ToggleSsao),
            32 => Some(SettingsAction::ToggleSsr),
            27 => Some(SettingsAction::SelectAll),
            24 => {
                self.shortcuts_open = true;
                None
            }
            _ => None,
        }
    }

    fn panel_cursor(&self) -> Vec2 {
        Vec2::new(PANEL_X, PANEL_Y)
            + (self.cursor - Vec2::new(PANEL_X, PANEL_Y)) / self.panel_scale.max(0.01)
    }

    fn panel_contains_cursor(&self) -> bool {
        (Rect { x: PANEL_X, y: PANEL_Y, w: PANEL_W, h: self.panel_h }).contains(self.panel_cursor())
    }

    fn context_menu_rect(&self) -> Rect {
        Rect { x: self.create_menu_pos.x, y: self.create_menu_pos.y, w: MENU_W, h: MENU_H }
    }

    fn context_menu_contains_cursor(&self) -> bool {
        self.context_menu_rect().contains(self.cursor)
    }

    fn create_hit_test(&self) -> Option<SettingsAction> {
        if !self.context_menu_contains_cursor() {
            return None;
        }
        let row = ((self.cursor.y - self.create_menu_pos.y - 39.0) / MENU_ROW_H).floor() as i32;
        match row {
            0 => Some(SettingsAction::CreateEmptyGroup),
            1 => Some(SettingsAction::Create(PrimitiveKind::Plane)),
            2 => Some(SettingsAction::Create(PrimitiveKind::Cube)),
            3 => Some(SettingsAction::Create(PrimitiveKind::Sphere)),
            4 => Some(SettingsAction::Create(PrimitiveKind::Cylinder)),
            5 => Some(SettingsAction::Create(PrimitiveKind::Cone)),
            _ => None,
        }
    }

    /// Tab under the cursor, if any.
    fn tab_hit(&self) -> Option<usize> {
        let p = self.panel_cursor();
        tab_rects(PANEL_X, PANEL_Y).iter().position(|rect| rect.contains(p))
    }

    fn hit_test(&self) -> Option<SettingsAction> {
        let values = self.last_values?;
        let p = self.panel_cursor();
        let (placed_rows, _) = layout_panel_rows(panel_rows(self.tab, &values));
        for (row_y, row) in placed_rows.iter() {
            let rects = row_rects(row, PANEL_X, PANEL_Y + *row_y);
            for (i, rect) in rects.iter().enumerate() {
                if !rect.contains(p) {
                    continue;
                }
                return match row {
                    PanelRow::Section(_) => None,
                    PanelRow::Toggle { action, .. } => Some(action.clone()),
                    PanelRow::Choice { make, .. } => Some(make(i)),
                    PanelRow::Stepper { minus, plus, .. } => {
                        Some(if i == 0 { minus.clone() } else { plus.clone() })
                    }
                };
            }
        }
        None
    }

}


// ---------------------------------------------------------------- statistics

/// Row of the statistics panel.
pub enum StatsRow {
    /// Section title.
    Header(&'static str),
    /// Label on the left and value aligned to the right.
    Item(&'static str, String),
    /// Vertical spacing between sections.
    Gap,
}

const STATS_TEXT_SCALE: f32 = 1.5;
const STATS_HEADER_SCALE: f32 = 1.6;
const STATS_PAD: f32 = 10.0;
const STATS_ROW_H: f32 = 17.0;
const STATS_HEADER_H: f32 = 20.0;
const STATS_GAP_H: f32 = 7.0;
const STATS_TITLE_H: f32 = 26.0;
const STATS_COLUMN_GAP: f32 = 24.0;
const STATS_MIN_W: f32 = 270.0;
const STATS_MARGIN: f32 = 10.0;
/// Width taken by the hierarchy panel docked on the right (270 + margins).
const HIER_RESERVED_W: f32 = 278.0;

/// Statistics panel anchored at the top, next to the hierarchy (like Unity's Stats window).
/// Only regenerates its mesh when it receives new rows; if hidden it costs nothing.
pub struct StatsOverlay {
    pipeline: wgpu::RenderPipeline,
    font_gpu: crate::font::FontGpu,
    vertex_buffer: wgpu::Buffer,
    vertex_capacity: usize,
    vertex_count: u32,
}

impl StatsOverlay {
    pub fn new(device: &wgpu::Device, format: wgpu::TextureFormat) -> Self {
        let shader = device.create_shader_module(wgpu::ShaderModuleDescriptor {
            label: Some("stats overlay shader"),
            source: wgpu::ShaderSource::Wgsl(crate::font::UI_SHADER.into()),
        });
        let pipeline = device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
            label: Some("stats overlay pipeline"),
            layout: None,
            vertex: wgpu::VertexState {
                module: &shader,
                entry_point: Some("vs_main"),
                compilation_options: Default::default(),
                buffers: &[UiVertex::layout()],
            },
            fragment: Some(wgpu::FragmentState {
                module: &shader,
                entry_point: Some("fs_main"),
                compilation_options: Default::default(),
                targets: &[Some(wgpu::ColorTargetState {
                    format,
                    blend: Some(wgpu::BlendState::ALPHA_BLENDING),
                    write_mask: wgpu::ColorWrites::ALL,
                })],
            }),
            primitive: wgpu::PrimitiveState::default(),
            depth_stencil: None,
            multisample: wgpu::MultisampleState::default(),
            multiview: None,
            cache: None,
        });
        let font_gpu = crate::font::FontGpu::new(device, &pipeline.get_bind_group_layout(0));
        let vertex_capacity = 32768;
        let vertex_buffer = Self::create_buffer(device, vertex_capacity);
        Self {
            pipeline,
            font_gpu,
            vertex_buffer,
            vertex_capacity,
            vertex_count: 0,
        }
    }

    fn create_buffer(device: &wgpu::Device, capacity: usize) -> wgpu::Buffer {
        device.create_buffer(&wgpu::BufferDescriptor {
            label: Some("stats overlay vertices"),
            size: (capacity * std::mem::size_of::<UiVertex>()) as u64,
            usage: wgpu::BufferUsages::VERTEX | wgpu::BufferUsages::COPY_DST,
            mapped_at_creation: false,
        })
    }

    /// Rebuilds the panel mesh with the given rows.
    pub fn set_rows(
        &mut self,
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        width: u32,
        height: u32,
        rows: &[StatsRow],
    ) {
        if width == 0 || height == 0 || rows.is_empty() {
            self.vertex_count = 0;
            return;
        }

        // Measure: the panel fits the widest text.
        let title = "STATISTICS [F3]";
        let mut label_w = 0.0_f32;
        let mut value_w = 0.0_f32;
        let mut header_w = text_width(title, STATS_HEADER_SCALE);
        let mut content_h = 0.0_f32;
        for row in rows {
            match row {
                StatsRow::Header(text) => {
                    header_w = header_w.max(text_width(text, STATS_HEADER_SCALE));
                    content_h += STATS_HEADER_H;
                }
                StatsRow::Item(label, value) => {
                    label_w = label_w.max(text_width(label, STATS_TEXT_SCALE));
                    value_w = value_w.max(text_width(value, STATS_TEXT_SCALE));
                    content_h += STATS_ROW_H;
                }
                StatsRow::Gap => content_h += STATS_GAP_H,
            }
        }
        let panel_w = (label_w + STATS_COLUMN_GAP + value_w + STATS_PAD * 2.0)
            .max(header_w + STATS_PAD * 2.0)
            .max(STATS_MIN_W);
        let panel_h = STATS_TITLE_H + content_h + STATS_PAD;
        // To the left of the hierarchy panel (which takes up the 278 px on the right).
        let panel_x = (width as f32 - HIER_RESERVED_W - panel_w - STATS_MARGIN).max(STATS_MARGIN);
        let panel_y = MENU_BAR_H + 8.0;

        let mut painter = Painter::new(width, height);
        let panel = Rect { x: panel_x, y: panel_y, w: panel_w, h: panel_h };
        painter.rect(panel, [0.035, 0.05, 0.07, 0.88]);
        painter.outline(panel, [0.25, 0.30, 0.36, 1.0]);
        painter.rect(
            Rect { x: panel_x + 1.0, y: panel_y + 1.0, w: panel_w - 2.0, h: STATS_TITLE_H - 4.0 },
            [0.10, 0.20, 0.26, 0.98],
        );
        painter.text(
            panel_x + STATS_PAD,
            panel_y + 5.0,
            title,
            STATS_HEADER_SCALE,
            [0.92, 0.95, 0.98, 1.0],
        );

        let left = panel_x + STATS_PAD;
        let right = panel_x + panel_w - STATS_PAD;
        let mut y = panel_y + STATS_TITLE_H + 2.0;
        for row in rows {
            match row {
                StatsRow::Header(text) => {
                    painter.text(left, y + 2.0, text, STATS_HEADER_SCALE, [0.34, 0.82, 0.88, 1.0]);
                    y += STATS_HEADER_H;
                }
                StatsRow::Item(label, value) => {
                    painter.text(left, y, label, STATS_TEXT_SCALE, [0.68, 0.74, 0.80, 1.0]);
                    let vw = text_width(value, STATS_TEXT_SCALE);
                    painter.text(right - vw, y, value, STATS_TEXT_SCALE, [0.95, 0.97, 1.0, 1.0]);
                    y += STATS_ROW_H;
                }
                StatsRow::Gap => y += STATS_GAP_H,
            }
        }

        let vertices = painter.vertices;
        self.font_gpu.sync(queue);
        if vertices.len() > self.vertex_capacity {
            self.vertex_capacity = vertices.len().next_power_of_two();
            self.vertex_buffer = Self::create_buffer(device, self.vertex_capacity);
        }
        self.vertex_count = vertices.len() as u32;
        if !vertices.is_empty() {
            queue.write_buffer(&self.vertex_buffer, 0, bytemuck::cast_slice(&vertices));
        }
    }

    pub fn draw<'a>(&'a self, pass: &mut wgpu::RenderPass<'a>) {
        if self.vertex_count == 0 {
            return;
        }
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, &self.font_gpu.bind_group, &[]);
        pass.set_vertex_buffer(0, self.vertex_buffer.slice(..));
        pass.draw(0..self.vertex_count, 0..1);
    }
}