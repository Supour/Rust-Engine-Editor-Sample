//! Smoothed (antialiased) TrueType font for the UI.
//!
//! - Rasterizes glyphs with `fontdue` only the first time they are used and stores them
//!   in a 1024x1024 R8 atlas (one texture per overlay, same content).
//! - Looks for the font in this order: `ui_font.ttf` / `assets/ui_font.ttf` (next to the executable
//!   or in the working directory), and then system fonts (Segoe UI, Arial, ... on Windows).
//! - If it finds none, `available()` returns false and the UI uses the usual 5x7 font.
//!
//! To change the typeface just copy any `.ttf` as `ui_font.ttf`
//! next to the executable (or inside `assets/`).

use std::cell::RefCell;
use std::collections::HashMap;
use std::path::PathBuf;

pub const ATLAS_SIZE: u32 = 1024;

/// Font scale relative to the old 5x7: size in pixels = scale * FONT_PX_PER_SCALE.
/// With 9.6 the capital letter height is ~7 * scale, same as the bitmap font.
pub const FONT_PX_PER_SCALE: f32 = 9.6;
const MIN_PX: f32 = 10.0;

/// Common shader for the overlays: per-vertex color multiplied by the atlas coverage.
/// The rectangles point to a white texel in the atlas (coverage 1).
pub const UI_SHADER: &str = r#"
struct In {
    @location(0) position: vec2<f32>,
    @location(1) color: vec4<f32>,
    @location(2) uv: vec2<f32>,
};
struct Out {
    @builtin(position) position: vec4<f32>,
    @location(0) color: vec4<f32>,
    @location(1) uv: vec2<f32>,
};
@group(0) @binding(0) var font_tex: texture_2d<f32>;
@group(0) @binding(1) var font_samp: sampler;
@vertex
fn vs_main(input: In) -> Out {
    var out: Out;
    out.position = vec4<f32>(input.position, 0.0, 1.0);
    out.color = input.color;
    out.uv = input.uv;
    return out;
}
@fragment
fn fs_main(input: Out) -> @location(0) vec4<f32> {
    let coverage = textureSample(font_tex, font_samp, input.uv).r;
    return vec4<f32>(input.color.rgb, input.color.a * coverage);
}
"#;

#[derive(Clone, Copy)]
pub struct GlyphInfo {
    /// u0, v0, u1, v1 inside the atlas.
    pub uv: [f32; 4],
    /// Horizontal offset of the glyph relative to the cursor (px).
    pub xmin: f32,
    /// Distance from the baseline to the bottom edge of the bitmap (px, positive upward).
    pub ymin: f32,
    pub w: f32,
    pub h: f32,
    pub advance: f32,
}

struct FontAtlas {
    font: Option<fontdue::Font>,
    pixels: Vec<u8>,
    version: u64,
    cursor_x: u32,
    cursor_y: u32,
    row_h: u32,
    glyphs: HashMap<(char, u32), GlyphInfo>,
}

thread_local! {
    static ATLAS: RefCell<FontAtlas> = RefCell::new(FontAtlas::new());
}

fn candidate_paths() -> Vec<PathBuf> {
    let mut paths: Vec<PathBuf> = Vec::new();
    let mut dirs: Vec<PathBuf> = Vec::new();
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            dirs.push(dir.to_path_buf());
            // `cargo run` leaves the executable in target/release: go up to the project root.
            if let Some(up) = dir.parent().and_then(|d| d.parent()) {
                dirs.push(up.to_path_buf());
            }
        }
    }
    dirs.push(PathBuf::from("."));
    for dir in &dirs {
        paths.push(dir.join("ui_font.ttf"));
        paths.push(dir.join("assets").join("ui_font.ttf"));
    }
    for p in [
        // Windows
        r"C:\Windows\Fonts\segoeui.ttf",
        r"C:\Windows\Fonts\calibri.ttf",
        r"C:\Windows\Fonts\tahoma.ttf",
        r"C:\Windows\Fonts\arial.ttf",
        // Linux
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
        "/usr/share/fonts/TTF/DejaVuSans.ttf",
        "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        // macOS
        "/Library/Fonts/Arial.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
    ] {
        paths.push(PathBuf::from(p));
    }
    paths
}

fn load_font() -> Option<fontdue::Font> {
    for path in candidate_paths() {
        if let Ok(bytes) = std::fs::read(&path) {
            if let Ok(font) = fontdue::Font::from_bytes(bytes, fontdue::FontSettings::default()) {
                println!("UI: font loaded from {}", path.display());
                return Some(font);
            }
        }
    }
    println!("UI: no TrueType font found; using the bitmap font");
    None
}

impl FontAtlas {
    fn new() -> Self {
        let size = ATLAS_SIZE as usize;
        let mut pixels = vec![0_u8; size * size];
        // 2x2 white block in the bottom-right corner: used by the rectangles.
        for y in size - 2..size {
            for x in size - 2..size {
                pixels[y * size + x] = 255;
            }
        }
        Self {
            font: load_font(),
            pixels,
            version: 1,
            cursor_x: 0,
            cursor_y: 0,
            row_h: 0,
            glyphs: HashMap::new(),
        }
    }

    fn glyph(&mut self, ch: char, px_key: u32) -> Option<GlyphInfo> {
        if let Some(info) = self.glyphs.get(&(ch, px_key)) {
            return Some(*info);
        }
        let px = px_key as f32 / 4.0;
        let font = self.font.as_ref()?;
        let (metrics, bitmap) = font.rasterize(ch, px);
        let (w, h) = (metrics.width as u32, metrics.height as u32);
        let mut info = GlyphInfo {
            uv: [0.0; 4],
            xmin: metrics.xmin as f32,
            ymin: metrics.ymin as f32,
            w: w as f32,
            h: h as f32,
            advance: metrics.advance_width,
        };
        if w > 0 && h > 0 {
            // Slot with a 1 px margin so linear filtering doesn't blend neighboring glyphs.
            if self.cursor_x + w + 1 > ATLAS_SIZE {
                self.cursor_x = 0;
                self.cursor_y += self.row_h + 1;
                self.row_h = 0;
            }
            if self.cursor_y + h + 1 > ATLAS_SIZE - 2 {
                // Atlas full: the glyph is not drawn (shouldn't happen with a normal UI).
                return None;
            }
            let size = ATLAS_SIZE as usize;
            for row in 0..h as usize {
                for col in 0..w as usize {
                    let coverage = bitmap[row * w as usize + col] as f32 / 255.0;
                    // Slight boost: light text on a dark background looks thinner than normal.
                    let boosted = coverage.powf(0.8);
                    let x = self.cursor_x as usize + col;
                    let y = self.cursor_y as usize + row;
                    self.pixels[y * size + x] = (boosted * 255.0 + 0.5) as u8;
                }
            }
            let s = ATLAS_SIZE as f32;
            info.uv = [
                self.cursor_x as f32 / s,
                self.cursor_y as f32 / s,
                (self.cursor_x + w) as f32 / s,
                (self.cursor_y + h) as f32 / s,
            ];
            self.cursor_x += w + 1;
            self.row_h = self.row_h.max(h);
            self.version += 1;
        }
        self.glyphs.insert((ch, px_key), info);
        Some(info)
    }
}

/// Size in pixels for a UI text scale.
pub fn px_for_scale(scale: f32) -> f32 {
    (scale * FONT_PX_PER_SCALE).max(MIN_PX)
}

fn px_key(px: f32) -> u32 {
    (px * 4.0).round().max(4.0) as u32
}

/// Is a TrueType font loaded?
pub fn available() -> bool {
    ATLAS.with(|a| a.borrow().font.is_some())
}

/// Glyph rasterized at `px` pixels (rasterized and uploaded to the atlas the first time).
pub fn glyph(ch: char, px: f32) -> Option<GlyphInfo> {
    ATLAS.with(|a| a.borrow_mut().glyph(ch, px_key(px)))
}

/// Width in pixels of a text at `px`.
pub fn measure(text: &str, px: f32) -> f32 {
    ATLAS.with(|a| {
        let atlas = a.borrow();
        let Some(font) = atlas.font.as_ref() else { return 0.0 };
        let q = px_key(px) as f32 / 4.0;
        text.chars().map(|c| font.metrics(c, q).advance_width).sum()
    })
}

/// UV coordinate (center of the white block) for drawing flat-color rectangles.
pub fn white_uv() -> [f32; 2] {
    let s = ATLAS_SIZE as f32;
    [(s - 1.0) / s, (s - 1.0) / s]
}

/// Copy of the atlas texture on the GPU (one per overlay).
pub struct FontGpu {
    texture: wgpu::Texture,
    pub bind_group: wgpu::BindGroup,
    synced: u64,
}

impl FontGpu {
    pub fn new(device: &wgpu::Device, layout: &wgpu::BindGroupLayout) -> Self {
        let texture = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ui font atlas"),
            size: wgpu::Extent3d { width: ATLAS_SIZE, height: ATLAS_SIZE, depth_or_array_layers: 1 },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: wgpu::TextureFormat::R8Unorm,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
            view_formats: &[],
        });
        let view = texture.create_view(&wgpu::TextureViewDescriptor::default());
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("ui font sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ui font bind group"),
            layout,
            entries: &[
                wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(&view) },
                wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&sampler) },
            ],
        });
        Self { texture, bind_group, synced: 0 }
    }

    /// Uploads the atlas if a new glyph appeared since the last time (rarely).
    pub fn sync(&mut self, queue: &wgpu::Queue) {
        ATLAS.with(|a| {
            let atlas = a.borrow();
            if atlas.version == self.synced {
                return;
            }
            queue.write_texture(
                wgpu::TexelCopyTextureInfo {
                    texture: &self.texture,
                    mip_level: 0,
                    origin: wgpu::Origin3d::ZERO,
                    aspect: wgpu::TextureAspect::All,
                },
                &atlas.pixels,
                wgpu::TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(ATLAS_SIZE),
                    rows_per_image: Some(ATLAS_SIZE),
                },
                wgpu::Extent3d { width: ATLAS_SIZE, height: ATLAS_SIZE, depth_or_array_layers: 1 },
            );
            self.synced = atlas.version;
        });
    }
}
