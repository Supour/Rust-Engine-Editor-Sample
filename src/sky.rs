//! Skybox: the scene background.
//!
//! Two modes with the same shader (`sky.wgsl`):
//!   - Equirectangular panorama (.hdr, .png, .jpg) if there is a file.
//!   - Otherwise a procedural sky: a gradient that reuses `sky_ambient` /
//!     `ground_ambient`, so that background and ambient light match.
//!
//! Drawn with a full-screen triangle on the far plane
//! (z = 0 in reverse-Z), AFTER the opaque objects and BEFORE the
//! transparent ones. The depth test (`GreaterEqual` against the clear to 0.0) leaves it
//! only where there is no geometry, and the transparent ones blend over the sky.

use std::path::Path;

use image::DynamicImage;
use wgpu::util::DeviceExt;

use crate::{texture, DEPTH_FORMAT, HDR_FORMAT, SSR_MATERIAL_FORMAT, MSAA_SAMPLES};

/// Linear f16: filterable without extra features and with plenty of HDR range.
const PANORAMA_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// The sun of an HDRI can exceed 1e5; f16 reaches 65504 and above that it is `inf`
/// (which filtering turns into NaN). It is clamped with a margin.
const HALF_MAX: f32 = 60_000.0;

/// Uniform de sky.wgsl (16 bytes).
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct SkyUniform {
    intensity: f32,
    /// Rotation of the panorama around Y, in radians.
    rotation: f32,
    /// 0 = procedural, 1 = panorama.
    mode: u32,
    pad: u32,
}

pub struct Sky {
    pub pipeline: wgpu::RenderPipeline,
    /// Public so the pipeline can be rebuilt when `sky.wgsl` is reloaded.
    pub pipeline_layout: wgpu::PipelineLayout,
    bind_group: wgpu::BindGroup,
    /// The loaded panorama (if any): IBL also needs it for baking.
    panorama: Option<wgpu::TextureView>,
}

impl Sky {
    /// `frame_layout` is the scene's group(0) layout (the frame uniform).
    /// If `panorama` is `None`, or loading fails, the procedural sky is used.
    pub fn new(
        device: &wgpu::Device,
        queue: &wgpu::Queue,
        frame_layout: &wgpu::BindGroupLayout,
        panorama: Option<&Path>,
        intensity: f32,
        rotation: f32,
    ) -> Self {
        let panorama_view = panorama.and_then(|path| match load_panorama(device, queue, path) {
            Ok(view) => {
                println!("Skybox: {}", path.display());
                Some(view)
            }
            Err(e) => {
                eprintln!(
                    "could not load the skybox {}: {e}\nUsing the procedural sky.",
                    path.display()
                );
                None
            }
        });
        let mode = u32::from(panorama_view.is_some());
        // The bind group always needs a texture: with no panorama, a 1x1 one.
        let dummy;
        let view = match &panorama_view {
            Some(view) => view,
            None => {
                dummy = texture::create_solid(device, queue, [0, 0, 0, 255], "sky dummy");
                &dummy
            }
        };

        let bind_group_layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("sky layout"),
            entries: &[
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
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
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
            ],
        });

        // Horizontal: repeats (the panorama wraps around). Vertical: clamped at the poles.
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("sky sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let uniform = device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("sky uniform"),
            contents: bytemuck::bytes_of(&SkyUniform {
                intensity,
                rotation,
                mode,
                pad: 0,
            }),
            usage: wgpu::BufferUsages::UNIFORM,
        });

        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("sky bind group"),
            layout: &bind_group_layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: uniform.as_entire_binding(),
                },
            ],
        });

        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("sky pipeline layout"),
            bind_group_layouts: &[frame_layout, &bind_group_layout],
            push_constant_ranges: &[],
        });
        let shader = device.create_shader_module(wgpu::include_wgsl!("sky.wgsl"));
        let pipeline = create_pipeline(device, &shader, &pipeline_layout);

        Self {
            pipeline,
            pipeline_layout,
            bind_group,
            panorama: panorama_view,
        }
    }

    /// The loaded equirectangular panorama, or `None` if the sky is procedural.
    pub fn panorama(&self) -> Option<&wgpu::TextureView> {
        self.panorama.as_ref()
    }

    /// Draws the sky inside the scene pass.
    /// `frame_bind_group` is the scene's group(0).
    pub fn draw(&self, pass: &mut wgpu::RenderPass<'_>, frame_bind_group: &wgpu::BindGroup) {
        pass.set_pipeline(&self.pipeline);
        pass.set_bind_group(0, frame_bind_group, &[]);
        pass.set_bind_group(1, &self.bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
}

pub fn create_pipeline(
    device: &wgpu::Device,
    shader: &wgpu::ShaderModule,
    layout: &wgpu::PipelineLayout,
) -> wgpu::RenderPipeline {
    device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
        label: Some("sky pipeline"),
        layout: Some(layout),
        vertex: wgpu::VertexState {
            module: shader,
            entry_point: Some("vs_main"),
            compilation_options: Default::default(),
            buffers: &[],
        },
        fragment: Some(wgpu::FragmentState {
            module: shader,
            entry_point: Some("fs_main"),
            compilation_options: Default::default(),
            targets: &[
                Some(wgpu::ColorTargetState {
                    format: HDR_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::ALL,
                }),
                Some(wgpu::ColorTargetState {
                    format: SSR_MATERIAL_FORMAT,
                    blend: None,
                    write_mask: wgpu::ColorWrites::empty(),
                }),
            ],
        }),
        primitive: Default::default(),
        depth_stencil: Some(wgpu::DepthStencilState {
            format: DEPTH_FORMAT,
            // The sky doesn't write depth: it doesn't cover the transparent ones.
            depth_write_enabled: false,
            // Reverse-Z: the far plane is 0.0, which is exactly the clear value.
            // `GreaterEqual` (not `Greater`) lets through the pixels with no geometry.
            depth_compare: wgpu::CompareFunction::GreaterEqual,
            stencil: wgpu::StencilState::default(),
            bias: wgpu::DepthBiasState::default(),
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

fn srgb_to_linear(c: f32) -> f32 {
    if c <= 0.04045 {
        c / 12.92
    } else {
        ((c + 0.055) / 1.055).powf(2.4)
    }
}

/// Loads an equirectangular image into a linear Rgba16Float texture.
/// `.hdr` is already linear; `.png` / `.jpg` are interpreted as sRGB.
fn load_panorama(
    device: &wgpu::Device,
    queue: &wgpu::Queue,
    path: &Path,
) -> image::ImageResult<wgpu::TextureView> {
    let img = image::open(path)?;
    let is_linear = matches!(img, DynamicImage::ImageRgb32F(_) | DynamicImage::ImageRgba32F(_));
    let mut rgba = img.to_rgba32f();

    // If it exceeds the GPU limit (8192 by default), it is reduced.
    let max_dim = device.limits().max_texture_dimension_2d;
    let (w, h) = rgba.dimensions();
    if w > max_dim || h > max_dim {
        let scale = max_dim as f32 / w.max(h) as f32;
        let new_w = ((w as f32 * scale) as u32).max(1);
        let new_h = ((h as f32 * scale) as u32).max(1);
        println!("Skybox: {w}x{h} exceeds the GPU limit, reduced to {new_w}x{new_h}");
        rgba = image::imageops::resize(&rgba, new_w, new_h, image::imageops::FilterType::Triangle);
    }
    let (width, height) = rgba.dimensions();

    // f32 -> f16 (as u16 bits). `max(0.0)` also removes NaNs.
    let texels: Vec<u16> = rgba
        .as_raw()
        .chunks_exact(4)
        .flat_map(|px| {
            let channel = |c: f32| {
                let c = if is_linear { c } else { srgb_to_linear(c) };
                half::f16::from_f32(c.max(0.0).min(HALF_MAX)).to_bits()
            };
            [channel(px[0]), channel(px[1]), channel(px[2]), half::f16::ONE.to_bits()]
        })
        .collect();

    let size = wgpu::Extent3d {
        width,
        height,
        depth_or_array_layers: 1,
    };
    let texture = device.create_texture(&wgpu::TextureDescriptor {
        label: Some("sky panorama"),
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: PANORAMA_FORMAT,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::COPY_DST,
        view_formats: &[],
    });
    queue.write_texture(
        wgpu::TexelCopyTextureInfo {
            texture: &texture,
            mip_level: 0,
            origin: wgpu::Origin3d::ZERO,
            aspect: wgpu::TextureAspect::All,
        },
        bytemuck::cast_slice(&texels),
        wgpu::TexelCopyBufferLayout {
            offset: 0,
            bytes_per_row: Some(8 * width), // 4 canales x 2 bytes
            rows_per_image: Some(height),
        },
        size,
    );
    Ok(texture.create_view(&wgpu::TextureViewDescriptor::default()))
}