//! Cheap bloom: downsample chain at a quarter of the resolution and below (see bloom.wgsl).
//! Only runs when enabled; otherwise it costs nothing (apart from ~5 MB of VRAM).

pub const BLOOM_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
/// Chain levels: 1/4, 1/8, 1/16 and 1/32 of the internal resolution.
/// The 1/2 level was removed: it cost ~75% of the bloom and, since it is a blur,
/// post.wgsl recovers it anyway with bilinear sampling (same glow radius, since
/// the smallest level is still 1/32).
const BLOOM_LEVELS: usize = 4;
/// Resolution shift of the first level (2 = 1/4). The prefilter's
/// 4 bilinear taps at ±1 texel cover exactly 4x4 source pixels, so
/// no samples are lost when downsampling straight from full resolution to 1/4.
const BLOOM_FIRST_SHIFT: u32 = 2;

#[derive(Clone, Copy, PartialEq, Eq)]
enum PassKind {
    Prefilter,
    Down,
    Up,
}

/// Shared pipelines (independent of the window size).
pub struct BloomPipelines {
    pub layout: wgpu::BindGroupLayout,
    pub sampler: wgpu::Sampler,
    prefilter: wgpu::RenderPipeline,
    down: wgpu::RenderPipeline,
    up: wgpu::RenderPipeline,
}

impl BloomPipelines {
    pub fn new(device: &wgpu::Device) -> Self {
        let shader = device.create_shader_module(wgpu::include_wgsl!("bloom.wgsl"));
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("bloom layout"),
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
            ],
        });
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("bloom pipeline layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("bloom sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let additive = wgpu::BlendState {
            color: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::One,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
            alpha: wgpu::BlendComponent {
                src_factor: wgpu::BlendFactor::Zero,
                dst_factor: wgpu::BlendFactor::One,
                operation: wgpu::BlendOperation::Add,
            },
        };
        let make = |entry: &str, blend: Option<wgpu::BlendState>| {
            device.create_render_pipeline(&wgpu::RenderPipelineDescriptor {
                label: Some(entry),
                layout: Some(&pipeline_layout),
                vertex: wgpu::VertexState {
                    module: &shader,
                    entry_point: Some("vs_main"),
                    compilation_options: Default::default(),
                    buffers: &[],
                },
                fragment: Some(wgpu::FragmentState {
                    module: &shader,
                    entry_point: Some(entry),
                    compilation_options: Default::default(),
                    targets: &[Some(wgpu::ColorTargetState {
                        format: BLOOM_FORMAT,
                        blend,
                        write_mask: wgpu::ColorWrites::ALL,
                    })],
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview: None,
                cache: None,
            })
        };
        let prefilter = make("fs_prefilter", None);
        let down = make("fs_down", None);
        let up = make("fs_up", Some(additive));
        Self { layout, sampler, prefilter, down, up }
    }
}

struct BloomPass {
    kind: PassKind,
    bind_group: wgpu::BindGroup,
    /// Index of the level it writes to.
    target: usize,
}

/// Chain textures (depend on the internal resolution) and the list of passes.
pub struct BloomTargets {
    views: Vec<wgpu::TextureView>,
    passes: Vec<BloomPass>,
}

impl BloomTargets {
    pub fn new(
        device: &wgpu::Device,
        pipelines: &BloomPipelines,
        hdr: &wgpu::TextureView,
        width: u32,
        height: u32,
    ) -> Self {
        let mut views = Vec::with_capacity(BLOOM_LEVELS);
        for level in 0..BLOOM_LEVELS {
            let shift = BLOOM_FIRST_SHIFT + level as u32;
            let w = (width >> shift).max(1);
            let h = (height >> shift).max(1);
            let texture = device.create_texture(&wgpu::TextureDescriptor {
                label: Some("bloom level"),
                size: wgpu::Extent3d { width: w, height: h, depth_or_array_layers: 1 },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: BLOOM_FORMAT,
                usage: wgpu::TextureUsages::RENDER_ATTACHMENT | wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            });
            views.push(texture.create_view(&wgpu::TextureViewDescriptor::default()));
        }
        let bind = |source: &wgpu::TextureView| {
            device.create_bind_group(&wgpu::BindGroupDescriptor {
                label: Some("bloom bind group"),
                layout: &pipelines.layout,
                entries: &[
                    wgpu::BindGroupEntry { binding: 0, resource: wgpu::BindingResource::TextureView(source) },
                    wgpu::BindGroupEntry { binding: 1, resource: wgpu::BindingResource::Sampler(&pipelines.sampler) },
                ],
            })
        };
        let mut passes = Vec::with_capacity(BLOOM_LEVELS * 2 - 1);
        passes.push(BloomPass { kind: PassKind::Prefilter, bind_group: bind(hdr), target: 0 });
        for level in 1..BLOOM_LEVELS {
            passes.push(BloomPass { kind: PassKind::Down, bind_group: bind(&views[level - 1]), target: level });
        }
        for level in (0..BLOOM_LEVELS - 1).rev() {
            passes.push(BloomPass { kind: PassKind::Up, bind_group: bind(&views[level + 1]), target: level });
        }
        Self { views, passes }
    }

    /// Final result (level 0, half resolution): read by post.wgsl.
    pub fn output(&self) -> &wgpu::TextureView {
        &self.views[0]
    }

    pub fn encode(&self, encoder: &mut wgpu::CommandEncoder, pipelines: &BloomPipelines) {
        for pass in &self.passes {
            let load = if pass.kind == PassKind::Up {
                wgpu::LoadOp::Load
            } else {
                wgpu::LoadOp::Clear(wgpu::Color::BLACK)
            };
            let mut rp = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
                label: Some("bloom pass"),
                color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                    view: &self.views[pass.target],
                    depth_slice: None,
                    resolve_target: None,
                    ops: wgpu::Operations { load, store: wgpu::StoreOp::Store },
                })],
                depth_stencil_attachment: None,
                timestamp_writes: None,
                occlusion_query_set: None,
            });
            rp.set_pipeline(match pass.kind {
                PassKind::Prefilter => &pipelines.prefilter,
                PassKind::Down => &pipelines.down,
                PassKind::Up => &pipelines.up,
            });
            rp.set_bind_group(0, &pass.bind_group, &[]);
            rp.draw(0..3, 0..1);
        }
    }
}