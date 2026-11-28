//! Image-based lighting (IBL).
//!
//! At startup it is "baked" from the skybox (panorama or procedural sky):
//!   1. An environment cubemap (512 per face) with its mip chain.
//!   2. An irradiance cubemap (32 per face): the diffuse light that a
//!      surface receives according to its normal.
//!   3. A prefiltered specular cubemap (256 per face, 8 mips): each mip is the
//!      environment blurred with a GGX lobe of a different roughness.
//!   4. A BRDF LUT (128x128, RG16F): F0 scale and bias according to NdotV and roughness.
//!
//! Everything is generated with render passes (no compute), just like the mipmaps in
//! `texture.rs`. The scene receives it as group(3) (`Ibl::layout` / `Ibl::bind_group`).
//! The heavy lifting is done by ibl.wgsl.

use wgpu::util::DeviceExt;

use crate::texture;

const ENV_SIZE: u32 = 512;
const IRRADIANCE_SIZE: u32 = 32;
const PREFILTER_SIZE: u32 = 256;
/// Roughness levels of the prefiltered specular: mip i <-> roughness i / (N - 1).
/// 256 >> 7 = 2, the last mip of this chain.
const PREFILTER_MIPS: u32 = 8;
const LUT_SIZE: u32 = 128;

/// Linear f16: filterable without extra features.
const CUBE_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rgba16Float;
const LUT_FORMAT: wgpu::TextureFormat = wgpu::TextureFormat::Rg16Float;

/// Where the environment comes from.
pub struct EnvSource<'a> {
    /// Equirectangular panorama (the one from `Sky`). `None` = procedural sky.
    pub panorama: Option<&'a wgpu::TextureView>,
    /// Rotation around Y; the same one the skybox uses, so that reflection and background match.
    pub rotation: f32,
    pub intensity: f32,
    /// Procedural sky colors (only used if there is no panorama).
    pub sky_ambient: [f32; 4],
    pub ground_ambient: [f32; 4],
}

pub struct Ibl {
    /// group(3) de shader.wgsl.
    pub layout: wgpu::BindGroupLayout,
    pub bind_group: wgpu::BindGroup,
}

/// ibl.wgsl uniform (64 bytes). Same order as the shader's `Params`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct Params {
    face: u32,
    size: f32,
    roughness: f32,
    intensity: f32,
    rotation: f32,
    src_size: f32,
    mode: u32,
    pad: u32,
    sky_ambient: [f32; 4],
    ground_ambient: [f32; 4],
}

impl Ibl {
    pub fn new(device: &wgpu::Device, queue: &wgpu::Queue, source: &EnvSource) -> Self {
        let baker = Baker::new(device, queue, source);

        // ---- Stage 1: panorama / sky -> environment cubemap + mips ----
        let env_mips = ENV_SIZE.ilog2() + 1;
        let env = create_cube(device, "ibl env", ENV_SIZE, env_mips);
        {
            let mut encoder = device
                .create_command_encoder(&wgpu::CommandEncoderDescriptor { label: Some("ibl env") });
            for face in 0..6 {
                let params = baker.params(face, ENV_SIZE, 0.0);
                let bind_group = baker.bind_group(source.panorama, None, &params);
                baker.run(&mut encoder, &baker.equirect, &face_view(&env, 0, face), &bind_group);
            }
            for mip in 1..env_mips {
                // Only the previous mip: this way it doesn't coincide with the one being written.
                let previous = cube_view(&env, mip - 1, 1);
                for face in 0..6 {
                    let params = baker.params(face, ENV_SIZE >> mip, 0.0);
                    let bind_group = baker.bind_group(None, Some(&previous), &params);
                    baker.run(&mut encoder, &baker.downsample, &face_view(&env, mip, face), &bind_group);
                }
            }
            queue.submit(Some(encoder.finish()));
        }
        let env_all = cube_view(&env, 0, env_mips);

        // ---- Stage 2: diffuse irradiance ----
        let irradiance = create_cube(device, "ibl irradiance", IRRADIANCE_SIZE, 1);
        {
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ibl irradiance"),
            });
            for face in 0..6 {
                let params = baker.params(face, IRRADIANCE_SIZE, 0.0);
                let bind_group = baker.bind_group(None, Some(&env_all), &params);
                baker.run(
                    &mut encoder,
                    &baker.irradiance,
                    &face_view(&irradiance, 0, face),
                    &bind_group,
                );
            }
            queue.submit(Some(encoder.finish()));
        }

        // ---- Stage 3: prefiltered specular + BRDF LUT ----
        let prefiltered = create_cube(device, "ibl prefiltered", PREFILTER_SIZE, PREFILTER_MIPS);
        let lut = device.create_texture(&wgpu::TextureDescriptor {
            label: Some("ibl brdf lut"),
            size: wgpu::Extent3d {
                width: LUT_SIZE,
                height: LUT_SIZE,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: wgpu::TextureDimension::D2,
            format: LUT_FORMAT,
            usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
            view_formats: &[],
        });
        let lut_view = lut.create_view(&wgpu::TextureViewDescriptor::default());
        {
            let mut encoder = device.create_command_encoder(&wgpu::CommandEncoderDescriptor {
                label: Some("ibl prefilter"),
            });
            for mip in 0..PREFILTER_MIPS {
                let roughness = mip as f32 / (PREFILTER_MIPS - 1) as f32;
                for face in 0..6 {
                    let params = baker.params(face, PREFILTER_SIZE >> mip, roughness);
                    let bind_group = baker.bind_group(None, Some(&env_all), &params);
                    baker.run(
                        &mut encoder,
                        &baker.prefilter,
                        &face_view(&prefiltered, mip, face),
                        &bind_group,
                    );
                }
            }
            let params = baker.params(0, LUT_SIZE, 0.0);
            let bind_group = baker.bind_group(None, None, &params);
            baker.run(&mut encoder, &baker.brdf_lut, &lut_view, &bind_group);
            queue.submit(Some(encoder.finish()));
        }

        // ---- What the scene sees (group 3) ----
        let cube_entry = |binding| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension: wgpu::TextureViewDimension::Cube,
                multisampled: false,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ibl layout"),
            entries: &[
                cube_entry(0), // irradiance
                cube_entry(1), // prefiltered specular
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
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
                    count: None,
                },
            ],
        });
        // Trilinear (the prefiltered one is interpolated between mips) and no repeat.
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("ibl sampler"),
            address_mode_u: wgpu::AddressMode::ClampToEdge,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });
        let irradiance_view = cube_view(&irradiance, 0, 1);
        let prefiltered_view = cube_view(&prefiltered, 0, PREFILTER_MIPS);
        let bind_group = device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ibl bind group"),
            layout: &layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(&irradiance_view),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(&prefiltered_view),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::TextureView(&lut_view),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: wgpu::BindingResource::Sampler(&sampler),
                },
            ],
        });

        Self { layout, bind_group }
    }
}

// ------------------------------------------------------------------ baking

/// Pipelines and resources common to all the baking stages.
struct Baker<'a> {
    device: &'a wgpu::Device,
    layout: wgpu::BindGroupLayout,
    sampler: wgpu::Sampler,
    dummy_2d: wgpu::TextureView,
    dummy_cube: wgpu::TextureView,
    base: Params,
    equirect: wgpu::RenderPipeline,
    downsample: wgpu::RenderPipeline,
    irradiance: wgpu::RenderPipeline,
    prefilter: wgpu::RenderPipeline,
    brdf_lut: wgpu::RenderPipeline,
}

impl<'a> Baker<'a> {
    fn new(device: &'a wgpu::Device, queue: &wgpu::Queue, source: &EnvSource) -> Self {
        let shader = device.create_shader_module(wgpu::include_wgsl!("ibl.wgsl"));

        // A single layout for all the stages: each one uses only what it needs
        // and the rest is filled with 1x1 textures.
        let texture_entry = |binding, view_dimension| wgpu::BindGroupLayoutEntry {
            binding,
            visibility: wgpu::ShaderStages::FRAGMENT,
            ty: wgpu::BindingType::Texture {
                sample_type: wgpu::TextureSampleType::Float { filterable: true },
                view_dimension,
                multisampled: false,
            },
            count: None,
        };
        let layout = device.create_bind_group_layout(&wgpu::BindGroupLayoutDescriptor {
            label: Some("ibl bake layout"),
            entries: &[
                texture_entry(0, wgpu::TextureViewDimension::D2),
                texture_entry(1, wgpu::TextureViewDimension::Cube),
                wgpu::BindGroupLayoutEntry {
                    binding: 2,
                    visibility: wgpu::ShaderStages::FRAGMENT,
                    ty: wgpu::BindingType::Sampler(wgpu::SamplerBindingType::Filtering),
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
        let pipeline_layout = device.create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
            label: Some("ibl bake pipeline layout"),
            bind_group_layouts: &[&layout],
            push_constant_ranges: &[],
        });

        // U repeats (the equirectangular panorama wraps around); on a cubemap
        // the address mode doesn't matter.
        let sampler = device.create_sampler(&wgpu::SamplerDescriptor {
            label: Some("ibl bake sampler"),
            address_mode_u: wgpu::AddressMode::Repeat,
            address_mode_v: wgpu::AddressMode::ClampToEdge,
            address_mode_w: wgpu::AddressMode::ClampToEdge,
            mag_filter: wgpu::FilterMode::Linear,
            min_filter: wgpu::FilterMode::Linear,
            mipmap_filter: wgpu::FilterMode::Linear,
            ..Default::default()
        });

        let dummy_2d = texture::create_solid(device, queue, [0, 0, 0, 255], "ibl dummy 2d");
        let dummy_cube = device
            .create_texture(&wgpu::TextureDescriptor {
                label: Some("ibl dummy cube"),
                size: wgpu::Extent3d {
                    width: 1,
                    height: 1,
                    depth_or_array_layers: 6,
                },
                mip_level_count: 1,
                sample_count: 1,
                dimension: wgpu::TextureDimension::D2,
                format: CUBE_FORMAT,
                usage: wgpu::TextureUsages::TEXTURE_BINDING,
                view_formats: &[],
            })
            .create_view(&wgpu::TextureViewDescriptor {
                dimension: Some(wgpu::TextureViewDimension::Cube),
                ..Default::default()
            });

        let make = |entry: &str, format: wgpu::TextureFormat| {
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
                    targets: &[Some(format.into())],
                }),
                primitive: Default::default(),
                depth_stencil: None,
                multisample: Default::default(),
                multiview: None,
                cache: None,
            })
        };

        let base = Params {
            face: 0,
            size: 0.0,
            roughness: 0.0,
            intensity: source.intensity,
            rotation: source.rotation,
            src_size: ENV_SIZE as f32,
            mode: u32::from(source.panorama.is_some()),
            pad: 0,
            sky_ambient: source.sky_ambient,
            ground_ambient: source.ground_ambient,
        };

        Self {
            device,
            sampler,
            dummy_2d,
            dummy_cube,
            base,
            equirect: make("fs_equirect", CUBE_FORMAT),
            downsample: make("fs_downsample", CUBE_FORMAT),
            irradiance: make("fs_irradiance", CUBE_FORMAT),
            prefilter: make("fs_prefilter", CUBE_FORMAT),
            brdf_lut: make("fs_brdf_lut", LUT_FORMAT),
            layout,
        }
    }

    fn params(&self, face: u32, size: u32, roughness: f32) -> Params {
        Params {
            face,
            size: size as f32,
            roughness,
            ..self.base
        }
    }

    /// One uniform per pass: `queue.write_buffer` on a shared one
    /// would leave all the encoder's passes with the last value.
    fn bind_group(
        &self,
        equirect: Option<&wgpu::TextureView>,
        cube: Option<&wgpu::TextureView>,
        params: &Params,
    ) -> wgpu::BindGroup {
        let uniform = self.device.create_buffer_init(&wgpu::util::BufferInitDescriptor {
            label: Some("ibl params"),
            contents: bytemuck::bytes_of(params),
            usage: wgpu::BufferUsages::UNIFORM,
        });
        self.device.create_bind_group(&wgpu::BindGroupDescriptor {
            label: Some("ibl bake bind group"),
            layout: &self.layout,
            entries: &[
                wgpu::BindGroupEntry {
                    binding: 0,
                    resource: wgpu::BindingResource::TextureView(equirect.unwrap_or(&self.dummy_2d)),
                },
                wgpu::BindGroupEntry {
                    binding: 1,
                    resource: wgpu::BindingResource::TextureView(cube.unwrap_or(&self.dummy_cube)),
                },
                wgpu::BindGroupEntry {
                    binding: 2,
                    resource: wgpu::BindingResource::Sampler(&self.sampler),
                },
                wgpu::BindGroupEntry {
                    binding: 3,
                    resource: uniform.as_entire_binding(),
                },
            ],
        })
    }

    /// A pass that draws the full-screen triangle onto `target`.
    fn run(
        &self,
        encoder: &mut wgpu::CommandEncoder,
        pipeline: &wgpu::RenderPipeline,
        target: &wgpu::TextureView,
        bind_group: &wgpu::BindGroup,
    ) {
        let mut pass = encoder.begin_render_pass(&wgpu::RenderPassDescriptor {
            label: Some("ibl pass"),
            color_attachments: &[Some(wgpu::RenderPassColorAttachment {
                view: target,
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
        pass.set_pipeline(pipeline);
        pass.set_bind_group(0, bind_group, &[]);
        pass.draw(0..3, 0..1);
    }
}

// ------------------------------------------------------------------ cubemaps

fn create_cube(device: &wgpu::Device, label: &str, size: u32, mips: u32) -> wgpu::Texture {
    device.create_texture(&wgpu::TextureDescriptor {
        label: Some(label),
        size: wgpu::Extent3d {
            width: size,
            height: size,
            depth_or_array_layers: 6,
        },
        mip_level_count: mips,
        sample_count: 1,
        dimension: wgpu::TextureDimension::D2,
        format: CUBE_FORMAT,
        usage: wgpu::TextureUsages::TEXTURE_BINDING | wgpu::TextureUsages::RENDER_ATTACHMENT,
        view_formats: &[],
    })
}

/// Cubemap view with `mip_count` levels starting from `base_mip`.
fn cube_view(texture: &wgpu::Texture, base_mip: u32, mip_count: u32) -> wgpu::TextureView {
    texture.create_view(&wgpu::TextureViewDescriptor {
        label: Some("ibl cube view"),
        dimension: Some(wgpu::TextureViewDimension::Cube),
        base_mip_level: base_mip,
        mip_level_count: Some(mip_count),
        base_array_layer: 0,
        array_layer_count: Some(6),
        ..Default::default()
    })
}

/// 2D view of a single face and a single mip: what can be used as a target.
fn face_view(texture: &wgpu::Texture, mip: u32, face: u32) -> wgpu::TextureView {
    texture.create_view(&wgpu::TextureViewDescriptor {
        label: Some("ibl face view"),
        dimension: Some(wgpu::TextureViewDimension::D2),
        base_mip_level: mip,
        mip_level_count: Some(1),
        base_array_layer: face,
        array_layer_count: Some(1),
        ..Default::default()
    })
}
