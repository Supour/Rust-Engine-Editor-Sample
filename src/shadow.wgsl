// Depth-only shader for directional shadows. Runs no PBR and writes no color.

struct ShadowFrame {
    light_view_proj: mat4x4<f32>,
};

struct Material {
    base_color: vec4<f32>,
    emissive: vec4<f32>,
    params: vec4<f32>, // w = alpha cutoff
    flags: vec4<f32>,  // x = alpha mode
};

struct Object {
    model: mat4x4<f32>,
    normal_matrix: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> shadow_frame: ShadowFrame;
@group(1) @binding(0) var<uniform> material: Material;
@group(1) @binding(1) var base_color_tex: texture_2d<f32>;
@group(1) @binding(6) var material_sampler: sampler;
@group(2) @binding(0) var<uniform> object: Object;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_shadow(input: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    let world = object.model * vec4<f32>(input.position, 1.0);
    out.clip_position = shadow_frame.light_view_proj * world;
    out.uv = input.uv;
    return out;
}

// GPU instancing variant (same as `vs_instanced` in shader.wgsl): the model matrix
// arrives per instance (locations 3..6) instead of being read from the `object` uniform. With this, the
// thousands of copies of the same mesh are drawn into the shadow map with ONE single draw call.
struct InstanceInput {
    @location(3) model_0: vec4<f32>,
    @location(4) model_1: vec4<f32>,
    @location(5) model_2: vec4<f32>,
    @location(6) model_3: vec4<f32>,
};

@vertex
fn vs_shadow_instanced(input: VertexInput, inst: InstanceInput) -> VertexOutput {
    var out: VertexOutput;
    let model = mat4x4<f32>(inst.model_0, inst.model_1, inst.model_2, inst.model_3);
    let world = model * vec4<f32>(input.position, 1.0);
    out.clip_position = shadow_frame.light_view_proj * world;
    out.uv = input.uv;
    return out;
}

@fragment
fn fs_shadow(input: VertexOutput) {
    // MASK keeps the holes of leaves, grilles and cards. BLEND does not enter the pass.
    if (material.flags.x > 0.5 && material.flags.x < 1.5) {
        let alpha = textureSample(base_color_tex, material_sampler, input.uv).a * material.base_color.a;
        if (alpha < material.params.w) {
            discard;
        }
    }
}
