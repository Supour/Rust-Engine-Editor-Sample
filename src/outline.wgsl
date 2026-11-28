// Mask of the selected objects: each one writes its id (1..=255) instead
// of a 1, thanks to the blend constant. The pipeline's depth test only allows
// writing the fragments that match the final visible depth of the scene.
// post.wgsl draws the outer border of each silhouette and the seam between two objects.

struct Frame {
    view_proj: mat4x4<f32>,
};

struct Material {
    base_color: vec4<f32>,
    emissive: vec4<f32>,
    params: vec4<f32>,
    flags: vec4<f32>,
};

struct Object {
    model: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> frame: Frame;
@group(1) @binding(0) var<uniform> material: Material;
@group(1) @binding(1) var base_color_tex: texture_2d<f32>;
@group(1) @binding(6) var material_sampler: sampler;
@group(2) @binding(0) var<uniform> object: Object;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_mask(input: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    let world = object.model * vec4<f32>(input.position, 1.0);
    out.clip_position = frame.view_proj * world;
    out.uv = input.uv;
    return out;
}

@fragment
fn fs_mask(input: VertexOutput) -> @location(0) f32 {
    // Keeps the holes of glTF alpha-mask materials (leaves, grilles, etc.).
    if (material.flags.x > 0.5 && material.flags.x < 1.5) {
        let alpha = textureSample(base_color_tex, material_sampler, input.uv).a * material.base_color.a;
        if (alpha < material.params.w) {
            discard;
        }
    }
    return 1.0;
}
