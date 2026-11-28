// Sun shafts (god rays) in screen space, two half-resolution passes:
//   1) fs_mask: marks the sky (depth 0) with a lobe around the sun. Geometry
//      stays at zero, so its silhouettes cut the light and the shafts appear.
//   2) fs_blur: blurs that mask radially toward the sun position.
// The composite adds the result in linear, before exposure, so that bloom and
// auto exposure act on the shafts too.

struct Rays {
    /// Sun position in screen UV (may fall outside 0..1).
    sun_screen: vec2<f32>,
    /// Final intensity; 0 when the sun is behind the camera or below the horizon.
    strength: f32,
    /// Width of the lobe around the sun, already in screen units with the aspect ratio applied.
    lobe: f32,
};

@group(0) @binding(0) var hdr_tex: texture_2d<f32>;
@group(0) @binding(1) var scene_depth: texture_depth_2d;
@group(0) @binding(2) var<uniform> rays: Rays;
@group(0) @binding(3) var linear_samp: sampler;
@group(0) @binding(4) var mask_tex: texture_2d<f32>;

const SAMPLES: i32 = 24;
/// Light falloff along the ray: the closer to the pixel, the more it weighs.
const DECAY: f32 = 0.965;
/// How much of the path toward the sun the blur covers (1 = up to the disc).
const DENSITY: f32 = 0.92;
/// Radiance cap: the sun disc is much brighter than the neighboring sky and would saturate
/// the fog; with the cap the shaft looks like a warm veil instead of a white smear.
const MAX_RADIANCE: f32 = 6.0;

// Full-screen triangle (same as the rest of the post passes).
@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let x = f32((i << 1u) & 2u);
    let y = f32(i & 2u);
    return vec4<f32>(x * 2.0 - 1.0, y * 2.0 - 1.0, 0.0, 1.0);
}

fn noise(p: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

@fragment
fn fs_mask(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    // This pass runs at HALF resolution: its dimensions come from `mask_tex`, which in this pass
    // binds the output texture (same resolution). From the HDR and depth, the pixel equivalent
    // at full resolution is read (point sampling, enough for a silhouette).
    let out_dims = max(vec2<f32>(textureDimensions(mask_tex)), vec2<f32>(1.0));
    let hdr_dims = vec2<i32>(textureDimensions(hdr_tex));
    let uv = frag.xy / out_dims;
    let max_pixel = hdr_dims - vec2<i32>(1, 1);
    let pixel = clamp(vec2<i32>(uv * vec2<f32>(hdr_dims)), vec2<i32>(0), max_pixel);
    // Geometry in front: it blocks the sun, the mask is zero and the blur leaves the silhouette.
    if (textureLoad(scene_depth, pixel, 0) > 0.0) {
        return vec4<f32>(0.0);
    }
    let aspect = f32(hdr_dims.x) / f32(max(hdr_dims.y, 1));
    let offset = (uv - rays.sun_screen) * vec2<f32>(aspect, 1.0);
    let lobe = exp(-dot(offset, offset) / max(rays.lobe, 1e-4));
    // A low floor keeps some veil across the whole sky: the rays reach far from the disc.
    let veil = 0.10 + 0.90 * lobe;
    let radiance = min(textureLoad(hdr_tex, pixel, 0).rgb, vec3<f32>(MAX_RADIANCE));
    return vec4<f32>(radiance * (rays.strength * veil), 0.0);
}

@fragment
fn fs_blur(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<f32>(textureDimensions(mask_tex));
    let uv = frag.xy / dims;
    let delta = (uv - rays.sun_screen) * (DENSITY / f32(SAMPLES));
    // Per-pixel jitter: breaks up the regular sampling bands.
    var sample_uv = uv - delta * noise(frag.xy);
    var sum = vec3<f32>(0.0);
    var weight_sum = 0.0;
    var illumination = 1.0;
    for (var i = 0; i < SAMPLES; i = i + 1) {
        sample_uv = sample_uv - delta;
        sum += textureSampleLevel(mask_tex, linear_samp, sample_uv, 0.0).rgb * illumination;
        weight_sum += illumination;
        illumination = illumination * DECAY;
    }
    return vec4<f32>(sum / max(weight_sum, 1e-4), 1.0);
}
