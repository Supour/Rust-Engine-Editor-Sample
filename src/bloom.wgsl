// Bloom via downsample chain ("dual filter" style):
//   prefilter: HDR -> 1/2 resolution, soft threshold + Karis average (no fireflies).
//   down:      each level at half the previous one (5 bilinear taps).
//   up:        3x3 tent from the smaller level, ADDED onto the larger level (additive blend).
// The result (level 0, half res) is added by post.wgsl before tone mapping.

// Below this brightness (linear HDR) there is no bloom; the knee smooths the transition.
const THRESHOLD: f32 = 1.0;
const KNEE: f32 = 0.5;
const MAX_VALUE: f32 = 64.0;

@group(0) @binding(0) var src: texture_2d<f32>;
@group(0) @binding(1) var samp: sampler;

struct VOut {
    @builtin(position) position: vec4<f32>,
    @location(0) uv: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> VOut {
    let x = f32((i << 1u) & 2u);
    let y = f32(i & 2u);
    var out: VOut;
    out.position = vec4<f32>(x * 2.0 - 1.0, y * 2.0 - 1.0, 0.0, 1.0);
    out.uv = vec2<f32>(x, 1.0 - y);
    return out;
}

fn luma(c: vec3<f32>) -> f32 {
    return dot(c, vec3<f32>(0.2126, 0.7152, 0.0722));
}

fn load_src(uv: vec2<f32>) -> vec3<f32> {
    return min(textureSampleLevel(src, samp, uv, 0.0).rgb, vec3<f32>(MAX_VALUE));
}

fn soft_threshold(c: vec3<f32>) -> vec3<f32> {
    let brightness = max(c.r, max(c.g, c.b));
    var soft = clamp(brightness - THRESHOLD + KNEE, 0.0, 2.0 * KNEE);
    soft = soft * soft / (4.0 * KNEE + 1e-4);
    let contribution = max(soft, brightness - THRESHOLD) / max(brightness, 1e-4);
    return c * contribution;
}

@fragment
fn fs_prefilter(in: VOut) -> @location(0) vec4<f32> {
    let t = 1.0 / vec2<f32>(textureDimensions(src));
    let a = soft_threshold(load_src(in.uv + t * vec2<f32>(-1.0, -1.0)));
    let b = soft_threshold(load_src(in.uv + t * vec2<f32>( 1.0, -1.0)));
    let c = soft_threshold(load_src(in.uv + t * vec2<f32>(-1.0,  1.0)));
    let d = soft_threshold(load_src(in.uv + t * vec2<f32>( 1.0,  1.0)));
    // Karis average: very bright pixels weigh less and don't flicker.
    let wa = 1.0 / (1.0 + luma(a));
    let wb = 1.0 / (1.0 + luma(b));
    let wc = 1.0 / (1.0 + luma(c));
    let wd = 1.0 / (1.0 + luma(d));
    let color = (a * wa + b * wb + c * wc + d * wd) / (wa + wb + wc + wd);
    return vec4<f32>(color, 1.0);
}

@fragment
fn fs_down(in: VOut) -> @location(0) vec4<f32> {
    let t = 1.0 / vec2<f32>(textureDimensions(src));
    var color = load_src(in.uv) * 0.5;
    color += load_src(in.uv + t * vec2<f32>(-1.0, -1.0)) * 0.125;
    color += load_src(in.uv + t * vec2<f32>( 1.0, -1.0)) * 0.125;
    color += load_src(in.uv + t * vec2<f32>(-1.0,  1.0)) * 0.125;
    color += load_src(in.uv + t * vec2<f32>( 1.0,  1.0)) * 0.125;
    return vec4<f32>(color, 1.0);
}

@fragment
fn fs_up(in: VOut) -> @location(0) vec4<f32> {
    let t = 1.0 / vec2<f32>(textureDimensions(src));
    var color = load_src(in.uv) * 4.0;
    color += load_src(in.uv + t * vec2<f32>(-1.0,  0.0)) * 2.0;
    color += load_src(in.uv + t * vec2<f32>( 1.0,  0.0)) * 2.0;
    color += load_src(in.uv + t * vec2<f32>( 0.0, -1.0)) * 2.0;
    color += load_src(in.uv + t * vec2<f32>( 0.0,  1.0)) * 2.0;
    color += load_src(in.uv + t * vec2<f32>(-1.0, -1.0));
    color += load_src(in.uv + t * vec2<f32>( 1.0, -1.0));
    color += load_src(in.uv + t * vec2<f32>(-1.0,  1.0));
    color += load_src(in.uv + t * vec2<f32>( 1.0,  1.0));
    // Added onto the larger level (additive blend): the 0.55 keeps the sum of levels from saturating.
    return vec4<f32>(color * (0.55 / 16.0), 0.0);
}