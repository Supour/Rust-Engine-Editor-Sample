// IBL baking (runs only once at startup). A single module with one
// fragment per stage; all of them draw a full-screen triangle onto a
// cubemap face (or onto the LUT):
//
//   fs_equirect   equirectangular panorama (or procedural sky) -> cubemap face
//   fs_downsample mip N of a face from mip N-1
//   fs_irradiance diffuse convolution (cosine): the output already includes the 1/π,
//                 so the scene shader only multiplies by the albedo
//   fs_prefilter  GGX specular convolution, one roughness level per mip
//   fs_brdf_lut   BRDF LUT (F0 scale and bias) by NdotV and roughness
//
// Face order (wgpu's): +X, -X, +Y, -Y, +Z, -Z.

struct Params {
    face: u32,
    size: f32,       // target side in pixels
    roughness: f32,  // solo fs_prefilter
    intensity: f32,  // fs_equirect only
    rotation: f32,   // panorama rotation around Y (same as sky.wgsl)
    src_size: f32,   // side of mip 0 of the environment cubemap
    mode: u32,       // 0 = procedural sky, 1 = panorama
    pad: u32,
    sky_ambient: vec4<f32>,
    ground_ambient: vec4<f32>,
};

@group(0) @binding(0) var equirect: texture_2d<f32>;
@group(0) @binding(1) var env_cube: texture_cube<f32>;
@group(0) @binding(2) var samp: sampler;
@group(0) @binding(3) var<uniform> params: Params;

const PI: f32 = 3.14159265359;
const SUPERSAMPLE: u32 = 4u;           // 4x4 samples per texel when going from equirect to cube
const IRRADIANCE_SAMPLES: u32 = 512u;
const PREFILTER_SAMPLES: u32 = 512u;
const LUT_SAMPLES: u32 = 512u;
const HALF_MAX: f32 = 60000.0;

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let x = f32((i << 1u) & 2u);
    let y = f32(i & 2u);
    return vec4<f32>(x * 2.0 - 1.0, y * 2.0 - 1.0, 0.0, 1.0);
}

// ---------------------------------------------------------------- utilities

// Direction corresponding to point `uv` (0..1, v pointing down) of a face.
// It is the standard cubemap table (the same one the hardware uses when sampling).
fn face_dir(face: u32, uv: vec2<f32>) -> vec3<f32> {
    let sc = uv.x * 2.0 - 1.0;
    let tc = uv.y * 2.0 - 1.0;
    var d: vec3<f32>;
    switch face {
        case 0u: { d = vec3<f32>(1.0, -tc, -sc); }
        case 1u: { d = vec3<f32>(-1.0, -tc, sc); }
        case 2u: { d = vec3<f32>(sc, 1.0, tc); }
        case 3u: { d = vec3<f32>(sc, -1.0, -tc); }
        case 4u: { d = vec3<f32>(sc, -tc, 1.0); }
        default: { d = vec3<f32>(-sc, -tc, -1.0); }
    }
    return normalize(d);
}

fn rotate_y(d: vec3<f32>, angle: f32) -> vec3<f32> {
    let c = cos(angle);
    let s = sin(angle);
    return vec3<f32>(c * d.x - s * d.z, d.y, s * d.x + c * d.z);
}

// Same equirectangular projection as sky.wgsl.
fn panorama_sample(d: vec3<f32>) -> vec3<f32> {
    let r = rotate_y(d, params.rotation);
    let u = atan2(r.x, -r.z) * (0.5 / PI) + 0.5;
    let v = acos(clamp(r.y, -1.0, 1.0)) / PI;
    return textureSampleLevel(equirect, samp, vec2<f32>(u, v), 0.0).rgb;
}

// Same gradient as procedural_sky() in sky.wgsl, WITHOUT the sun disc:
// the sun already lights as a direct light and counting it here would duplicate it.
// Keep in sync with sky.wgsl.
fn procedural_env(d: vec3<f32>) -> vec3<f32> {
    let up = d.y;
    let zenith = params.sky_ambient.rgb * 1.2;
    let horizon = params.sky_ambient.rgb * 2.0 + vec3<f32>(0.04);
    let ground = params.ground_ambient.rgb;
    let sky_color = mix(horizon, zenith, pow(clamp(up, 0.0, 1.0), 0.4));
    return mix(sky_color, ground, 1.0 - smoothstep(-0.2, 0.0, up));
}

fn hammersley(i: u32, n: u32) -> vec2<f32> {
    return vec2<f32>(f32(i) / f32(n), f32(reverseBits(i)) * 2.3283064365386963e-10);
}

// Orthonormal basis with `n` as the third axis (columns: tangent, bitangent, normal).
fn tangent_basis(n: vec3<f32>) -> mat3x3<f32> {
    let up = select(vec3<f32>(0.0, 1.0, 0.0), vec3<f32>(1.0, 0.0, 0.0), abs(n.y) > 0.999);
    let t = normalize(cross(up, n));
    let b = cross(n, t);
    return mat3x3<f32>(t, b, n);
}

// GGX half vector in tangent space (n = +Z). `a` = alpha = roughness².
fn importance_sample_ggx(xi: vec2<f32>, a: f32) -> vec3<f32> {
    let phi = 2.0 * PI * xi.x;
    let cos_t = sqrt((1.0 - xi.y) / (1.0 + (a * a - 1.0) * xi.y));
    let sin_t = sqrt(max(1.0 - cos_t * cos_t, 0.0));
    return vec3<f32>(sin_t * cos(phi), sin_t * sin(phi), cos_t);
}

// Identical to those in shader.wgsl (a = alpha).
fn distribution_ggx(n_dot_h: f32, a: f32) -> f32 {
    let a2 = a * a;
    let d = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / (PI * d * d);
}

fn visibility_smith_ggx(n_dot_v: f32, n_dot_l: f32, a: f32) -> f32 {
    let a2 = a * a;
    let gv = n_dot_l * sqrt(n_dot_v * n_dot_v * (1.0 - a2) + a2);
    let gl = n_dot_v * sqrt(n_dot_l * n_dot_l * (1.0 - a2) + a2);
    return 0.5 / max(gv + gl, 1e-5);
}

// ---------------------------------------------------------------- stages

@fragment
fn fs_equirect(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
    var color = vec3<f32>(0.0);
    if (params.mode == 1u) {
        // A 4K panorama has more pixels than a 512 face: averaging
        // several samples per texel avoids aliasing (and bright sun spots).
        let n = f32(SUPERSAMPLE);
        for (var j = 0u; j < SUPERSAMPLE; j++) {
            for (var i = 0u; i < SUPERSAMPLE; i++) {
                let offset = (vec2<f32>(f32(i), f32(j)) + 0.5) / n - 0.5;
                let uv = (p.xy + offset) / params.size;
                color += panorama_sample(face_dir(params.face, uv));
            }
        }
        color = color / (n * n);
    } else {
        color = procedural_env(face_dir(params.face, p.xy / params.size));
    }
    return vec4<f32>(min(color * params.intensity, vec3<f32>(HALF_MAX)), 1.0);
}

// A bilinear tap right at the center of the destination texel falls on the shared corner of
// 4 texels of the previous level: it is a 2x2 box filter.
@fragment
fn fs_downsample(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
    let dir = face_dir(params.face, p.xy / params.size);
    return textureSampleLevel(env_cube, samp, dir, 0.0);
}

// Importance sampling with pdf = cosθ/π. Each sample reads an environment mip
// according to its solid angle ("filtered importance sampling"): no noise or
// bright spots with few samples.
@fragment
fn fs_irradiance(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
    let n = face_dir(params.face, p.xy / params.size);
    let basis = tangent_basis(n);
    let omega_p = 4.0 * PI / (6.0 * params.src_size * params.src_size);

    var sum = vec3<f32>(0.0);
    for (var i = 0u; i < IRRADIANCE_SAMPLES; i++) {
        let xi = hammersley(i, IRRADIANCE_SAMPLES);
        let phi = 2.0 * PI * xi.x;
        let cos_t = sqrt(1.0 - xi.y);
        let sin_t = sqrt(xi.y);
        let l = basis * vec3<f32>(sin_t * cos(phi), sin_t * sin(phi), cos_t);

        let pdf = cos_t / PI;
        let omega_s = 1.0 / (f32(IRRADIANCE_SAMPLES) * pdf + 1e-6);
        let lod = max(0.5 * log2(omega_s / omega_p) + 1.0, 0.0);
        sum += textureSampleLevel(env_cube, samp, l, lod).rgb;
    }
    // With cosine sampling, E/π is simply the mean of the radiance.
    return vec4<f32>(sum / f32(IRRADIANCE_SAMPLES), 1.0);
}

// Usual approximation: n = v = r. Higher mips correspond to more roughness.
@fragment
fn fs_prefilter(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
    let n = face_dir(params.face, p.xy / params.size);

    if (params.roughness < 0.001) {
        // Mirror: the environment itself, at the mip that matches this resolution.
        let lod = log2(params.src_size / params.size);
        return vec4<f32>(textureSampleLevel(env_cube, samp, n, lod).rgb, 1.0);
    }

    let a = params.roughness * params.roughness;
    let basis = tangent_basis(n);
    let omega_p = 4.0 * PI / (6.0 * params.src_size * params.src_size);

    var sum = vec3<f32>(0.0);
    var weight = 0.0;
    for (var i = 0u; i < PREFILTER_SAMPLES; i++) {
        let xi = hammersley(i, PREFILTER_SAMPLES);
        let h = basis * importance_sample_ggx(xi, a);
        let l = 2.0 * dot(n, h) * h - n;
        let n_dot_l = dot(n, l);
        if (n_dot_l > 0.0) {
            // pdf = D·(n·h) / (4·(v·h)); with v = n it becomes D / 4.
            let n_dot_h = dot(n, h);
            let pdf = distribution_ggx(n_dot_h, a) * 0.25;
            let omega_s = 1.0 / (f32(PREFILTER_SAMPLES) * pdf + 1e-4);
            let lod = max(0.5 * log2(omega_s / omega_p) + 1.0, 0.0);
            sum += textureSampleLevel(env_cube, samp, l, lod).rgb * n_dot_l;
            weight += n_dot_l;
        }
    }
    return vec4<f32>(sum / max(weight, 1e-4), 1.0);
}

// x = NdotV, y = perceptual roughness. Result: (A, B) with
//   ambient_specular = prefiltered · (F0·A + B).
// Uses the same correlated Smith-GGX visibility as shader.wgsl.
@fragment
fn fs_brdf_lut(@builtin(position) p: vec4<f32>) -> @location(0) vec4<f32> {
    let n_dot_v = max(p.x / params.size, 1e-3);
    let roughness = p.y / params.size;
    let a = roughness * roughness;
    let v = vec3<f32>(sqrt(1.0 - n_dot_v * n_dot_v), 0.0, n_dot_v);

    var acc = vec2<f32>(0.0);
    for (var i = 0u; i < LUT_SAMPLES; i++) {
        let xi = hammersley(i, LUT_SAMPLES);
        let h = importance_sample_ggx(xi, a);
        let l = 2.0 * dot(v, h) * h - v;
        let n_dot_l = l.z;
        let n_dot_h = h.z;
        let v_dot_h = dot(v, h);
        if (n_dot_l > 0.0 && n_dot_h > 0.0) {
            let vis = visibility_smith_ggx(n_dot_v, n_dot_l, a);
            let g_vis = 4.0 * vis * n_dot_l * v_dot_h / n_dot_h;
            let fc = pow(clamp(1.0 - v_dot_h, 0.0, 1.0), 5.0);
            acc += vec2<f32>((1.0 - fc) * g_vis, fc * g_vis);
        }
    }
    return vec4<f32>(acc / f32(LUT_SAMPLES), 0.0, 1.0);
}
