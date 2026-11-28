// Skybox: full-screen triangle on the far plane.
// Reconstructs the view direction of each pixel with the inverse of view_proj
// and returns linear HDR color (tone mapping is done by post.wgsl).
//
// Two modes (sky.mode):
//   0 = procedural sky: gradient based on sky_ambient / ground_ambient,
//       so the background matches the ambient light in shader.wgsl.
//   1 = equirectangular panorama (linear Rgba16Float).
//
// This shader reads only the FrameUniform prefix (now 400 bytes in main.rs).

struct Frame {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    sun_dir: vec4<f32>,
    sun_color: vec4<f32>,
    sky_ambient: vec4<f32>,
    ground_ambient: vec4<f32>,
    inv_view_proj: mat4x4<f32>,
};

struct Sky {
    intensity: f32,
    rotation: f32, // panorama rotation around Y, in radians
    mode: u32,
    pad: u32,
};

@group(0) @binding(0) var<uniform> frame: Frame;

@group(1) @binding(0) var sky_tex: texture_2d<f32>;
@group(1) @binding(1) var sky_samp: sampler;
@group(1) @binding(2) var<uniform> sky: Sky;

const PI: f32 = 3.14159265359;

struct VOut {
    @builtin(position) pos: vec4<f32>,
    @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> VOut {
    let x = f32((i << 1u) & 2u);
    let y = f32(i & 2u);
    let ndc = vec2<f32>(x * 2.0 - 1.0, y * 2.0 - 1.0);
    var o: VOut;
    // z = 0.0 is the far plane in reverse-Z.
    o.pos = vec4<f32>(ndc, 0.0, 1.0);
    o.ndc = ndc;
    return o;
}

fn rotate_y(d: vec3<f32>, angle: f32) -> vec3<f32> {
    let c = cos(angle);
    let s = sin(angle);
    return vec3<f32>(c * d.x - s * d.z, d.y, s * d.x + c * d.z);
}

fn procedural_sky(d: vec3<f32>) -> vec3<f32> {
    let up = d.y;
    let zenith = frame.sky_ambient.rgb * 1.2;
    let horizon = frame.sky_ambient.rgb * 2.0 + vec3<f32>(0.04);
    let ground = frame.ground_ambient.rgb;

    // Lighter toward the horizon; pow() concentrates the gradient near it.
    let sky_color = mix(horizon, zenith, pow(clamp(up, 0.0, 1.0), 0.4));
    var color = mix(sky_color, ground, 1.0 - smoothstep(-0.2, 0.0, up));

    // Sun disc in the direction of the directional light. With SUN_INTENSITY = 0
    // (sun_color.w) nothing is visible.
    let sun_cos = dot(d, frame.sun_dir.xyz);
    let disc = smoothstep(0.9996, 0.9998, sun_cos);
    let glow = pow(max(sun_cos, 0.0), 256.0) * 0.15;
    let above_horizon = smoothstep(-0.02, 0.02, up);
    color += frame.sun_color.rgb * frame.sun_color.w * (disc * 20.0 + glow) * above_horizon;

    return color;
}

// Equirectangular: the image center looks toward -Z; u grows toward +X
// (not mirrored, seen from inside the sphere); v = 0 at the top.
fn panorama(d: vec3<f32>) -> vec3<f32> {
    let r = rotate_y(d, sky.rotation);
    let u = atan2(r.x, -r.z) * (0.5 / PI) + 0.5;
    let v = acos(clamp(r.y, -1.0, 1.0)) / PI;
    // Explicit level 0: atan2 jumps at the seam and the automatic derivatives
    // would pick a tiny mip (a visible line).
    return textureSampleLevel(sky_tex, sky_samp, vec2<f32>(u, v), 0.0).rgb;
}

struct SkyFragmentOutput {
    @location(0) color: vec4<f32>,
    @location(1) ssr_material: vec4<f32>,
};

@fragment
fn fs_main(in: VOut) -> SkyFragmentOutput {
    // Near-plane point (z = 1 in reverse-Z) -> world. Avoids unprojecting
    // infinity (w = 0) and the direction comes from subtracting the camera position.
    let p = frame.inv_view_proj * vec4<f32>(in.ndc, 1.0, 1.0);
    let dir = normalize(p.xyz / p.w - frame.camera_pos.xyz);

    var color: vec3<f32>;
    if (sky.mode == 1u) {
        color = panorama(dir);
    } else {
        color = procedural_sky(dir);
    }
    var out: SkyFragmentOutput;
    // alpha = 0 marks "background with no geometry": glass with transmission uses it to
    // replace the sky with the refracted environment. post.wgsl and bloom ignore alpha.
    out.color = vec4<f32>(color * sky.intensity, 0.0);
    out.ssr_material = vec4<f32>(0.04, 0.04, 0.04, 1.0);
    return out;
}