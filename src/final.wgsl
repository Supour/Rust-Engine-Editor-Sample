// Last pass: FXAA and dithering on the already tone-mapped image (LDR, gamma 2.2).
// Doing it here lets post.wgsl sample the bloom only once per pixel instead of
// five times (once per FXAA sample).

struct Post {
    exposure: f32,
    mode: u32,
    output_width: u32,
    output_height: u32,
    selection_enabled: u32,
    fxaa_enabled: u32,
    // bit 0 = dithering, bit 1 = vignette, bit 2 = bloom
    effects: u32,
    bloom_intensity: f32,
    vignette: f32,
    ssao_strength: f32,
    ssao_radius: f32,
    ssao_enabled: u32,
    ssao_quality: u32,
    ssr_enabled: u32,
    ssr_quality: u32,
    _pad0: u32,
    view_proj: mat4x4<f32>,
    inv_view_proj: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> post: Post;
/// LDR image encoded in gamma 2.2 (Rgba8Unorm), same resolution as the window.
@group(0) @binding(1) var ldr_tex: texture_2d<f32>;

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let x = f32((i << 1u) & 2u);
    let y = f32(i & 2u);
    return vec4<f32>(x * 2.0 - 1.0, y * 2.0 - 1.0, 0.0, 1.0);
}

fn luma(color: vec3<f32>) -> f32 {
    return dot(color, vec3(0.299, 0.587, 0.114));
}

// Interleaved gradient noise (Jimenez): cheap and free of visible patterns.
fn interleaved_noise(p: vec2<f32>) -> f32 {
    return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

fn ldr_at(pixel: vec2<i32>, dims: vec2<i32>) -> vec3<f32> {
    return textureLoad(ldr_tex, clamp(pixel, vec2<i32>(0), dims - vec2<i32>(1)), 0).rgb;
}

@fragment
fn fs_main(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(ldr_tex));
    let pixel = clamp(vec2<i32>(frag.xy), vec2<i32>(0), dims - vec2<i32>(1));
    var color = ldr_at(pixel, dims);

    // Light 5-tap FXAA: detects local contrast and smooths perpendicular
    // to the dominant gradient. Works in the encoded space, which is where
    // perceptual contrast matches what the eye sees.
    if (post.fxaa_enabled != 0u && dims.x > 2 && dims.y > 2) {
        let north = ldr_at(pixel + vec2<i32>(0, -1), dims);
        let south = ldr_at(pixel + vec2<i32>(0, 1), dims);
        let west = ldr_at(pixel + vec2<i32>(-1, 0), dims);
        let east = ldr_at(pixel + vec2<i32>(1, 0), dims);

        let lc = luma(color);
        let ln = luma(north);
        let ls = luma(south);
        let lw = luma(west);
        let le = luma(east);
        let local_min = min(lc, min(min(ln, ls), min(lw, le)));
        let local_max = max(lc, max(max(ln, ls), max(lw, le)));
        let contrast = local_max - local_min;
        let threshold = max(0.035, local_max * 0.10);
        if (contrast >= threshold) {
            let gradient_x = abs(le - lw);
            let gradient_y = abs(ls - ln);
            let filtered = select((east + west) * 0.5, (north + south) * 0.5, gradient_x > gradient_y);
            let blend = clamp((contrast - threshold) / max(local_max, 0.08), 0.0, 0.65);
            color = mix(color, filtered, blend);
        }
    }

    // Triangular dithering of ±1 level (8 bits) in the encoded space: removes the
    // banding in the sky and gradients. Converted back to linear so the sRGB
    // swapchain does the final encoding.
    if ((post.effects & 1u) != 0u) {
        let noise = interleaved_noise(frag.xy) + interleaved_noise(frag.xy + vec2<f32>(47.0, 17.0)) - 1.0;
        color = clamp(color + vec3<f32>(noise / 255.0), vec3<f32>(0.0), vec3<f32>(1.0));
    }

    return vec4<f32>(pow(color, vec3<f32>(2.2)), 1.0);
}
