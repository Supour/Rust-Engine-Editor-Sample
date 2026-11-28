// Low-cost post-processing in three passes:
//   1) fs_ao        : ambient occlusion at HALF resolution (4× fewer pixels to evaluate).
//   2) fs_ssr       : screen-space reflections at HALF resolution; writes color·k and k in alpha.
//   3) fs_composite : a single bloom sample, tone mapping, AO with depth-guided upsample,
//                     SSR, vignette and selection outline -> LDR image.
// FXAA and dithering live in final.wgsl, already on the LDR image (avoids repeating the bloom).

struct Post {
    exposure: f32,
    mode: u32, // 0 = ACES, 1 = Khronos PBR Neutral, 2 = none (clamp only)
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
    // Auto exposure: factor = key / average luminance, clamped to [min, max].
    auto_exposure: u32,
    exposure_key: f32,
    exposure_min: f32,
    exposure_max: f32,
    // How much of the deviation is corrected (1 = all) and padding up to 16 B.
    // (three loose floats instead of vec3: vec3 aligns to 16 and would misalign the struct)
    exposure_strength: f32,
    _pad_exposure0: f32,
    _pad_exposure1: f32,
    _pad_exposure2: f32,
};

@group(0) @binding(0) var hdr: texture_2d<f32>;
@group(0) @binding(1) var<uniform> post: Post;
@group(0) @binding(2) var selection_mask: texture_2d<f32>;
@group(0) @binding(3) var bloom_tex: texture_2d<f32>; // half resolution (see bloom.wgsl)
@group(0) @binding(4) var bloom_samp: sampler;
@group(0) @binding(5) var scene_depth: texture_depth_2d;
@group(0) @binding(6) var ssr_material: texture_2d<f32>; // RGB = F0, A = roughness
@group(0) @binding(7) var ao_tex: texture_2d<f32>;       // AO at half resolution (R8)
@group(0) @binding(8) var ssr_tex: texture_2d<f32>;      // RGB = reflection·k, A = k
@group(0) @binding(9) var exposure_tex: texture_2d<f32>; // average luminance (1x1, exposure.wgsl)
@group(0) @binding(10) var rays_tex: texture_2d<f32>;   // sun shafts (godrays.wgsl)

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let x = f32((i << 1u) & 2u);
    let y = f32(i & 2u);
    return vec4<f32>(x * 2.0 - 1.0, y * 2.0 - 1.0, 0.0, 1.0);
}

// Narkowicz's approximation of ACES: more contrast and saturation in the highlights.
fn aces(x: vec3<f32>) -> vec3<f32> {
    let a = 2.51;
    let b = 0.03;
    let c = 2.43;
    let d = 0.59;
    let e = 0.14;
    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

// Khronos PBR Neutral: preserves material colors and compresses the highlights.
fn pbr_neutral(color_in: vec3<f32>) -> vec3<f32> {
    let start_compression = 0.76;
    let desaturation = 0.15;
    let x = min(color_in.r, min(color_in.g, color_in.b));
    var offset = 0.04;
    if (x < 0.08) {
        offset = x - 6.25 * x * x;
    }
    var color = color_in - vec3<f32>(offset);
    let peak = max(color.r, max(color.g, color.b));
    if (peak < start_compression) {
        return color;
    }
    let d = 1.0 - start_compression;
    let new_peak = 1.0 - d * d / (peak + d - start_compression);
    color = color * (new_peak / peak);
    let g = 1.0 - 1.0 / (desaturation * (peak - new_peak) + 1.0);
    return mix(color, vec3<f32>(new_peak), g);
}

fn tone_map(color_in: vec3<f32>) -> vec3<f32> {
    if (post.mode == 0u) {
        return aces(color_in);
    }
    if (post.mode == 1u) {
        return pbr_neutral(color_in);
    }
    return clamp(color_in, vec3<f32>(0.0), vec3<f32>(1.0));
}

fn source_coord(output_position: vec2<f32>) -> vec2<i32> {
    let source_dims_u = textureDimensions(hdr);
    let source_dims = vec2<f32>(source_dims_u);
    let output_dims = vec2<f32>(f32(post.output_width), f32(post.output_height));
    let source_pos = (output_position / output_dims) * source_dims;
    return clamp(
        vec2<i32>(source_pos),
        vec2<i32>(0, 0),
        vec2<i32>(source_dims_u) - vec2<i32>(1, 1),
    );
}

fn luma(color: vec3<f32>) -> f32 {
    return dot(color, vec3(0.299, 0.587, 0.114));
}

// ID of the selected object at that pixel (0 = none), clamping the coordinates
// to the target. Each object writes its own value into the R8 mask.
fn mask_id(pixel: vec2<i32>, dims: vec2<i32>) -> u32 {
    let coord = clamp(pixel, vec2<i32>(0), dims - vec2<i32>(1));
    return u32(round(textureLoad(selection_mask, coord, 0).r * 255.0));
}

// View distance of a pixel. The camera uses infinite reverse-Z: depth = near / distance.
fn view_distance(pixel: vec2<i32>, dims: vec2<i32>) -> f32 {
    let coord = clamp(pixel, vec2<i32>(0), dims - vec2<i32>(1));
    return 0.05 / max(textureLoad(scene_depth, coord, 0), 0.000001);
}

// `true` if the neighbor contributes an edge to the current pixel:
//  - between two selected objects that touch (seam), always;
//  - on the silhouette (pixel outside the mask), only if the neighbor is CLEARLY
//    farther. An object that covers the selected one is in front, and at the line of
//    contact the two surfaces are at almost the same distance: neither of the
//    two should inherit the outline. The relative margin avoids those false positives.
fn outline_neighbor(pixel: vec2<i32>, dims: vec2<i32>, here: u32, here_distance: f32) -> bool {
    let neighbor = mask_id(pixel, dims);
    if (neighbor == 0u || neighbor == here) {
        return false;
    }
    if (here != 0u) {
        return true;
    }
    let neighbor_distance = view_distance(pixel, dims);
    return neighbor_distance * 1.01 + 0.005 < here_distance;
}

// Outline of all the selected objects, not wireframe: the outer ring
// of each silhouette and the seam between two selected objects that touch are colored.
fn selection_outline_alpha(output_position: vec2<f32>) -> f32 {
    if (post.selection_enabled == 0u) {
        return 0.0;
    }

    let dims_u = textureDimensions(selection_mask);
    let dims = vec2<i32>(dims_u);
    let output_dims = vec2<f32>(f32(post.output_width), f32(post.output_height));
    let source_coord = (output_position / output_dims) * vec2<f32>(dims_u);
    let pixel = clamp(vec2<i32>(source_coord), vec2<i32>(0), dims - vec2<i32>(1));

    let here = mask_id(pixel, dims);
    let here_distance = view_distance(pixel, dims);
    var neighbors = 0u;
    if (outline_neighbor(pixel + vec2<i32>(-1,  0), dims, here, here_distance)) { neighbors += 1u; }
    if (outline_neighbor(pixel + vec2<i32>( 1,  0), dims, here, here_distance)) { neighbors += 1u; }
    if (outline_neighbor(pixel + vec2<i32>( 0, -1), dims, here, here_distance)) { neighbors += 1u; }
    if (outline_neighbor(pixel + vec2<i32>( 0,  1), dims, here, here_distance)) { neighbors += 1u; }
    if (outline_neighbor(pixel + vec2<i32>(-1, -1), dims, here, here_distance)) { neighbors += 1u; }
    if (outline_neighbor(pixel + vec2<i32>( 1, -1), dims, here, here_distance)) { neighbors += 1u; }
    if (outline_neighbor(pixel + vec2<i32>(-1,  1), dims, here, here_distance)) { neighbors += 1u; }
    if (outline_neighbor(pixel + vec2<i32>( 1,  1), dims, here, here_distance)) { neighbors += 1u; }

    if (neighbors == 0u) {
        return 0.0;
    }
    // Approximate antialiasing by neighbor coverage; avoids a hard single-tone line.
    return min(0.95, 0.58 + f32(neighbors - 1u) * 0.055);
}

// Depth SSAO. The camera uses infinite reverse-Z: depth = near / distance.
fn linear_depth(depth: f32) -> f32 {
    return 0.05 / max(depth, 0.000001);
}

fn ao_sample(center_depth: f32, pixel: vec2<i32>, offset: vec2<i32>, dims: vec2<i32>) -> f32 {
    let q = clamp(pixel + offset, vec2<i32>(0), dims - vec2<i32>(1));
    let sample_raw = textureLoad(scene_depth, q, 0);
    if (sample_raw <= 0.000001) { return 0.0; }

    let sample_depth = linear_depth(sample_raw);
    let delta = center_depth - sample_depth;
    // Threshold proportional to the distance: avoids the natural gradient of a
    // flat floor in perspective turning into occlusion.
    let bias = max(0.02, center_depth * 0.015);
    let range_limit = max(post.ssao_radius * 0.25, center_depth * 0.08);
    let range_weight = clamp(1.0 - abs(delta) / max(range_limit, 0.001), 0.0, 1.0);
    return select(0.0, range_weight, delta > bias);
}

// Evaluates an opposite pair and keeps only the occlusion shared by both
// sides. A sloped plane produces a closer neighbor and a farther one,
// so it stops generating directional bands on screen.
fn ao_pair(center_depth: f32, pixel: vec2<i32>, offset: vec2<i32>, dims: vec2<i32>) -> f32 {
    let a = ao_sample(center_depth, pixel, offset, dims);
    let b = ao_sample(center_depth, pixel, -offset, dims);
    return min(a, b);
}

fn screen_space_ao(pixel: vec2<i32>) -> f32 {
    let dims = vec2<i32>(textureDimensions(scene_depth));
    let safe_pixel = clamp(pixel, vec2<i32>(0), dims - vec2<i32>(1));
    let center_raw = textureLoad(scene_depth, safe_pixel, 0);
    if (center_raw <= 0.000001) { return 1.0; }
    let center_depth = linear_depth(center_raw);
    // The radius is defined in pixels of the internal resolution; this target is half the size.
    let r = max(1, i32(round(post.ssao_radius * 0.5)));

    // Each pair counts as one sample.
    var occ = 0.0;
    var count = 2.0;
    occ += ao_pair(center_depth, safe_pixel, vec2<i32>(r, 0), dims);
    occ += ao_pair(center_depth, safe_pixel, vec2<i32>(0, r), dims);

    if (post.ssao_quality >= 1u) {
        count += 2.0;
        occ += ao_pair(center_depth, safe_pixel, vec2<i32>(r, r), dims);
        occ += ao_pair(center_depth, safe_pixel, vec2<i32>(r, -r), dims);
    }
    if (post.ssao_quality >= 2u) {
        count += 2.0;
        occ += ao_pair(center_depth, safe_pixel, vec2<i32>(2 * r, 0), dims);
        occ += ao_pair(center_depth, safe_pixel, vec2<i32>(0, 2 * r), dims);
    }

    let amount = clamp((occ / count) * post.ssao_strength, 0.0, 0.55);
    return 1.0 - amount;
}

// ---- Pass 1: AO at half resolution -------------------------------------------------
@fragment
fn fs_ao(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    if (post.ssao_enabled == 0u) {
        return vec4<f32>(1.0);
    }
    let ao_dims = vec2<f32>(textureDimensions(ao_tex));
    let scene_dims = vec2<f32>(textureDimensions(scene_depth));
    let pixel = vec2<i32>((frag.xy + vec2<f32>(0.5)) / ao_dims * scene_dims);
    return vec4<f32>(screen_space_ao(pixel), 0.0, 0.0, 1.0);
}

// ---- Pass 2: SSR at half resolution ------------------------------------------------
// `true` if the neighboring pixel belongs to another surface (depth jump).
// Normals reconstructed with neighbors from another object don't describe the surface
// and produce rays that reflect things that shouldn't be seen there.
fn depth_edge(pixel: vec2<i32>, dims: vec2<i32>, center_distance: f32) -> bool {
    let q = clamp(pixel, vec2<i32>(0), dims - vec2<i32>(1));
    let raw = textureLoad(scene_depth, q, 0);
    if (raw <= 0.000001) { return true; }
    return abs(linear_depth(raw) - center_distance) > center_distance * 0.35;
}

// World position reconstruction from the reverse-Z depth.
fn world_position(pixel: vec2<i32>, raw_depth: f32, dims: vec2<i32>) -> vec3<f32> {
    let uv = (vec2<f32>(pixel) + vec2<f32>(0.5)) / vec2<f32>(dims);
    let clip = vec4<f32>(uv.x * 2.0 - 1.0, 1.0 - uv.y * 2.0, raw_depth, 1.0);
    let world_h = post.inv_view_proj * clip;
    return world_h.xyz / max(abs(world_h.w), 0.000001) * sign(world_h.w);
}

fn project_world(world: vec3<f32>) -> vec3<f32> {
    let clip = post.view_proj * vec4<f32>(world, 1.0);
    let safe_w = max(abs(clip.w), 0.000001) * sign(clip.w);
    let ndc = clip.xyz / safe_w;
    return vec3<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5, ndc.z);
}

// Point on the far plane passing through the center of a pixel: defines the view direction.
fn far_position(pixel: vec2<i32>, dims: vec2<i32>) -> vec3<f32> {
    let far_clip = vec4<f32>(
        ((vec2<f32>(pixel) + vec2<f32>(0.5)) / vec2<f32>(dims)) * vec2<f32>(2.0, -2.0) + vec2<f32>(-1.0, 1.0),
        0.00001,
        1.0,
    );
    let far_h = post.inv_view_proj * far_clip;
    return far_h.xyz / max(abs(far_h.w), 0.000001) * sign(far_h.w);
}

// Traces the ray in screen space and returns the already weighted reflection contribution:
// RGB = hit color · k, A = k (0 = no reflection).
@fragment
fn fs_ssr(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    if (post.ssr_enabled == 0u) { return vec4<f32>(0.0); }

    let dims = vec2<i32>(textureDimensions(scene_depth));
    let ssr_dims = vec2<f32>(textureDimensions(ssr_tex));
    let p = clamp(
        vec2<i32>((frag.xy + vec2<f32>(0.5)) / ssr_dims * vec2<f32>(dims)),
        vec2<i32>(1),
        max(dims - vec2<i32>(2), vec2<i32>(1)),
    );
    let d0 = textureLoad(scene_depth, p, 0);
    if (d0 <= 0.000001) { return vec4<f32>(0.0); }

    // Early out: rough materials or ones with almost no reflectance don't pay for the trace.
    // (Before, all 32 steps were walked and then blended with a weight of ~0.)
    let material_data = textureLoad(ssr_material, p, 0);
    let f0 = material_data.rgb;
    let roughness = clamp(material_data.a, 0.045, 1.0);
    // Only fairly smooth materials have a recognizable reflection. Above
    // 0.5 the sharp SSR looks like a smear in the object's color, not like a reflection.
    if (roughness > 0.5 || max(f0.r, max(f0.g, f0.b)) < 0.02) {
        return vec4<f32>(0.0);
    }

    let dx0 = textureLoad(scene_depth, p + vec2<i32>(1, 0), 0);
    let dx1 = textureLoad(scene_depth, p - vec2<i32>(1, 0), 0);
    let dy0 = textureLoad(scene_depth, p + vec2<i32>(0, 1), 0);
    let dy1 = textureLoad(scene_depth, p - vec2<i32>(0, 1), 0);
    if (min(min(dx0, dx1), min(dy0, dy1)) <= 0.000001) { return vec4<f32>(0.0); }

    // Silhouette edge: if a neighbor is much closer or farther, the pixel blends
    // two surfaces and the reconstructed normal is useless. There the trace can only
    // invent stretched reflections of objects that aren't in that direction.
    let center_ld = linear_depth(d0);
    let neighbor_gap = max(
        max(abs(linear_depth(dx0) - center_ld), abs(linear_depth(dx1) - center_ld)),
        max(abs(linear_depth(dy0) - center_ld), abs(linear_depth(dy1) - center_ld)),
    );
    if (neighbor_gap > center_ld * 0.35) { return vec4<f32>(0.0); }

    let pos = world_position(p, d0, dims);
    let px = world_position(p + vec2<i32>(1, 0), dx0, dims) - world_position(p - vec2<i32>(1, 0), dx1, dims);
    let py = world_position(p + vec2<i32>(0, 1), dy0, dims) - world_position(p - vec2<i32>(0, 1), dy1, dims);
    var normal = normalize(cross(px, py));
    let incident = normalize(pos - far_position(p, dims));
    if (dot(normal, incident) > 0.0) { normal = -normal; }
    let ray_dir = normalize(reflect(incident, normal));
    // The ray must leave the surface's hemisphere. If the normal is so badly
    // reconstructed that it points into the object, the reflection is not valid.
    if (dot(normal, ray_dir) <= 0.0) { return vec4<f32>(0.0); }

    let steps = select(16, select(24, 32, post.ssr_quality >= 2u), post.ssr_quality >= 1u);
    let step_len = select(0.10, select(0.075, 0.055, post.ssr_quality >= 2u), post.ssr_quality >= 1u);
    var hit_color = vec3<f32>(0.0);
    var hit_confidence = 0.0;
    let start_pixel = vec2<f32>(p) + vec2<f32>(0.5);

    // Reverse-Z: a greater depth represents a closer surface.
    // We look for the crossing between the ray's depth and the visible depth.
    var previous_t = 0.025;
    for (var i = 1; i <= steps; i = i + 1) {
        let ray_distance = f32(i) * step_len;
        let sample_world = pos + normal * 0.025 + ray_dir * ray_distance;
        let projected = project_world(sample_world);
        if (projected.x <= 0.002 || projected.x >= 0.998 || projected.y <= 0.002 || projected.y >= 0.998 || projected.z <= 0.000001 || projected.z >= 1.0) { break; }

        let projected_pixel = projected.xy * vec2<f32>(dims);
        if (distance(projected_pixel, start_pixel) < 2.0) {
            previous_t = ray_distance;
            continue;
        }

        let q = clamp(vec2<i32>(projected_pixel), vec2<i32>(0), dims - vec2<i32>(1));
        let scene_d = textureLoad(scene_depth, q, 0);
        if (scene_d > 0.000001 && projected.z < scene_d) {
            // The ray has just passed behind the visible surface. We refine
            // the interval to locate the crossing and avoid duplicate hits.
            var lo = previous_t;
            var hi = ray_distance;
            var refined_projected = projected;
            var refined_q = q;
            var refined_scene_d = scene_d;
            for (var refine = 0; refine < 5; refine = refine + 1) {
                let mid = (lo + hi) * 0.5;
                let mid_world = pos + normal * 0.025 + ray_dir * mid;
                let mid_projected = project_world(mid_world);
                let mid_pixel = mid_projected.xy * vec2<f32>(dims);
                let mid_q = clamp(vec2<i32>(mid_pixel), vec2<i32>(0), dims - vec2<i32>(1));
                let mid_scene_d = textureLoad(scene_depth, mid_q, 0);
                if (mid_scene_d > 0.000001 && mid_projected.z < mid_scene_d) {
                    hi = mid;
                    refined_projected = mid_projected;
                    refined_q = mid_q;
                    refined_scene_d = mid_scene_d;
                } else {
                    lo = mid;
                }
            }

            // We only accept a crossing that is close in depth. The screen
            // edges lose confidence to reduce SSR stretching.
            let depth_error = refined_scene_d - refined_projected.z;
            // Fine margin: an accepted crossing with too much spare depth leaves the
            // color "floating" behind the object and enlarges the reflection.
            let depth_tolerance = max(0.00001, refined_scene_d * 0.010);
            if (depth_error >= 0.0 && depth_error <= depth_tolerance) {
                // The hit can't land on a silhouette edge: that pixel blends
                // two objects and its color doesn't correspond to the ray's crossing point.
                let hit_ld = linear_depth(refined_scene_d);
                let along = refined_projected.xy * vec2<f32>(dims) - start_pixel;
                let axis = select(vec2<i32>(0, 1), vec2<i32>(1, 0), abs(along.x) >= abs(along.y));
                if (depth_edge(refined_q - axis, dims, hit_ld) || depth_edge(refined_q + axis, dims, hit_ld)) {
                    break;
                }

                // Normal of the hit surface. The ray must reach its front
                // face and not graze it: on the hidden or almost tangent face the
                // sampled color doesn't match the crossing and the reflection stretches until it is
                // bigger than the object.
                let hq_x = clamp(refined_q - vec2<i32>(1, 0), vec2<i32>(0), dims - vec2<i32>(1));
                let hq_y = clamp(refined_q - vec2<i32>(0, 1), vec2<i32>(0), dims - vec2<i32>(1));
                let hd_x = textureLoad(scene_depth, hq_x, 0);
                let hd_y = textureLoad(scene_depth, hq_y, 0);
                if (hd_x <= 0.000001 || hd_y <= 0.000001) { break; }
                let hit_pos = world_position(refined_q, refined_scene_d, dims);
                var hit_normal = normalize(cross(
                    hit_pos - world_position(hq_x, hd_x, dims),
                    hit_pos - world_position(hq_y, hd_y, dims),
                ));
                let hit_incident = normalize(hit_pos - far_position(refined_q, dims));
                if (dot(hit_normal, hit_incident) > 0.0) { hit_normal = -hit_normal; }
                if (dot(hit_normal, ray_dir) > -0.20) { break; }

                let edge = min(min(refined_projected.x, 1.0 - refined_projected.x), min(refined_projected.y, 1.0 - refined_projected.y));
                let depth_confidence = 1.0 - depth_error / max(depth_tolerance, 0.000001);
                let distance_confidence = 1.0 - f32(i) / f32(steps + 2);
                // Hit color in raw HDR: tone mapping is done by the composite.
                hit_color = textureLoad(hdr, refined_q, 0).rgb;
                hit_confidence = clamp(edge * 12.0, 0.0, 1.0) * depth_confidence * distance_confidence;
                break;
            }
            // If the crossing lands on a discontinuity/occluder, we don't follow behind it.
            break;
        }

        previous_t = ray_distance;
    }

    // Schlick Fresnel: dielectrics start from F0=0.04; metals use the
    // GLB's base color stored in F0. Roughness reduces high-frequency SSR.
    let n_dot_v = clamp(dot(normal, -incident), 0.0, 1.0);
    let fresnel = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - n_dot_v, 5.0);
    let material_reflectance = clamp(max(fresnel.r, max(fresnel.g, fresnel.b)), 0.0, 1.0);
    // A semi-rough material doesn't return a sharp image: the reflection fades
    // well before reaching the 0.5 cutoff (before, it only dropped from 0.58, so
    // a matte floor painted a mirror of the object).
    let roughness_fade = 1.0 - smoothstep(0.16, 0.50, roughness);
    // Seen almost edge-on, the screen→world mapping stretches: the reflection becomes
    // an elongated smear. It is attenuated without cutting the Fresnel of mid angles.
    let grazing_fade = smoothstep(0.05, 0.28, n_dot_v);
    let quality_strength = select(0.22, select(0.32, 0.42, post.ssr_quality >= 2u), post.ssr_quality >= 1u);
    let k = clamp(
        hit_confidence * quality_strength * material_reflectance * roughness_fade * grazing_fade,
        0.0,
        0.42,
    );
    return vec4<f32>(hit_color * k, k);
}

// ---- Depth-guided AO upsample ---------------------------------------
fn ao_at(scene_pixel: vec2<i32>, scene_dims: vec2<i32>) -> f32 {
    if (post.ssao_enabled == 0u) { return 1.0; }

    let ao_dims = vec2<i32>(textureDimensions(ao_tex));
    let safe_scene = clamp(scene_pixel, vec2<i32>(0), scene_dims - vec2<i32>(1));
    let ld_center = linear_depth(textureLoad(scene_depth, safe_scene, 0));
    let base = vec2<i32>(
        (vec2<f32>(safe_scene) + vec2<f32>(0.5)) / vec2<f32>(scene_dims) * vec2<f32>(ao_dims)
    );

    // Four AO texels; each one weighs according to how similar its depth is
    // to the current pixel's. This way an object's AO doesn't "spill" onto the background.
    var total = 0.0;
    var weights = 0.0;
    for (var i = 0; i < 4; i = i + 1) {
        let q = clamp(base + vec2<i32>(i % 2, i / 2), vec2<i32>(0), ao_dims - vec2<i32>(1));
        let a = textureLoad(ao_tex, q, 0).r;
        let scene_q = clamp(
            vec2<i32>((vec2<f32>(q) + vec2<f32>(0.5)) / vec2<f32>(ao_dims) * vec2<f32>(scene_dims)),
            vec2<i32>(0),
            scene_dims - vec2<i32>(1),
        );
        let ld = linear_depth(textureLoad(scene_depth, scene_q, 0));
        let w = 1.0 / (0.05 + (abs(ld - ld_center) / max(ld_center, 0.05)) * 4.0);
        total += a * w;
        weights += w;
    }
    return total / max(weights, 0.0001);
}

// Depth-guided SSR upsample. The reflection is computed at half resolution;
// without this guide a texel that blends an object with the background spills the reflection onto
// surfaces that don't have it (halos around objects and reflections in the sky).
fn ssr_at(scene_pixel: vec2<i32>, scene_dims: vec2<i32>) -> vec4<f32> {
    if (post.ssr_enabled == 0u) { return vec4<f32>(0.0); }

    let safe_scene = clamp(scene_pixel, vec2<i32>(0), scene_dims - vec2<i32>(1));
    let center_raw = textureLoad(scene_depth, safe_scene, 0);
    // Sky or background: there is no surface to reflect.
    if (center_raw <= 0.000001) { return vec4<f32>(0.0); }

    let ssr_dims = vec2<i32>(textureDimensions(ssr_tex));
    let ld_center = linear_depth(center_raw);
    let base = vec2<i32>(
        (vec2<f32>(safe_scene) + vec2<f32>(0.5)) / vec2<f32>(scene_dims) * vec2<f32>(ssr_dims)
    );

    // Four SSR texels; only the ones belonging to the same surface weigh.
    var total = vec4<f32>(0.0);
    var weights = 0.0;
    for (var i = 0; i < 4; i = i + 1) {
        let q = clamp(base + vec2<i32>(i % 2, i / 2), vec2<i32>(0), ssr_dims - vec2<i32>(1));
        let scene_q = clamp(
            vec2<i32>((vec2<f32>(q) + vec2<f32>(0.5)) / vec2<f32>(ssr_dims) * vec2<f32>(scene_dims)),
            vec2<i32>(0),
            scene_dims - vec2<i32>(1),
        );
        let ld = linear_depth(textureLoad(scene_depth, scene_q, 0));
        let w = 1.0 / (0.05 + (abs(ld - ld_center) / max(ld_center, 0.05)) * 8.0);
        total += textureLoad(ssr_tex, q, 0) * w;
        weights += w;
    }
    return total / max(weights, 0.0001);
}

// ---- Pase 3: composite HDR -> LDR (gamma 2.2) -------------------------------------
@fragment
fn fs_composite(@builtin(position) frag: vec4<f32>) -> @location(0) vec4<f32> {
    let src_dims = vec2<i32>(textureDimensions(hdr));
    let p = source_coord(frag.xy);

    var color = textureLoad(hdr, p, 0).rgb;
    if ((post.effects & 4u) != 0u) {
        // Bloom at lower resolution: bilinear read in normalized coordinates.
        let uv = (vec2<f32>(p) + vec2<f32>(0.5)) / vec2<f32>(src_dims);
        color += textureSampleLevel(bloom_tex, bloom_samp, uv, 0.0).rgb * post.bloom_intensity;
    }
    // Sun shafts: they already come with color and intensity applied from godrays.wgsl; they are added in
    // linear so that exposure and tone mapping treat them as light.
    {
        let uv = (vec2<f32>(p) + vec2<f32>(0.5)) / vec2<f32>(src_dims);
        color += textureSampleLevel(rays_tex, bloom_samp, uv, 0.0).rgb;
    }
    // Exposure: manual (post.exposure) or automatic with the scene's logarithmic mean.
    var exposure = post.exposure;
    if (post.auto_exposure != 0u) {
        let average = max(textureLoad(exposure_tex, vec2<i32>(0), 0).r, 1e-4);
        // Relative and compressed correction: with less strength the image is corrected the same but
        // without lurching when turning the camera; the limits keep everything from going dark.
        let ratio = max(post.exposure_key / average, 1e-4);
        let adapted = clamp(pow(ratio, post.exposure_strength), post.exposure_min, post.exposure_max);
        exposure = exposure * adapted;
    }
    color *= exposure;
    color *= ao_at(p, src_dims);

    if (post.ssr_enabled != 0u) {
        let reflection = ssr_at(p, src_dims);
        let k = clamp(reflection.a, 0.0, 1.0);
        color = color * (1.0 - k) + reflection.rgb;
    }

    var mapped = tone_map(color);

    // Soft vignette: darkens the corners without touching the center.
    if ((post.effects & 2u) != 0u) {
        let uv = frag.xy / vec2<f32>(f32(post.output_width), f32(post.output_height));
        let q = uv * (vec2<f32>(1.0) - uv);
        let vig = clamp(pow(max(16.0 * q.x * q.y, 0.0), 0.35), 0.0, 1.0);
        mapped = mapped * mix(1.0, vig, post.vignette);
    }

    let outline_alpha = selection_outline_alpha(frag.xy);
    let blender_orange = vec3<f32>(1.0, 0.42, 0.025);
    mapped = mix(mapped, blender_orange, outline_alpha);

    // It is stored encoded in gamma 2.2: 8 bits perform like sRGB and the
    // FXAA pass already works on an LDR image (without repeating bloom or tone mapping).
    return vec4<f32>(pow(clamp(mapped, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(1.0 / 2.2)), 1.0);
}
