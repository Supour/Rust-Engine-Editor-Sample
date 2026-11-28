// Shader PBR (metalness / roughness, como glTF 2.0).
//   BRDF specular: Cook-Torrance with D = GGX, V = correlated Smith-GGX, F = Schlick.
//   Diffuse: Lambert, weighted by (1 - F) and (1 - metallic).
// Returns linear HDR color: tone mapping is done afterwards, in post.wgsl.
//
// The structs must match those in main.rs / model.rs.

struct Frame {
    view_proj: mat4x4<f32>,
    camera_pos: vec4<f32>,
    sun_dir: vec4<f32>,        // xyz = direction TOWARD the light (normalized)
    sun_color: vec4<f32>,      // rgb = color, w = intensity
    sky_ambient: vec4<f32>,
    ground_ambient: vec4<f32>,
    inv_view_proj: mat4x4<f32>, // solo lo usa sky.wgsl
    light_view_proj: mat4x4<f32>,     // near cascade
    light_view_proj_far: mat4x4<f32>, // far cascade
    shadow_params: vec4<f32>, // x = enabled, y = near bias, z = near slope bias, w = strength
    shadow_texel: vec4<f32>,  // x = near texel (world), y = cutoff (world), z/w = per-normal offset
    shadow_params_far: vec4<f32>, // x = far bias, y = far slope bias, z = blend band
    fog_params: vec4<f32>,    // x = density, y = height falloff, z = enabled
};

struct Material {
    base_color: vec4<f32>,
    emissive: vec4<f32>,       // rgb + KHR_materials_emissive_strength
    specular: vec4<f32>,       // factor + color RGB (KHR_materials_specular)
    surface: vec4<f32>,        // x = transmission, y = IOR
    params: vec4<f32>,         // x = metallic, y = roughness, z = normal scale, w = alpha cutoff
    flags: vec4<f32>,          // x = alpha mode (0 opaque, 1 mask, 2 blend), y = occlusion strength
    base_uv: vec4<f32>, base_uv_rot: vec4<f32>,
    mr_uv: vec4<f32>, mr_uv_rot: vec4<f32>,
    normal_uv: vec4<f32>, normal_uv_rot: vec4<f32>,
    occlusion_uv: vec4<f32>, occlusion_uv_rot: vec4<f32>,
    emissive_uv: vec4<f32>, emissive_uv_rot: vec4<f32>,
};

struct Object {
    model: mat4x4<f32>,
    normal_matrix: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> frame: Frame;
@group(0) @binding(1) var shadow_map: texture_depth_2d_array;
@group(0) @binding(2) var shadow_sampler: sampler_comparison;
@group(0) @binding(3) var scene_color_tex: texture_2d<f32>;
@group(0) @binding(4) var scene_color_sampler: sampler;

@group(1) @binding(0) var<uniform> material: Material;
@group(1) @binding(1) var base_color_tex: texture_2d<f32>;
@group(1) @binding(2) var metal_rough_tex: texture_2d<f32>;   // G = roughness, B = metallic
@group(1) @binding(3) var normal_tex: texture_2d<f32>;
@group(1) @binding(4) var occlusion_tex: texture_2d<f32>;     // R = occlusion
@group(1) @binding(5) var emissive_tex: texture_2d<f32>;
@group(1) @binding(6) var material_sampler: sampler;

@group(2) @binding(0) var<uniform> object: Object;

// IBL (see ibl.rs / ibl.wgsl).
@group(3) @binding(0) var irradiance_map: texture_cube<f32>;   // E/π per normal
@group(3) @binding(1) var prefiltered_map: texture_cube<f32>;  // one mip per roughness
@group(3) @binding(2) var brdf_lut: texture_2d<f32>;           // x = NdotV, y = roughness -> (A, B)
@group(3) @binding(3) var ibl_sampler: sampler;


const PI: f32 = 3.14159265359;

// Rough transmission (glass): number of taps and maximum radius (fraction of the image height
// at perceptual roughness 1) of the blur of the opaque scene copy.
const GLASS_BLUR_TAPS: u32 = 16u;
const GLASS_BLUR_HEIGHT_FRACTION: f32 = 0.03;

struct VertexInput {
    @location(0) position: vec3<f32>,
    @location(1) normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
};

struct VertexOutput {
    @builtin(position) clip_position: vec4<f32>,
    @location(0) world_position: vec3<f32>,
    @location(1) world_normal: vec3<f32>,
    @location(2) uv: vec2<f32>,
    @location(3) shadow_position: vec4<f32>,
    @location(4) shadow_position_far: vec4<f32>,
};

@vertex
fn vs_main(in: VertexInput) -> VertexOutput {
    var out: VertexOutput;
    let world_pos = object.model * vec4<f32>(in.position, 1.0);
    out.clip_position = frame.view_proj * world_pos;
    out.world_position = world_pos.xyz;
    out.world_normal = (object.normal_matrix * vec4<f32>(in.normal, 0.0)).xyz;
    out.uv = in.uv;
    // Light coordinates interpolated from the vertex shader: avoids an
    // additional mat4*vec4 multiplication in every fragment.
    if (frame.shadow_params.x > 0.5) {
        // Half a texel along the normal in each cascade: avoids acne on curved
        // surfaces without a depth bias that separates the shadow from the object.
        // Each cascade has its own framing, so its texel also changes.
        let normal_len = max(length(out.world_normal), 1e-6);
        let offset_near = out.world_normal * (frame.shadow_texel.z / normal_len);
        let offset_far = out.world_normal * (frame.shadow_texel.w / normal_len);
        out.shadow_position = frame.light_view_proj * vec4<f32>(world_pos.xyz + offset_near, 1.0);
        out.shadow_position_far = frame.light_view_proj_far * vec4<f32>(world_pos.xyz + offset_far, 1.0);
    } else {
        out.shadow_position = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        out.shadow_position_far = out.shadow_position;
    }
    return out;
}

// GPU instancing variant: the model matrix arrives per instance (vertex buffer
// with step_mode Instance, locations 3..6) instead of the `object` uniform. The normal
// matrix (inverse-transpose) is computed with the cofactor matrix: M^-T = [c0 c1 c2] / det,
// with c0 = m1 x m2, c1 = m2 x m0, c2 = m0 x m1. It is exactly what the CPU used to upload.
struct InstanceInput {
    @location(3) model_0: vec4<f32>,
    @location(4) model_1: vec4<f32>,
    @location(5) model_2: vec4<f32>,
    @location(6) model_3: vec4<f32>,
};

@vertex
fn vs_instanced(in: VertexInput, inst: InstanceInput) -> VertexOutput {
    var out: VertexOutput;
    let model = mat4x4<f32>(inst.model_0, inst.model_1, inst.model_2, inst.model_3);
    let world_pos = model * vec4<f32>(in.position, 1.0);
    out.clip_position = frame.view_proj * world_pos;
    out.world_position = world_pos.xyz;
    let c0 = cross(inst.model_1.xyz, inst.model_2.xyz);
    let c1 = cross(inst.model_2.xyz, inst.model_0.xyz);
    let c2 = cross(inst.model_0.xyz, inst.model_1.xyz);
    let det = dot(inst.model_0.xyz, c0);
    out.world_normal = (c0 * in.normal.x + c1 * in.normal.y + c2 * in.normal.z) / det;
    out.uv = in.uv;
    if (frame.shadow_params.x > 0.5) {
        let normal_len = max(length(out.world_normal), 1e-6);
        let offset_near = out.world_normal * (frame.shadow_texel.z / normal_len);
        let offset_far = out.world_normal * (frame.shadow_texel.w / normal_len);
        out.shadow_position = frame.light_view_proj * vec4<f32>(world_pos.xyz + offset_near, 1.0);
        out.shadow_position_far = frame.light_view_proj_far * vec4<f32>(world_pos.xyz + offset_far, 1.0);
    } else {
        out.shadow_position = vec4<f32>(0.0, 0.0, 0.0, 1.0);
        out.shadow_position_far = out.shadow_position;
    }
    return out;
}

// ---------------------------------------------------------------- BRDF

// GGX microfacet distribution (a = roughness²).
fn distribution_ggx(n_dot_h: f32, a: f32) -> f32 {
    let a2 = a * a;
    let d = n_dot_h * n_dot_h * (a2 - 1.0) + 1.0;
    return a2 / (PI * d * d);
}

// Smith-GGX visibility (already includes the BRDF's 4·(n·l)·(n·v) divisor).
fn visibility_smith_ggx(n_dot_v: f32, n_dot_l: f32, a: f32) -> f32 {
    let a2 = a * a;
    let gv = n_dot_l * sqrt(n_dot_v * n_dot_v * (1.0 - a2) + a2);
    let gl = n_dot_v * sqrt(n_dot_l * n_dot_l * (1.0 - a2) + a2);
    return 0.5 / max(gv + gl, 1e-5);
}

fn fresnel_schlick(v_dot_h: f32, f0: vec3<f32>) -> vec3<f32> {
    return f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - v_dot_h, 5.0);
}

// Light arriving from direction `l` with the given radiance.
fn shade_light(
    l: vec3<f32>,
    radiance: vec3<f32>,
    n: vec3<f32>,
    v: vec3<f32>,
    n_dot_v: f32,
    albedo: vec3<f32>,
    metallic: f32,
    alpha_roughness: f32,
    f0: vec3<f32>,
) -> vec3<f32> {
    let n_dot_l = max(dot(n, l), 0.0);
    if (n_dot_l <= 0.0) {
        return vec3<f32>(0.0);
    }
    let h = normalize(l + v);
    let n_dot_h = max(dot(n, h), 0.0);
    let v_dot_h = max(dot(v, h), 0.0);

    let d = distribution_ggx(n_dot_h, alpha_roughness);
    let vis = visibility_smith_ggx(n_dot_v, n_dot_l, alpha_roughness);
    let f = fresnel_schlick(v_dot_h, f0);

    let specular = d * vis * f;
    let diffuse = (vec3<f32>(1.0) - f) * (1.0 - metallic) * albedo / PI;
    return (diffuse + specular) * radiance * n_dot_l;
}

// Normal mapping without precomputed tangents: the tangent frame comes from the
// screen-space derivatives of the position and the UVs (method from the Khronos
// reference). glTF convention: green channel = Y up.
// Must be called from uniform control flow (uses dpdx/dpdy).
fn apply_normal_map(n: vec3<f32>, world_pos: vec3<f32>, uv: vec2<f32>, tn: vec3<f32>) -> vec3<f32> {
    let uv_dx = dpdx(uv);
    let uv_dy = dpdy(uv);
    let p_dx = dpdx(world_pos);
    let p_dy = dpdy(world_pos);

    let det = uv_dx.x * uv_dy.y - uv_dy.x * uv_dx.y;
    if (abs(det) < 1e-12) {
        return n; // degenerate UVs: no normal map
    }
    var t = (uv_dy.y * p_dx - uv_dx.y * p_dy) / det;
    t = t - n * dot(n, t);
    let t_len = length(t);
    if (t_len < 1e-8) {
        return n;
    }
    t = t / t_len;
    let b = cross(n, t);
    return normalize(t * tn.x + b * tn.y + n * tn.z);
}


// A hardware-filtered comparison performs 2x2 PCF without a sample loop.
// `textureSampleCompareLevel` uses no derivatives: the map has no mips and so it can be
// sampled inside a per-pixel branch (the cascade choice) without undefined LOD.
fn cascade_shadow(
    light_clip: vec4<f32>,
    layer: i32,
    bias: f32,
    slope: f32,
    normal: vec3<f32>,
) -> f32 {
    let safe_w = max(light_clip.w, 1e-6);
    let light_ndc = light_clip.xyz / safe_w;
    let uv = vec2<f32>(light_ndc.x * 0.5 + 0.5, 0.5 - light_ndc.y * 0.5);
    let ndotl = max(dot(normal, frame.sun_dir.xyz), 0.0);
    let depth = clamp(light_ndc.z - bias - slope * (1.0 - ndotl), 0.0, 1.0);

    // The validity of the point is applied with select, not with divergent branches.
    let safe_uv = clamp(uv, vec2<f32>(0.0), vec2<f32>(1.0));
    let sampled = textureSampleCompareLevel(shadow_map, shadow_sampler, safe_uv, layer, depth);
    // No upper cap on z: a receiver beyond the light's far plane (the framing
    // is stale while the camera moves until it is redone) is still BEHIND everything
    // in the map, so `depth` (already clamped to 1) compares it correctly. With `z <= 1` those
    // points were taken as lit and the shadow attached to the object disappeared when moving away.
    let inside = light_clip.w > 0.0
        && light_ndc.z >= 0.0
        && all(uv >= vec2<f32>(0.0)) && all(uv <= vec2<f32>(1.0));
    return select(1.0, sampled, inside);
}

// Two cascades: near the camera the fine-texel map is used and when moving away the far one.
// The far cascade starts before the cutoff, so the blend band has data from both
// and the resolution change doesn't show as a seam. Outside the band only one is sampled.
fn directional_shadow(
    near_clip: vec4<f32>,
    far_clip: vec4<f32>,
    world_pos: vec3<f32>,
    normal: vec3<f32>,
) -> f32 {
    // This early-out depends only on uniforms, so the control flow is uniform.
    if (frame.shadow_params.x < 0.5 || frame.sun_color.w <= 0.0) {
        return 1.0;
    }

    // Faces looking away from the sun: `shade_light` already returns 0 with n·l <= 0, so
    // the visibility value doesn't matter. This avoids sampling the shadow map (half
    // of the pixels of any convex object).
    if (dot(normal, frame.sun_dir.xyz) <= 0.0) {
        return 1.0;
    }

    let split = frame.shadow_texel.y;
    let band = split * max(frame.shadow_params_far.z, 0.001);
    let rel = world_pos - frame.camera_pos.xyz;
    let dist2 = dot(rel, rel);
    let near_edge = split - band;
    // Near: only the fine cascade.
    if (dist2 <= near_edge * near_edge) {
        let near_visible = cascade_shadow(
            near_clip, 0, frame.shadow_params.y, frame.shadow_params.z, normal);
        return mix(1.0, near_visible, frame.shadow_params.w);
    }
    // Past the cutoff `smoothstep` is 1 and the result is only the far cascade: before, both were
    // sampled and the near one was discarded (2 shadow reads in almost the whole scene).
    if (dist2 >= split * split) {
        let far_only = cascade_shadow(
            far_clip, 1, frame.shadow_params_far.x, frame.shadow_params_far.y, normal);
        return mix(1.0, far_only, frame.shadow_params.w);
    }
    // Blend band: both cascades.
    let near_visible = cascade_shadow(
        near_clip, 0, frame.shadow_params.y, frame.shadow_params.z, normal);
    let far_visible = cascade_shadow(
        far_clip, 1, frame.shadow_params_far.x, frame.shadow_params_far.y, normal);
    let blended = mix(near_visible, far_visible, smoothstep(near_edge, split, sqrt(dist2)));
    return mix(1.0, blended, frame.shadow_params.w);
}

// Geometric specular anti-aliasing (Kaplanyan / Filament): where the normal changes a lot
// between neighboring pixels (dense meshes, far from the camera) the roughness is raised a bit so
// that the highlights don't flicker. Returns the new alpha (= roughness²).
// Must be called from uniform control flow (uses dpdx/dpdy).
fn specular_aa(geometric_n: vec3<f32>, alpha: f32) -> f32 {
    let dndu = dpdx(geometric_n);
    let dndv = dpdy(geometric_n);
    let variance = 0.25 * (dot(dndu, dndu) + dot(dndv, dndv));
    let kernel = min(2.0 * variance, 0.18);
    return sqrt(clamp(alpha * alpha + kernel, 0.0, 1.0));
}

// Specular occlusion (Lagarde): an area with little ambient occlusion doesn't reflect the whole sky.
fn specular_occlusion(n_dot_v: f32, ao: f32, perceptual_roughness: f32) -> f32 {
    return clamp(pow(n_dot_v + ao, exp2(-16.0 * perceptual_roughness - 1.0)) - 1.0 + ao, 0.0, 1.0);
}

// Atmospheric fog: exponential with height falloff. Its color comes from the environment itself
// (blurry cubemap mip in the view direction), so the horizon blends into the sky.
fn apply_fog(color: vec3<f32>, world_pos: vec3<f32>) -> vec3<f32> {
    // Depends only on a uniform: the flow is uniform.
    if (frame.fog_params.z < 0.5) {
        return color;
    }
    let to_point = world_pos - frame.camera_pos.xyz;
    let dist = length(to_point);
    let dir = to_point / max(dist, 1e-4);
    let height = max(world_pos.y, 0.0);
    let density = frame.fog_params.x * exp(-frame.fog_params.y * height);
    let amount = 1.0 - exp(-density * dist);
    // Looking down, the horizon color is used, not the panorama's ground color.
    let sky_dir = normalize(vec3<f32>(dir.x, max(dir.y, 0.03), dir.z));
    let max_lod = f32(textureNumLevels(prefiltered_map) - 1u);
    var fog_color = textureSampleLevel(prefiltered_map, ibl_sampler, sky_dir, max_lod * 0.6).rgb;
    // Scattering toward the sun: the fog warms up when looking toward the light.
    let sun_amount = pow(max(dot(dir, frame.sun_dir.xyz), 0.0), 8.0);
    fog_color += frame.sun_color.rgb * frame.sun_color.w * 0.03 * sun_amount;
    return mix(color, fog_color, clamp(amount, 0.0, 1.0));
}

// ---------------------------------------------------------------- fragment

struct SceneFragmentOutput {
    @location(0) color: vec4<f32>,
    // RGB = F0 (dielectric 0.04 / base color for metals), A = perceptual roughness.
    @location(1) ssr_material: vec4<f32>,
};

fn apply_uv_transform(uv: vec2<f32>, transform: vec4<f32>, rotation: vec4<f32>) -> vec2<f32> {
    let scaled = uv * transform.zw;
    let rotated = vec2<f32>(
        rotation.x * scaled.x - rotation.y * scaled.y,
        rotation.y * scaled.x + rotation.x * scaled.y
    );
    return rotated + transform.xy;
}

@fragment
fn fs_main(
    in: VertexOutput,
    @builtin(front_facing) front_facing: bool,
) -> SceneFragmentOutput {
    // The base and metal/roughness maps are required for all materials.
    // The optional maps are only sampled when the material actually uses them.
    let base_uv = apply_uv_transform(in.uv, material.base_uv, material.base_uv_rot);
    let mr_uv = apply_uv_transform(in.uv, material.mr_uv, material.mr_uv_rot);
    let normal_uv = apply_uv_transform(in.uv, material.normal_uv, material.normal_uv_rot);
    let occlusion_uv = apply_uv_transform(in.uv, material.occlusion_uv, material.occlusion_uv_rot);
    let emissive_uv = apply_uv_transform(in.uv, material.emissive_uv, material.emissive_uv_rot);
    let base_sample = textureSample(base_color_tex, material_sampler, base_uv);
    let mr_sample = textureSample(metal_rough_tex, material_sampler, mr_uv);

    let base = base_sample * material.base_color;
    let albedo = base.rgb;
    let alpha = base.a;
    let transmission = clamp(material.surface.x, 0.0, 1.0);
    let material_ior = max(material.surface.y, 1.0001);

    let metallic = clamp(material.params.x * mr_sample.b, 0.0, 1.0);
    // Minimum 0.045: with roughness 0 the highlights of point lights disappear.
    let base_perceptual_roughness = clamp(material.params.y * mr_sample.g, 0.045, 1.0);
    let base_alpha_roughness = base_perceptual_roughness * base_perceptual_roughness;
    var occlusion = 1.0;
    if (material.flags.w > 0.5) {
        let ao_sample = textureSample(occlusion_tex, material_sampler, occlusion_uv);
        occlusion = 1.0 + material.flags.y * (ao_sample.r - 1.0);
    }

    // Geometric normal (flipped on the back face of double-sided materials)...
    var n = normalize(in.world_normal);
    if (!front_facing) {
        n = -n;
    }
    let geometric_normal = n;
    // ...perturbed by the normal map.
    // flags.z indicates a normal map exists. Avoids a texture read,
    // the dpdx/dpdy derivatives and the tangent basis construction on simple materials.
    if (material.flags.z > 0.5) {
        let normal_sample = textureSample(normal_tex, material_sampler, normal_uv);
        var tn = normal_sample.xyz * 2.0 - 1.0;
        tn = vec3<f32>(tn.xy * material.params.z, tn.z);
        n = apply_normal_map(n, in.world_position, normal_uv, normalize(tn));
    }

    let v = normalize(frame.camera_pos.xyz - in.world_position);
    let n_dot_v = max(dot(n, v), 1e-4);
    // KHR_materials_specular modulates the dielectric reflection; metals
    // keep F0 derived from the base color according to the metallic-roughness workflow.
    let dielectric_f0 = vec3<f32>(0.04) * material.specular.x * material.specular.yzw;
    let f0 = mix(dielectric_f0, albedo, metallic);
    // Roughness filtered by the variation of the geometric normal (highlight anti-flicker).
    let alpha_roughness = specular_aa(geometric_normal, base_alpha_roughness);
    let perceptual_roughness = sqrt(alpha_roughness);

    var color = vec3<f32>(0.0);

    // Directional light: shadows only attenuate the sun's direct contribution;
    // the IBL keeps lighting the shadowed areas naturally.
    let radiance_sun = frame.sun_color.rgb * frame.sun_color.w;
    let sun_visibility = directional_shadow(in.shadow_position, in.shadow_position_far, in.world_position, n);
    color += shade_light(frame.sun_dir.xyz, radiance_sun, n, v, n_dot_v, albedo, metallic, alpha_roughness, f0) * sun_visibility;

    // Image-based lighting: the environment (skybox) lights and is reflected.
    let r = reflect(-v, n);
    // Diffuse: the irradiance already comes divided by π.
    let diffuse_env = textureSampleLevel(irradiance_map, ibl_sampler, n, 0.0).rgb;
    // Specular: each cubemap mip is a roughness; the trilinear sampler interpolates.
    let max_lod = f32(textureNumLevels(prefiltered_map) - 1u);
    let specular_env = textureSampleLevel(prefiltered_map, ibl_sampler, r, perceptual_roughness * max_lod).rgb;
    // Precomputed F0 scale and bias (replaces Karis's analytic approximation).
    let ab = textureSampleLevel(brdf_lut, ibl_sampler, vec2<f32>(n_dot_v, perceptual_roughness), 0.0).rg;
    let env_brdf = f0 * ab.x + ab.y;
    // What is reflected is not diffused: the diffuse is attenuated by (1 - F) and by (1 - metallic).
    let kd = (vec3<f32>(1.0) - env_brdf) * (1.0 - metallic);
    // Specular occlusion + horizon: the reflection doesn't go through the object itself or the cracks.
    let horizon = clamp(1.0 + dot(r, geometric_normal), 0.0, 1.0);
    let spec_occlusion = specular_occlusion(n_dot_v, occlusion, perceptual_roughness) * horizon * horizon;
    color += diffuse_env * albedo * kd * occlusion + specular_env * env_brdf * spec_occlusion;

    // Transmission/glass: samples an HDR copy of the opaque scene.
    // The copy was made between the opaque pass and this pass, avoiding texture feedback.
    if (transmission > 0.0001) {
        let eta = (material_ior - 1.0) / (material_ior + 1.0);
        let ior_f0 = eta * eta;
        let fresnel_v = clamp(ior_f0 + (1.0 - ior_f0) * pow(1.0 - n_dot_v, 5.0), 0.0, 1.0);

        let direct_reflection = shade_light(
            frame.sun_dir.xyz,
            radiance_sun,
            n,
            v,
            n_dot_v,
            vec3<f32>(0.0),
            0.0,
            alpha_roughness,
            vec3<f32>(ior_f0)
        ) * sun_visibility;
        let reflection_color = specular_env + direct_reflection;

        let scene_size = vec2<f32>(textureDimensions(scene_color_tex));
        let screen_uv = clamp(in.clip_position.xy / scene_size, vec2<f32>(0.001), vec2<f32>(0.999));
        // Approximate screen-space refraction: small displacement according to the normal.
        // It fades out near the screen edges, where the clamp would stretch the last pixel.
        let edge = min(min(screen_uv.x, 1.0 - screen_uv.x), min(screen_uv.y, 1.0 - screen_uv.y));
        let edge_fade = smoothstep(0.0, 0.05, edge);
        // The normal is projected to screen (the world's n.xy is not used, as it doesn't depend on the
        // camera). The screen UV has Y inverted relative to clip space.
        let n_clip = frame.view_proj * vec4<f32>(n, 0.0);
        let n_screen = vec2<f32>(n_clip.x, -n_clip.y) * 0.5;
        let refraction_offset = n_screen * (0.003 * transmission) * (1.0 - fresnel_v) * edge_fade;
        let center_uv = screen_uv + refraction_offset;

        // Roughness: blur of the copy (it has no mips) with a Vogel disk of GLASS_BLUR_TAPS taps.
        // The radius is in PIXELS (isotropic) and each pixel rotates the disk with interleaved
        // gradient noise: thin features (posts, rails, light edges) turn into a smooth blur
        // instead of discrete ghost copies. With low roughness (smooth glass) the radius is
        // under a pixel and it is a single read.
        let blur_px = perceptual_roughness * perceptual_roughness
            * GLASS_BLUR_HEIGHT_FRACTION * scene_size.y * transmission;
        var transmitted_color = vec3<f32>(0.0);
        if (blur_px < 0.75) {
            transmitted_color = textureSampleLevel(scene_color_tex, scene_color_sampler, center_uv, 0.0).rgb;
        } else {
            let noise = fract(52.9829189 * fract(dot(in.clip_position.xy, vec2<f32>(0.06711056, 0.00583715))));
            let angle0 = noise * 2.0 * PI;
            for (var k = 0u; k < GLASS_BLUR_TAPS; k = k + 1u) {
                let fk = f32(k);
                let radius = sqrt((fk + 0.5) / f32(GLASS_BLUR_TAPS)) * blur_px;
                let angle = angle0 + fk * 2.39996323; // golden angle
                let offset_px = vec2<f32>(cos(angle), sin(angle)) * radius;
                let uv = clamp(center_uv + offset_px / scene_size, vec2<f32>(0.001), vec2<f32>(0.999));
                transmitted_color += textureSampleLevel(scene_color_tex, scene_color_sampler, uv, 0.0).rgb;
            }
            transmitted_color = transmitted_color / f32(GLASS_BLUR_TAPS);
        }

        // The sky is already in the copy (sky.wgsl leaves alpha = 0 only to mark "background"), so
        // its color is used as is: through the glass the real sun disc and panorama
        // are seen. Before, where the copy had alpha 0 it was replaced by the IBL environment and the
        // window never showed the sun.
        // glTF: what is transmitted is tinted with the material's base color.
        transmitted_color = transmitted_color * albedo;

        // The color already composes transmission + reflection; alpha=1 avoids blending twice
        // the background that was already sampled. The depth test stays active and depth-write off.
        color = mix(transmitted_color, reflection_color, fresnel_v);
        if (any(material.emissive.rgb > vec3<f32>(0.0))) {
            let emissive_sample = textureSample(emissive_tex, material_sampler, emissive_uv);
            color += emissive_sample.rgb * material.emissive.rgb * material.emissive.w;
        }
        color = apply_fog(color, in.world_position);

        var out: SceneFragmentOutput;
        out.color = vec4<f32>(color, 1.0);
        // Transmission: SSR must not be applied here. This fragment doesn't write
        // depth, so the ray would start from the surface that is BEHIND the
        // glass and its reflection would end up painted over the window (fake reflection).
        // Roughness 1 discards it in `fs_ssr`; the glass already reflects with the IBL.
        out.ssr_material = vec4<f32>(f0, 1.0);
        return out;
    }

    if (any(material.emissive.rgb > vec3<f32>(0.0))) {
        let emissive_sample = textureSample(emissive_tex, material_sampler, emissive_uv);
        color += emissive_sample.rgb * material.emissive.rgb * material.emissive.w;
    }

    color = apply_fog(color, in.world_position);

    // The alpha test goes last: this way no derivative ends up after a `discard`.
    let mode = material.flags.x;
    if (mode > 0.5 && mode < 1.5 && alpha < material.params.w) {
        discard;
    }
    let out_alpha = select(1.0, alpha, mode > 1.5);
    var out: SceneFragmentOutput;
    out.color = vec4<f32>(color, out_alpha);
    out.ssr_material = vec4<f32>(f0, perceptual_roughness);
    return out;
}