// Auto exposure: scene luminance measured the way a camera would.
//
//   - Geometric mean (log2) of luminance: the sun or a specular highlight doesn't drag it.
//   - The sky (depth 0 in reverse-Z) weighs less than geometry, but it does weigh: counting only
//     the geometry inverted the response (looking at the sun you see the faces in shadow, the
//     mean dropped and the exposure opened up). This way the framing rules, as in a camera,
//     without a huge background swallowing the measurement.
//   - 2x2 pixel blocks and a bit more weight at the center: stable measurement while moving.
//   - Exponential temporal adaptation (`dt` / `tau`): the image doesn't jump in brightness per frame.
//
// A single fragment over a 1x1 target (~1,000 reads per frame): no chained reductions
// or CPU readback. The composite applies `key / mean` with its limits.

struct Exposure {
    /// Frame time delta, in seconds.
    dt: f32,
    /// Adaptation time constant (s); 0 = instantaneous.
    tau: f32,
    _pad0: f32,
    _pad1: f32,
};

@group(0) @binding(0) var hdr: texture_2d<f32>;
@group(0) @binding(1) var scene_depth: texture_depth_2d;
/// Adapted luminance from the previous frame.
@group(0) @binding(2) var previous: texture_2d<f32>;
@group(0) @binding(3) var<uniform> exposure: Exposure;

const GRID: i32 = 16;
/// Per-sample ceiling: a sun pixel must not dominate the mean.
const MAX_SAMPLE_LUMINANCE: f32 = 64.0;
const MIN_SAMPLE_LUMINANCE: f32 = 1e-4;
const LUMA: vec3<f32> = vec3<f32>(0.2126, 0.7152, 0.0722);
/// Sky weight relative to geometry (1.0). Enough for the sun in frame to close
/// the exposure, but without the background deciding the brightness of what is being looked at.
const SKY_WEIGHT: f32 = 0.35;

@vertex
fn vs_main(@builtin(vertex_index) i: u32) -> @builtin(position) vec4<f32> {
    let x = f32((i << 1u) & 2u);
    let y = f32(i & 2u);
    return vec4<f32>(x * 2.0 - 1.0, y * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn fs_main() -> @location(0) vec4<f32> {
    let dims = vec2<i32>(textureDimensions(hdr));
    let last = dims - vec2<i32>(1);
    let cell = max(dims / GRID, vec2<i32>(1));
    var sum = 0.0;
    var total_weight = 0.0;
    for (var y = 0; y < GRID; y += 1) {
        for (var x = 0; x < GRID; x += 1) {
            var block = 0.0;
            var count = 0.0;
            for (var by = 0; by < 2; by += 1) {
                for (var bx = 0; bx < 2; bx += 1) {
                    let texel = clamp(
                        vec2<i32>(x, y) * cell + vec2<i32>(bx, by) * (cell / 2) + cell / 4,
                        vec2<i32>(0),
                        last,
                    );
                    let depth = textureLoad(scene_depth, texel, 0);
                    let color = textureLoad(hdr, texel, 0).rgb;
                    let lum = log2(clamp(dot(color, LUMA), MIN_SAMPLE_LUMINANCE, MAX_SAMPLE_LUMINANCE));
                    let environment_weight = select(1.0, SKY_WEIGHT, depth <= 0.0);
                    block += lum * environment_weight;
                    count += environment_weight;
                }
            }
            if (count > 0.0) {
                // Position weight: 1.0 at the center, 0.7 at the corners.
                let ndc = (vec2<f32>(f32(x) + 0.5, f32(y) + 0.5) / f32(GRID)) * 2.0 - 1.0;
                let weight = 1.0 - 0.15 * dot(ndc, ndc);
                sum += (block / count) * weight;
                total_weight += weight;
            }
        }
    }

    let prev = textureLoad(previous, vec2<i32>(0), 0).r;
    // With no geometry in view (sky only) the previous measurement is kept.
    let measured = select(
        exp2(clamp(sum / max(total_weight, 1e-4), -20.0, 20.0)),
        prev,
        total_weight <= 0.0,
    );
    let speed = select(1.0, 1.0 - exp(-exposure.dt / max(exposure.tau, 1e-3)), exposure.tau > 0.0);
    return vec4<f32>(mix(prev, measured, clamp(speed, 0.0, 1.0)), 0.0, 0.0, 1.0);
}
