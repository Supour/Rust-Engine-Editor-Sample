//! Optimization of heavy meshes, with no external dependencies:
//!  - reordering of triangles and vertices for the GPU's vertex cache
//!    (Tom Forsyth's algorithm);
//!  - LOD chain via vertex clustering: each level
//!    reuses the same vertex buffer and only changes the index list.

use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

/// Meshes with at least this many triangles are optimized and get LODs.
/// It used to be 8000: a grass tuft (≈1,500-2,300 triangles) repeated 5000 times
/// weighs millions of triangles and always stayed at maximum detail. Meshes now
/// have an optimized vertex cache and the LOD is cheap to build on load, so the
/// threshold drops to a size where a small mesh can be one more instance out of thousands.
pub const LOD_MIN_BASE_TRIS: usize = 300;
/// Fraction of triangles that each level tries to keep relative to the original mesh.
const LOD_RATIOS: [f32; 5] = [0.5, 0.25, 0.12, 0.06, 0.03];
/// No levels with fewer triangles than this are generated. (It used to be 150: with meshes of ~2,000
/// triangles it cut the LOD at the third level; meshes of more than 8000 don't change.)
const LOD_MIN_TRIS: usize = 32;
/// Reduction cap on small meshes: no level drops below this fraction of the
/// original triangles. `LOD_MIN_TRIS` is only an absolute floor and protects nothing on
/// large meshes: a 20,000-triangle sphere reached the 3 % level (600) and from afar
/// looked hollow. Raise it for more quality, lower it for more performance; 0.0 disables it.
const LOD_MIN_KEEP_FRACTION: f32 = 0.25;
/// And no level drops below this number of triangles, however large the mesh: from
/// about 2,000 on, any shape still closes up and looks whole. On meshes of more than 8,000
/// triangles this floor rules instead of the 25 %, so they keep the whole chain of levels
/// and performance doesn't sink when moving away (the 502,000 one stayed at a single level).
const LOD_MIN_KEEP_TRIS: usize = 2_000;

/// Triangle floor of a level: 25 % of the mesh, but never above
/// `LOD_MIN_KEEP_TRIS` (large meshes) nor below `LOD_MIN_TRIS` (tiny meshes).
fn lod_triangle_floor(base_tris: usize) -> usize {
    ((base_tris as f32 * LOD_MIN_KEEP_FRACTION) as usize)
        .min(LOD_MIN_KEEP_TRIS)
        .max(LOD_MIN_TRIS)
}
/// Weight of the lost surface in the error of each LOD level, measured as fractions
/// of the mesh size. meshopt's error only measures how far the vertices move, and
/// on "thin" meshes (grass, leaves, cloth) it can be tiny even if the level removes almost
/// all the surface: the 2298-triangle grass tuft stayed at 68 (9 % of its area)
/// with 0.6 px of error and was seen disappearing a meter from the camera. With 0.1, losing 40 %
/// of the surface counts as moving the vertices 4 % of the mesh size, so that
/// level only appears when it is truly far away (and up close the full mesh rules).
const LOD_AREA_LOSS_WEIGHT: f32 = 0.1;
/// Simulated cache size in Forsyth's algorithm.
const CACHE_SIZE: usize = 32;

fn vertex_score(cache_pos: i32, live_triangles: u32) -> f32 {
    if live_triangles == 0 {
        return -1.0;
    }
    let mut score = 0.0;
    if cache_pos >= 0 {
        if cache_pos < 3 {
            // The last three vertices used are worth the same so as not to favor the internal order.
            score = 0.75;
        } else {
            let scaler = 1.0 / (CACHE_SIZE as f32 - 3.0);
            score = (1.0 - (cache_pos as f32 - 3.0) * scaler).powf(1.5);
        }
    }
    // Prioritizes finishing off vertices with few pending triangles.
    score + 2.0 * (live_triangles as f32).powf(-0.5)
}

/// Reorders the triangles to reuse vertices in the transform cache.
/// Returns `None` if the index list is not valid (the caller keeps the original).
pub fn optimize_vertex_cache(indices: &[u32], vertex_count: usize) -> Option<Vec<u32>> {
    let tri_count = indices.len() / 3;
    if tri_count == 0 || indices.len() % 3 != 0 {
        return None;
    }
    let mut live = vec![0u32; vertex_count];
    for &i in indices {
        let i = i as usize;
        if i >= vertex_count {
            return None;
        }
        live[i] += 1;
    }

    // Vertex -> triangles adjacency (CSR format).
    let mut offsets = vec![0usize; vertex_count + 1];
    for v in 0..vertex_count {
        offsets[v + 1] = offsets[v] + live[v] as usize;
    }
    let mut fill = offsets.clone();
    let mut adjacency = vec![0u32; indices.len()];
    for t in 0..tri_count {
        for k in 0..3 {
            let v = indices[t * 3 + k] as usize;
            adjacency[fill[v]] = t as u32;
            fill[v] += 1;
        }
    }

    let mut vscore: Vec<f32> = live.iter().map(|&l| vertex_score(-1, l)).collect();
    let mut emitted = vec![false; tri_count];
    let mut out: Vec<u32> = Vec::with_capacity(indices.len());
    let mut cache: Vec<u32> = Vec::with_capacity(CACHE_SIZE + 4);
    let mut scratch: Vec<u32> = Vec::with_capacity(CACHE_SIZE + 4);
    let mut evicted: Vec<u32> = Vec::with_capacity(8);
    let mut cursor = 0usize;
    let mut next: Option<usize> = None;

    for _ in 0..tri_count {
        let t = match next.take() {
            Some(t) => t,
            None => {
                // No candidates in the cache: next pending triangle in original order.
                while cursor < tri_count && emitted[cursor] {
                    cursor += 1;
                }
                if cursor >= tri_count {
                    break;
                }
                cursor
            }
        };
        emitted[t] = true;
        let tri = [indices[t * 3], indices[t * 3 + 1], indices[t * 3 + 2]];
        out.extend_from_slice(&tri);
        for &v in &tri {
            live[v as usize] -= 1;
        }

        // New cache: the triangle's vertices first, then the previous ones.
        scratch.clear();
        scratch.push(tri[0]);
        if tri[1] != tri[0] {
            scratch.push(tri[1]);
        }
        if tri[2] != tri[0] && tri[2] != tri[1] {
            scratch.push(tri[2]);
        }
        for &v in &cache {
            if v != tri[0] && v != tri[1] && v != tri[2] {
                scratch.push(v);
            }
        }
        evicted.clear();
        if scratch.len() > CACHE_SIZE {
            evicted.extend_from_slice(&scratch[CACHE_SIZE..]);
            scratch.truncate(CACHE_SIZE);
        }
        std::mem::swap(&mut cache, &mut scratch);

        for &v in &evicted {
            vscore[v as usize] = vertex_score(-1, live[v as usize]);
        }
        for (pos, &v) in cache.iter().enumerate() {
            vscore[v as usize] = vertex_score(pos as i32, live[v as usize]);
        }

        // Best pending triangle among those touching vertices of the cache.
        let mut best_score = -1.0f32;
        for &v in &cache {
            let v = v as usize;
            for &u in &adjacency[offsets[v]..offsets[v + 1]] {
                let u = u as usize;
                if emitted[u] {
                    continue;
                }
                let score = vscore[indices[u * 3] as usize]
                    + vscore[indices[u * 3 + 1] as usize]
                    + vscore[indices[u * 3 + 2] as usize];
                if score > best_score {
                    best_score = score;
                    next = Some(u);
                }
            }
        }
    }

    if out.len() == indices.len() {
        Some(out)
    } else {
        None
    }
}

/// Reorders the vertices by their first use in `indices` (improves memory reads)
/// and rewrites the indices. Vertices that no triangle uses are discarded.
pub fn optimize_vertex_fetch<V: Copy>(vertices: &[V], indices: &mut [u32]) -> Vec<V> {
    let mut remap = vec![u32::MAX; vertices.len()];
    let mut out: Vec<V> = Vec::with_capacity(vertices.len());
    for index in indices.iter_mut() {
        let old = *index as usize;
        if remap[old] == u32::MAX {
            remap[old] = out.len() as u32;
            out.push(vertices[old]);
        }
        *index = remap[old];
    }
    out
}

// ---------------------------------------------------------------- LOD

/// Cheap hasher for u64 keys (the default SipHash is slow for millions of vertices).
#[derive(Default, Clone, Copy)]
struct KeyHasher(u64);

impl Hasher for KeyHasher {
    fn finish(&self) -> u64 {
        self.0
    }

    fn write(&mut self, bytes: &[u8]) {
        for &b in bytes {
            self.0 = (self.0 ^ b as u64).wrapping_mul(0x0100_0000_01b3);
        }
    }

    fn write_u64(&mut self, n: u64) {
        let mixed = (n ^ (n >> 29)).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        self.0 = mixed ^ (mixed >> 32);
    }
}

type CellMap = HashMap<u64, u32, BuildHasherDefault<KeyHasher>>;

/// Assigns each vertex the index of its cell in a uniform grid of size `cell`.
fn assign_cells(positions: &[[f32; 3]], min: [f32; 3], cell: f32, ids: &mut [u32], map: &mut CellMap) {
    map.clear();
    let inv = 1.0 / cell;
    for (i, p) in positions.iter().enumerate() {
        let cx = (((p[0] - min[0]) * inv) as u64) & 0x1F_FFFF;
        let cy = (((p[1] - min[1]) * inv) as u64) & 0x1F_FFFF;
        let cz = (((p[2] - min[2]) * inv) as u64) & 0x1F_FFFF;
        let key = cx | (cy << 21) | (cz << 42);
        let next = map.len() as u32;
        ids[i] = *map.entry(key).or_insert(next);
    }
}

/// A triangle survives if its three vertices fall into different cells.
fn count_triangles(indices: &[u32], ids: &[u32]) -> usize {
    let mut count = 0;
    for tri in indices.chunks_exact(3) {
        let a = ids[tri[0] as usize];
        let b = ids[tri[1] as usize];
        let c = ids[tri[2] as usize];
        if a != b && b != c && a != c {
            count += 1;
        }
    }
    count
}

/// Representative vertex of each cell: the one closest to the cell's centroid.
fn representatives(positions: &[[f32; 3]], ids: &[u32], cells: usize) -> Vec<u32> {
    let mut sum = vec![[0.0f64; 3]; cells];
    let mut count = vec![0u32; cells];
    for (i, p) in positions.iter().enumerate() {
        let c = ids[i] as usize;
        for k in 0..3 {
            sum[c][k] += p[k] as f64;
        }
        count[c] += 1;
    }
    let mut rep = vec![u32::MAX; cells];
    let mut best = vec![f64::INFINITY; cells];
    for (i, p) in positions.iter().enumerate() {
        let c = ids[i] as usize;
        let n = count[c] as f64;
        let dx = p[0] as f64 - sum[c][0] / n;
        let dy = p[1] as f64 - sum[c][1] / n;
        let dz = p[2] as f64 - sum[c][2] / n;
        let d = dx * dx + dy * dy + dz * dz;
        if d < best[c] {
            best[c] = d;
            rep[c] = i as u32;
        }
    }
    rep
}

/// Generates LOD levels with our own vertex clustering (no dependencies; blockier).
/// Generates progressively coarser LOD levels (index lists over the same vertices).
/// Returns an empty list if the mesh is too small to be worth it.
/// Each level comes with its geometric error (cell size, in mesh units):
/// no vertex moves more than that, and it is used to pick the level according to the
/// error projected on screen.
#[allow(dead_code)]
pub fn build_lod_chain_clustering(positions: &[[f32; 3]], indices: &[u32]) -> Vec<(Vec<u32>, f32)> {
    let mut levels: Vec<(Vec<u32>, f32)> = Vec::new();
    let base_tris = indices.len() / 3;
    if base_tris < LOD_MIN_BASE_TRIS || positions.is_empty() {
        return levels;
    }

    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    for p in positions {
        for k in 0..3 {
            min[k] = min[k].min(p[k]);
            max[k] = max[k].max(p[k]);
        }
    }
    let dx = max[0] - min[0];
    let dy = max[1] - min[1];
    let dz = max[2] - min[2];
    let diag = (dx * dx + dy * dy + dz * dz).sqrt();
    if !diag.is_finite() || diag <= 1.0e-6 {
        return levels;
    }

    let mut ids = vec![0u32; positions.len()];
    let mut map: CellMap = HashMap::with_capacity_and_hasher(positions.len() / 2, Default::default());
    let mut prev_tris = base_tris;
    let mut lo_cell = diag / 2048.0;
    let floor_tris = lod_triangle_floor(base_tris);

    for ratio in LOD_RATIOS {
        let target = (base_tris as f32 * ratio) as usize;
        if target < floor_tris {
            break;
        }
        // Geometric bisection of the cell size until it gets close to the triangle target.
        let mut lo = lo_cell;
        let mut hi = diag;
        for _ in 0..8 {
            let mid = (lo * hi).sqrt();
            assign_cells(positions, min, mid, &mut ids, &mut map);
            if count_triangles(indices, &ids) > target {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        assign_cells(positions, min, hi, &mut ids, &mut map);
        let rep = representatives(positions, &ids, map.len());

        let mut out: Vec<u32> = Vec::with_capacity(target * 3 + 3);
        for tri in indices.chunks_exact(3) {
            let a = ids[tri[0] as usize];
            let b = ids[tri[1] as usize];
            let c = ids[tri[2] as usize];
            if a != b && b != c && a != c {
                out.push(rep[a as usize]);
                out.push(rep[b as usize]);
                out.push(rep[c as usize]);
            }
        }
        lo_cell = hi;
        let tris = out.len() / 3;
        if tris < LOD_MIN_TRIS {
            break;
        }
        // The target may land right on the floor and end up a few dozen below:
        // that margin must not make us lose the farthest allowed level.
        if tris * 100 < floor_tris * 98 {
            break;
        }
        // If it barely reduces relative to the previous level, it adds nothing.
        if tris * 10 > prev_tris * 9 {
            continue;
        }
        prev_tris = tris;
        levels.push((out, hi));
    }
    levels
}

// ---------------------------------------------------------------- LOD con meshopt

/// `true`: levels are generated with meshopt (quadric edge collapse, much better
/// quality). `false`: falls back to the vertex clustering above.
const USE_MESHOPT: bool = true;

/// Generates the LOD levels of a heavy mesh. Each level is an index list over
/// the same vertices, with its error (in mesh units): the geometric one from the
/// simplification or the one from the surface it has lost, whichever is larger.
pub fn build_lod_chain(positions: &[[f32; 3]], indices: &[u32]) -> Vec<(Vec<u32>, f32)> {
    if USE_MESHOPT {
        build_lod_chain_meshopt(positions, indices)
    } else {
        build_lod_chain_clustering(positions, indices)
    }
}

/// Total surface (sum of the triangle areas) of an index list.
fn surface_area(positions: &[[f32; 3]], indices: &[u32]) -> f32 {
    let mut sum = 0.0f64;
    for tri in indices.chunks_exact(3) {
        let (a, b, c) = (positions[tri[0] as usize], positions[tri[1] as usize], positions[tri[2] as usize]);
        let u = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        let v = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let cx = u[1] * v[2] - u[2] * v[1];
        let cy = u[2] * v[0] - u[0] * v[2];
        let cz = u[0] * v[1] - u[1] * v[0];
        sum += 0.5 * f64::from(cx * cx + cy * cy + cz * cz).sqrt();
    }
    sum as f32
}

/// Simplification with meshopt. Everything the crate touches is in this function.
/// Each level is simplified from the original mesh so that the reported error is
/// relative to the original (it doesn't accumulate between levels).
fn build_lod_chain_meshopt(positions: &[[f32; 3]], indices: &[u32]) -> Vec<(Vec<u32>, f32)> {
    let mut levels: Vec<(Vec<u32>, f32)> = Vec::new();
    let base_tris = indices.len() / 3;
    if base_tris < LOD_MIN_BASE_TRIS || positions.is_empty() {
        return levels;
    }

    // meshopt returns the error relative to the mesh's largest extent.
    let mut min = [f32::INFINITY; 3];
    let mut max = [f32::NEG_INFINITY; 3];
    for p in positions {
        for k in 0..3 {
            min[k] = min[k].min(p[k]);
            max[k] = max[k].max(p[k]);
        }
    }
    let extent = (max[0] - min[0]).max(max[1] - min[1]).max(max[2] - min[2]);
    if !extent.is_finite() || extent <= 1.0e-6 {
        return levels;
    }

    // Only the positions are read: 3 f32 per vertex, with no offset.
    let bytes: &[u8] = bytemuck::cast_slice(positions);
    let adapter = match meshopt::VertexDataAdapter::new(bytes, std::mem::size_of::<[f32; 3]>(), 0) {
        Ok(adapter) => adapter,
        Err(_) => return levels,
    };

    // Original surface, to measure how much "material" each level removes.
    let base_area = surface_area(positions, indices);
    let floor_tris = lod_triangle_floor(base_tris);

    let mut prev_tris = base_tris;
    for ratio in LOD_RATIOS {
        let target_tris = (base_tris as f32 * ratio) as usize;
        if target_tris < floor_tris {
            break;
        }
        let mut relative_error = 0.0f32;
        // `target_count` is in indices (3 per triangle); the maximum allowed error is
        // 1.0 (the whole mesh) so that the target triangle count rules.
        let out = meshopt::simplify(
            indices,
            &adapter,
            target_tris * 3,
            1.0,
            meshopt::SimplifyOptions::empty(),
            Some(&mut relative_error),
        );
        let tris = out.len() / 3;
        if tris < LOD_MIN_TRIS {
            break;
        }
        // `simplify` returns at most the target and may end a few dozen below.
        // When the target lands right on the floor (e.g. 576 out of 2,304) that margin must not
        // make us lose the farthest allowed level; it is only discarded if it overshoots for real.
        if tris * 100 < floor_tris * 98 {
            break;
        }
        // If it barely reduces relative to the previous level, it adds nothing.
        if tris * 10 > prev_tris * 9 {
            continue;
        }
        // Effective error: meshopt's geometric one and, if the level has eaten surface
        // (grass, leaves), the proportional part that is missing. It is compared in pixels just as
        // before, so up close it is rejected and from afar (where it isn't seen) it is used.
        let area_ratio = if base_area > 1.0e-9 {
            (surface_area(positions, &out) / base_area).min(1.0)
        } else {
            1.0
        };
        let surface_loss = LOD_AREA_LOSS_WEIGHT * extent * (1.0 - area_ratio);
        prev_tris = tris;
        levels.push((out, (relative_error * extent).max(surface_loss)));
    }
    levels
}

#[cfg(test)]
mod tests {
    use super::*;

    /// UV sphere: `rings` x `segments` quads, two triangles per quad.
    fn uv_sphere(segments: usize, rings: usize) -> (Vec<[f32; 3]>, Vec<u32>) {
        let mut positions = Vec::new();
        for y in 0..=rings {
            let theta = y as f32 / rings as f32 * std::f32::consts::PI;
            for x in 0..=segments {
                let phi = x as f32 / segments as f32 * std::f32::consts::TAU;
                positions.push([
                    theta.sin() * phi.cos(),
                    theta.cos(),
                    theta.sin() * phi.sin(),
                ]);
            }
        }
        let row = segments + 1;
        let mut indices = Vec::with_capacity(rings * segments * 6);
        for y in 0..rings {
            for x in 0..segments {
                let a = (y * row + x) as u32;
                let b = a + 1;
                let c = ((y + 1) * row + x) as u32;
                let d = c + 1;
                indices.extend_from_slice(&[a, c, b, b, c, d]);
            }
        }
        (positions, indices)
    }

    /// A large mesh must keep the WHOLE chain (the 25 % target landed right on the
    /// floor and `simplify` returned a few dozen fewer, so all the levels were lost)
    /// and the farthest level cannot drop below `LOD_MIN_KEEP_TRIS`.
    #[test]
    fn large_meshes_keep_the_whole_chain() {
        let (positions, indices) = uv_sphere(512, 512);
        assert!(indices.len() / 3 > 500_000);
        let levels = build_lod_chain(&positions, &indices);
        assert_eq!(levels.len(), LOD_RATIOS.len(), "some LOD level was lost");
        let coarsest = levels.last().unwrap().0.len() / 3;
        assert!(
            coarsest >= LOD_MIN_KEEP_TRIS,
            "the farthest level ended up at {coarsest} triangles"
        );
    }

    /// On small meshes the 25 % rules: the farthest level must not undo the shape.
    #[test]
    fn small_meshes_respect_the_relative_floor() {
        let (positions, indices) = uv_sphere(32, 32);
        let floor = lod_triangle_floor(indices.len() / 3);
        let levels = build_lod_chain(&positions, &indices);
        let coarsest = levels.last().unwrap().0.len() / 3;
        assert!(coarsest * 100 >= floor * 98, "{coarsest} triangles < floor {floor}");
    }
}

