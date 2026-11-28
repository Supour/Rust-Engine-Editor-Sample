# HISTORY — single project context for Rust Engine Editor Sample

> **This is the only context document.** Read it in full when starting a chat: it takes ~2 minutes.
> **Hard limit: 120 lines / 10 KB.** When adding an entry, if you go over, condense or delete the oldest
> one. Format: `- vNN — what changed and why (files)`. One or two lines, never paragraphs.

## State
- Package `motor`: 3D editor/engine with wgpu 26 + winit 0.30, Rust 2021. Hosted on GitHub; this file stays the condensed context for agents.
- Build **only** with `cargo run --release`: `lto = "fat"`, `codegen-units = 1`, `panic = "abort"`, `strip = true`.
  `[profile.dev.package."*"] opt-level = 3` so that dependencies don't decode textures slowly in debug.
- `.cargo/config.toml` → `linker = "rust-lld.exe"` for `x86_64-pc-windows-msvc` (disable it by deleting that file).
- Default start: `assets/model.glb` (a cube) on a ground plane. Example scene: `scenes/example.vscene` (primitives only, `Ctrl+O`). Bring your own GLB with `Ctrl+I`. F1 settings, F3 metrics.
- Dependencies: wgpu, winit, pollster, env_logger, bytemuck, glam, gltf (`KHR_texture_transform`), serde_json, image (hdr/png/jpeg), half, meshopt (compiles C++, needs a C++ toolchain), fontdue, rfd.
- Code and comments in English. Any change written without compiling remains **pending validation**.

## Controls
Left click select (Ctrl/Shift+click adds or removes) / drag gizmo · right click CREATE menu · middle click pan · wheel zoom ·
`1`/`2`/`3` move/rotate/scale · `Tab` next object · `Del` delete · `F2` rename ·
`Shift+D` duplicate · `Ctrl+S` save · `Ctrl+Shift+S` save as · `Ctrl+O` open scene · `Ctrl+N` new scene · `Ctrl+Z`/`Ctrl+Y` undo/redo ·
`Ctrl+I` import GLB/GLTF · `R` reset camera · `F1` settings · `F3` statistics · `F6` internal scale 100/75/50 % ·
`V` VSync · `F` FPS limit · `T` tone mapping · `L` LOD · `[` `]` LOD distance · `B` bloom · `N` fog · `K` vignette.
In HIERARCHY: drag rows to parent/unparent (onto `SCENE ROOT`), arrow to collapse; there are no cycles.
The old `P`/`U` buttons no longer exist.

## Tunable constants
`main.rs`: `LOD_ERROR_PIXELS` 1.0 · `LOD_MIN_TRI_PIXELS` 3.0 · `LOD_DENSITY_MAX_ERROR_PIXELS` 2.0 · `LOD_PIXELS_MIN/MAX` 0.05/64 ·
`SHADOW_HEAVY_TRIS` 2,000,000, `SHADOW_HEAVY_INTERVAL` 100 ms · `SHADOW_FIT_MIN/MAX_DISTANCE` 6/250 and `SHADOW_FIT_MOVE_FRACTION` 0.10 · `BLOOM_INTENSITY` 0.08 · `VIGNETTE_STRENGTH` 0.35 ·
`FOG_DENSITY` 0.008, `FOG_HEIGHT_FALLOFF` 0.20.
`lod.rs`: `LOD_AREA_LOSS_WEIGHT` 0.1 · `LOD_RATIOS`/`LOD_MIN_BASE_TRIS`/`LOD_MIN_TRIS` · `LOD_MIN_KEEP_FRACTION` 0.25 / `LOD_MIN_KEEP_TRIS` 2,000 · `USE_MESHOPT` · `CACHE_SIZE` 32.
`model.rs`: `LOD_FOOTPRINT_FILL` 0.3. `bloom.wgsl`: `THRESHOLD` 1.0, `KNEE` 0.5. `font.rs`: `FONT_PX_PER_SCALE` 9.6.
`settings.rs`: `LOD_DISTANCE_SCALES` x0.5…x8 (default x1.0). SSAO: intensity 0.35–1.60, radius 1.0–4.5, quality 4/8/12 samples.

## `scene.vscene` format
UTF-8 text, header `RUSTENGINE_SCENE|2` (the reader accepts `|1`; its objects enter as roots).
`SELECTED|index` or `SELECTED|-`. Each line:
`OBJ|source|visible|name_hex|px|py|pz|qx|qy|qz|qw|sx|sy|sz|parent_index`.
**Local** transform; `parent_index` is another `OBJ` or `-`. `source`: `G` ground, `S` test sphere,
`E` empty group, `P:0…4` plane/cube/sphere/cylinder/cone, `M:hex` UTF-8 path to the GLB/GLTF (external reference, not embedded).
Optional line `# CAMERA|ex|ey|ez|tx|ty|tz` as a comment (old readers ignore it); on load the view is restored.
The reader trims each field with `trim` (tolerates CRLF and spaces) and validates fields, finiteness, non-zero quaternion, scales, indices and cycles before replacing the scene.

## Chronology (most recent on top)
- Repo prepared for GitHub: third-party model and the scene that referenced missing assets removed, `scenes/example.vscene` (primitives), README, `.gitignore`, `Cargo.toml` metadata, MIT license, window title. Not compiled.
- **Pending validation** — rough glass (transmission) showed ghost copies of posts/edges (it was the 5-tap diagonal blur of the scene copy, not SSR; SSR is already off under glass): now a 16-tap Vogel disk with per-pixel rotation and the radius in pixels, `GLASS_BLUR_TAPS`/`GLASS_BLUR_HEIGHT_FRACTION` (`shader.wgsl`). Not compiled.
- **Pending validation** — shadow that disappeared when moving the camera away: the old framing left receivers beyond the light's far plane and `cascade_shadow` took them as lit; the `z <= 1` cap is removed (the depth is already clamped to 1) (`shader.wgsl`).
- **Pending validation** — auto exposure measured at most every 1/60 s with the accumulated `dt` (`EXPOSURE_MEASURE_INTERVAL`); hierarchy signature with our own FNV hasher instead of SipHash (`main.rs`, `settings.rs`).
- **Pending validation** — shadows: seam/poles of sphere, cylinder and cone with identical positions (1e-7 gaps let threads of light into the shadow); opaque shadow pass WITHOUT fragment shader (4 pipelines: `mask*2+double_sided`); `directional_shadow` samples a single cascade outside the band and nothing if n·l<=0; the HDR copy only if there are transparent objects (`model.rs`, `main.rs`, `shader.wgsl`).
- Named scenes: `document_path` in the editor (default `scene.vscene`); `Ctrl+S` saves there, `Ctrl+Shift+S` "Save as…" (the dialog starts in `scenes/`), `Ctrl+O` opens any `.vscene` and `Ctrl+N` leaves only the ground. Atomic save (`.tmp` → `.bak` → rename) and relative paths are resolved against the scene folder, the root and `assets/` (`main.rs`, `settings.rs`).
- Imported transparencies: `alphaMode: BLEND` without an alpha channel (JPEG/gray PNG) becomes opaque with depth bias — it enters the scene copy and is seen through the glass without z-fighting; transmission uses the sky pixel from the copy and shows the sun disc (`model.rs`, `shader.wgsl`, `main.rs`). The 16 scene pipelines are `blend*4 + double_sided*2 + bias` and the array follows that same order.
- Sun shafts (god rays) at half resolution: sky mask (depth 0) with a Gaussian lobe over the sun position, 24-sample radial blur and added in linear in the composite, so bloom and exposure treat them as light; toggle and intensity in F1 > Image (`godrays.wgsl`, `post.wgsl`, `main.rs`).
- Auto exposure: geometric mean with the sky weighing 0.35 (excluding it inverted the response when looking at the sun), center weight and 0.8 s adaptation in a 1x1 pass (`exposure.wgsl`); relative correction bounded to 0.4–2.5x with strength exponent, key and strength in F1 > Image (`post.wgsl`, `main.rs`).
- Shadows in 2 cascades in one texture (one layer each): the near one reaches a bit beyond the target and the far one covers the rest with overlap; the shader picks by distance with a blend band and each cascade carries its own bias (`main.rs`, `shader.wgsl`).
- Shadow contact: bias in map texels (not NDC), < 1 texel, with half a texel along the normal in the vertex; minimum light framing 25 → 6 m, texel ~3x finer up close (`main.rs`, `shader.wgsl`).
- SSR refined: discards sky, glass, silhouettes and back/grazing hits; roughness cutoff 0.5 and depth-guided upsample (`post.wgsl`, `shader.wgsl`).
- Shadows framed to the view: the light's orthographic projection fits the visible volume (scene radius + camera distance, cap 250 m) and is redone if the camera moves >10 % of the framing (`main.rs`).
- Multi-selection: Ctrl/Shift+click adds or removes; mask with id per object and the outline only paints silhouettes (farthest neighbor) and seams between selected objects, never occluders or contacts; a simple click collapses to one (`main.rs`, `post.wgsl`).
- LOD reduction cap: 25 % of the triangles on small meshes and never fewer than 2,000 on large ones (`LOD_MIN_KEEP_FRACTION`/`LOD_MIN_KEEP_TRIS`, `lod.rs`); with only 25 % the 502,000 one stayed at one level.
- Post in four passes: AO/SSR at half resolution, composite with bloom, FXAA+dithering in `final.wgsl`.

## Fixes that must not be reintroduced
- Black screen: the scene pass's HDR needs `StoreOp::Store` because tone mapping reads it.
- Bind groups: only 0–3; the shadow map lives in group 0 (binding 1) with its PCF sampler (2). Don't touch `max_bind_groups`.
- With `Arc<BindGroup>` in `set_bind_group` you must pass `.as_ref()` (wgpu 26).
- Selection outline: R8 mask with `CompareFunction::Equal` against the scene depth + outer edge detection in `post.wgsl`. No wireframe or inflated hull; WGSL doesn't allow assigning swizzles (`clip.xy += …`).
- `KHR_texture_transform`: applicable to base color, metallic/roughness and emissive; `NormalTexture`/`OcclusionTexture` don't expose the typed API, don't call it there (it gave E0599).
- A resource can't be attachment and binding in the same pass: AO and SSR write their texture, so they use `trace_bind_group` (only what they read) and the composite uses another bind group. wgpu also requires **all** the module's globals to be in the layout, even if the function doesn't use them (hence bindings 7/8 of the trace layout, with the HDR bound).
- Scene saving: use `write_scene_file` (`.tmp` → `.bak` → rename); never a direct `fs::write` over the good file.
- Rug z-fighting: minimal bias (`constant: 2`, `slope_scale: 1.0`) only in the blend pipeline or in the opaque one with `depth_bias`, never in the normal opaque.
- Framing: don't delete objects just for being far away in general; only the framing mask decides what counts for center/radius/shadows.
- Normals in instancing: cofactors (`[m1×m2, m2×m0, m0×m1] / det`), equivalent to inverse-transpose.
- `glass` materials without `KHR_materials_transmission` use a fallback (transmission 1, IOR 1.5, roughness ≤ 0.12).

## Known pending
- Validate on screen and measure FPS (F3) the grass LOD; compare with density LOD off.
- SSR and SSAO are screen-space approximations: no temporal denoiser or GTAO.
- No `KHR_materials_volume`, separate SSAO/GTAO, DOF, real volumetrics (the sun shafts are screen-space) or POM.
