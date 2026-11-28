# Rust Engine Editor Sample

A small, optimized 3D renderer and scene editor written in Rust with **wgpu 26** and **winit 0.30**.

It does not try to be a full engine. It is a solid, fast base (PBR, shadows, post-processing, LOD, a basic editor) meant to be **extended with an AI coding agent**: tell your agent what you want and let it work inside the codebase. `AGENTS.md` and `HISTORY.md` exist for that purpose.

## Features

- **Rendering:** glTF 2.0 PBR (metallic/roughness, GGX), image-based lighting from an HDR panorama (or a procedural sky), 2-cascade directional shadows, SSAO, SSR, bloom, sun shafts, fog, auto exposure, FXAA, tone mapping (ACES / Khronos PBR Neutral).
- **glTF:** `KHR_texture_transform`, `KHR_materials_transmission`/`ior`/`specular`/`emissive_strength`, normal/occlusion/emissive maps.
- **Performance:** automatic LOD (meshopt quadric simplification), GPU instancing, shadow-pass LOD, internal resolution scale.
- **Editor:** gizmo (move/rotate/scale), hierarchy with drag-and-drop parenting, multi-selection with outline, undo/redo, primitives (plane, cube, sphere, cylinder, cone), GLB/glTF import, save/load of `.vscene` scenes, settings (`F1`) and statistics (`F3`) panels.

## Requirements

- Rust (stable) and a C++ toolchain (the `meshopt` crate compiles C++; on Windows, the Visual Studio Build Tools that Rust already needs).
- A GPU with Vulkan, DirectX 12 or Metal.

## Run

```
cargo run --release
```

Build only in release mode: the project relies on fat LTO and `codegen-units = 1`, and debug builds are much slower.

`.cargo/config.toml` selects `rust-lld` as the linker on `x86_64-pc-windows-msvc`; delete that file if you prefer the default linker.

On start it loads `assets/model.glb` (a cube) on a ground plane. Optional arguments: `cargo run --release -- path/to/model.glb path/to/sky.hdr`. If `assets/sky.hdr` (or `.png`/`.jpg`) exists it is used as the environment.

Open the example scene with `Ctrl+O` and pick `scenes/example.vscene`. Import your own models with `Ctrl+I`.

## Controls

| Input | Action |
| --- | --- |
| Left click | Select (Ctrl/Shift+click adds or removes) / drag the gizmo |
| Right click | Create menu |
| Middle click / wheel | Pan / zoom |
| `1` `2` `3` | Move / rotate / scale |
| `Tab`, `Del`, `F2`, `Shift+D` | Next object, delete, rename, duplicate |
| `Ctrl+S`, `Ctrl+Shift+S`, `Ctrl+O`, `Ctrl+N` | Save, save as, open, new scene |
| `Ctrl+Z` / `Ctrl+Y` | Undo / redo |
| `Ctrl+I` | Import GLB/glTF |
| `R` | Reset camera |
| `F1` / `F3` | Settings / statistics |
| `F6`, `V`, `F` | Internal scale, VSync, FPS limit |
| `T`, `L`, `[` `]`, `B`, `N`, `K` | Tone mapping, LOD, LOD distance, bloom, fog, vignette |

In the hierarchy, drag rows to parent or unparent (drop on `SCENE ROOT`).

## Working with an AI agent

1. Open the folder in your agent of choice.
2. It should read `AGENTS.md` first, which points to `HISTORY.md`: current state, chronology, fixes that must not be reintroduced, constants and the scene format.
3. Ask for what you want. When a change is finished, the agent adds one or two lines to `HISTORY.md` so the next session starts with context.

## Status

- Developed and tested on Windows with an NVIDIA GTX 1650. Linux and macOS have not been tested.
- Entries marked "Pending validation" in `HISTORY.md` were written without compiling or running them. Expect rough edges.

## License

MIT, see [LICENSE](LICENSE). The license covers the code in this repository only.

## Assets

The repository ships only `assets/model.glb` (a 1 KB cube) and primitive-based example scenes. Third-party models are intentionally not included. If you add assets, make sure their license allows redistribution.
