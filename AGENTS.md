# AGENTS.md — instructions for agents

**Before touching anything: read `HISTORY.md` in full.** It is the only project context document
(state, chronology, fixes that must not be reintroduced, controls, constants and scene format).

Project rules:
- Build **only** with `cargo run --release` (fat LTO, `codegen-units = 1`). Do not propose intermediate profiles:
  a `fastdev` profile was tried and it performed noticeably worse.
- The project's memory is `HISTORY.md` (short on purpose); git history does not replace it.
- Do not add third-party models, textures or HDRIs unless their license allows redistribution; record author, license and source next to the file. Never commit assets from marketplaces that forbid redistributing the file itself.
- If you only reviewed the code and did not compile and run it, say so (do not claim that it works).
- Do not reintroduce what is listed under "Fixes that must not be reintroduced".
- When you finish a change, add **one or two lines** at the top of the chronology in `HISTORY.md` and respect its
  limit (120 lines / 10 KB): condense or delete the oldest entry before going over.
