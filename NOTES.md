# HydraFast.jl — progress notes

Machine: Intel i7-9700K (8 cores, no HT), 32 GB, GTX 1080 Ti, Windows 11, Julia 1.11.4.
(This development machine is the target machine of TASK.md.)

## Status

| Milestone | State |
|---|---|
| M1 core, legacy-exact | in progress |
| M2 threads, chord Newton | – |
| M3 Heun, TR-BDF2, adaptive Δt | – |
| M4 GUI viewer | – |
| M5 analytic element derivatives | – |
| M6 model fixes behind flags | – |

## Log

- Skeleton: package layout, `Params`/`Options`, `Mesh`, element/assembly/solver API stubs,
  `Snapshot`/`StepStats`/`Run` types.
- No git remote is configured, so "push" in CLAUDE.md is skipped (commits are local only).

## Needs manual check on the user's PC

(none yet)
