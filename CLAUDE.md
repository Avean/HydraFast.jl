# HydraFast.jl — working rules

The full specification is in `TASK.md`. Read it at the start of every session and continue
with the first milestone that is not finished. Record progress in `NOTES.md`
(what is done, what is next, measured numbers).

- Language: Julia ≥ 1.10. Code, comments, commit messages in English.
- Run `julia --project -e 'using Pkg; Pkg.test()'` before every commit; never commit red tests.
- Small commits, one logical step each.
- `prototype/` is read-only reference material. The reference repo `Hydra_General`
  (path in env `HYDRA_REPO`) must never be edited; patches needed to run it live in `legacy/`.
- No non-const globals, concrete types, no allocations in inner loops, StaticArrays for
  element data. Check allocations with `@allocated` when touching assembly or solver code.
- Defaults reproduce the reference model exactly; every behavioural change sits behind an
  option in `Options` and is listed in `CHANGES.md`.
- Performance claims only from measurements (`bench/benchmarks.jl`), with machine and thread count.
- GPU compute is out of scope (the GUI renders with OpenGL as usual).
- The GUI (M4) is a package extension on GLMakie; rendering on the main thread, simulation in a
  separate task, data passed only as snapshots. Never let the GUI block the solver or vice versa.
- If a decision is not covered by `TASK.md` and changes results, ask before implementing it.
- Parallelise with subagents as described in TASK.md §8: lead owns interfaces and merges; one
  worktree per subagent; no two agents on the same file; independent verification before closing a track.

## Autonomy
Work through M1 → M6 without stopping for confirmation. After each milestone: tests green,
commit, push, and a short status entry in `NOTES.md` (done, measured numbers, open points);
then continue immediately.

Stop and ask the user only if:
1. a test or acceptance criterion still fails after three different fix attempts;
2. results differ from the reference (Hydra_General) beyond the tolerances in TASK.md and the
   cause is unclear;
3. a decision not covered by TASK.md would change simulation results or the public API;
4. the environment blocks progress (a package cannot be installed, access is missing).
When you stop, say exactly what failed, what you tried, and what you need.

Do not stop for things that need the user's own machine (visual check of the GUI, benchmarks on
the i7-9700K): implement them, test what can be tested headless, list them in `NOTES.md` under
“Needs manual check on the user's PC”, and continue.
