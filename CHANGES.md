# Deviations from the reference (Hydra_General)

Every behavioural difference between HydraFast and `Hydra_General` is listed here, with the
option that switches it. Defaults reproduce the reference unless stated otherwise.

## Numerical (same model, same results within solver tolerance)

- Stretching energy from the deformed metric `g = [e_i·e_j]` instead of a 2D projection with
  `acos` (same invariants; differences at round-off level).
- Quasi-static mechanics with a sparse Newton method (CHOLMOD, adaptive shift,
  Sherman–Morrison for the rank-one volume term) instead of dense BFGS with ForwardDiff on the
  whole energy. Same stopping criterion ‖∇E‖∞ < 1e-8; the minimiser differs only within that
  tolerance and by rigid motions (the energy has no traction).
- Interleaved DOF layout `[x1 y1 z1 x2 …]` internally; conversion functions are provided.
- Triangles are reordered once so that `det(x1,x2,x3) > 0` on the reference sphere (`Mesh.flipped`
  records which). W and V are invariant under this reordering.
- Signed volume Σ det(x1,x2,x3)/6 with oriented triangles is the default (`volume_formula=:signed`);
  it equals the reference `SphereVolume` (Σ|det|/6) for star-shaped surfaces.
  `volume_formula=:legacy_abs` uses the reference formula.

## Output and conventions

- `Snapshot.V0` is the target volume used in the equilibrium solve that produced the snapshot
  (for the initial snapshot: `V0rest`). In the reference, `Simulation.V0vec[t]` is the value used
  in step `t`; hence `run.snapshots[t+1].V0 == V0vec[t]`. `export_simulation` writes
  `V0vec = [s.V0 for s in snapshots]` (same convention as `Snapshot.V0`).
- Exported `Spheroid`/`Simulation` files store the types `HydraFast.Spheroid` and
  `HydraFast.ReferenceSimulation`; in the reference environment load them with a JLD2 `typemap`
  (see `legacy/README.md`). Triangles are exported in their original vertex order.
- `initial_psi(:random, …)` draws one random number per (face, node) evaluation, as the
  reference `psiRandom` does (a shared node gets a different value in each face).
