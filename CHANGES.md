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
