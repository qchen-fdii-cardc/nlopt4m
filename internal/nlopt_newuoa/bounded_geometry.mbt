// Adapted from NLopt 2.11.0 src/algs/newuoa/newuoa.c.
// The corresponding MIT notices are reproduced in THIRD_PARTY_NOTICES.

///|
pub(all) struct BoundedGeometryStep {
  step : Array[Double]
  alpha : Double
  evaluations : Int32
  mma_stop : @nlopt_mma.UnconstrainedStop
}

///|
/// Find the bounded NEWUOA geometry step using NLopt's MMA subproblem.
pub fn bounded_geometry_step(
  points : ArrayView[Array[Double]],
  center : ArrayView[Double],
  bmat : ArrayView[Array[Double]],
  zmat : ArrayView[Array[Double]],
  idz : Int32,
  replacement : Int32,
  radius : Double,
  base : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
) -> BoundedGeometryStep raise {
  let initial = geometry_initial(
    points, center, bmat, zmat, idz, replacement, radius,
  )
  let n = center.length()
  let (low, high) = bounded_step_limits(center, radius, base, lower, upper)
  let step = [
    for i in 0..<n => (initial.d[i] * 0.99999).max(low[i]).min(high[i])
  ]
  let linear = [ for i in 0..<n => bmat[i][replacement] ]
  let flip_sign = lagrange_model(
      points,
      center,
      initial.hcol,
      linear,
      step,
      false,
    ).value >
    0.0
  let result = @nlopt_mma.constrained_minimize(
    step,
    low,
    high,
    [0.0],
    current => {
      let objective = lagrange_model(
        points,
        center,
        initial.hcol,
        linear,
        current,
        flip_sign,
      )
      let constraint = sphere_constraint(current, radius)
      {
        objective: objective.value,
        gradient: objective.gradient,
        constraints: [constraint.value],
        constraint_gradients: [constraint.gradient],
      }
    },
    max_evaluations=1000,
    xtol_absolute=Array::make(n, 1.0e-5 * radius),
  )
  {
    step: result.point,
    alpha: initial.alpha,
    evaluations: result.evaluations,
    mma_stop: result.stop,
  }
}
