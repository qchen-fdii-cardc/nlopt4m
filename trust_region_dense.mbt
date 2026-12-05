///|
/// A dense trust-region result and its Hessian evaluation count.
#derive(Debug)
pub(all) struct TrustRegionSolution {
  solution : Solution
  hessian_evaluations : Int32
  radius : Double
}

///|
/// Minimize a smooth unbounded function using dense spectral trust-region
/// steps. The Hessian callback must return a finite symmetric matrix matching
/// the initial dimension. Hessian evaluations do not consume the objective
/// budget; rejected trial points do. Convergence is first-order stationarity,
/// not a certificate of a local or global minimum.
///
/// ```mbt check
/// test {
///   let result = @nlopt4m.trust_region(
///     x => (x[0] * x[0], [2.0 * x[0]]),
///     _ => [[2.0]],
///     [3.0],
///   )
///   assert_true(result.solution.termination is GradientTolerance)
/// }
/// ```
pub fn trust_region(
  objective : (ArrayView[Double]) -> (Double, Array[Double]) raise,
  hessian : (ArrayView[Double]) -> Array[Array[Double]] raise,
  initial : ArrayView[Double],
  gradient_tolerance~ : Double = 1.0e-6,
  max_iterations~ : Int32 = 5000,
  max_evaluations~ : Int32 = 10000,
  initial_radius~ : Double = 1.0,
  max_radius~ : Double = 1000.0,
  acceptance_ratio~ : Double = 0.1,
  step_tolerance? : Tolerance,
  value_tolerance? : Tolerance,
) -> TrustRegionSolution raise {
  if initial.is_empty() ||
    initial.any(value => !value.is_finite()) ||
    !gradient_tolerance.is_finite() ||
    gradient_tolerance <= 0.0 ||
    max_iterations < 0 ||
    max_evaluations < 1 ||
    !initial_radius.is_finite() ||
    initial_radius <= 0.0 ||
    !max_radius.is_finite() ||
    max_radius < initial_radius ||
    !acceptance_ratio.is_finite() ||
    acceptance_ratio < 0.0 ||
    acceptance_ratio >= 0.75 {
    raise OptimizeError::InvalidInput(
      "invalid dense trust-region options or initial point",
    )
  }
  validate_tolerance(step_tolerance)
  validate_tolerance(value_tolerance)
  let hessians = Ref(0)
  let (solution, radius) = trust_region_run(
    objective,
    initial,
    gradient_tolerance,
    max_iterations,
    max_evaluations,
    initial_radius,
    max_radius,
    acceptance_ratio,
    step_tolerance,
    value_tolerance,
    (x, gradient, radius) => {
      if hessians.val == 2147483647 {
        raise OptimizeError::NumericalFailure(
          "Hessian evaluation count overflow",
        )
      }
      let matrix = hessian(x)
      hessians.val += 1
      let model = trust_region_subproblem(gradient, matrix[:], radius) catch {
        OptimizeError::InvalidInput(message) =>
          raise OptimizeError::InvalidEvaluation(message)
        error => raise error
      }
      (model.step, -model.value, gradient_norm(model.step[:]) >= 0.99 * radius)
    },
  )
  { solution, hessian_evaluations: hessians.val, radius, }
}
