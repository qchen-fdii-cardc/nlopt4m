///|
/// NLopt-derived `NLOPT_AUGLAG_EQ`, `NLOPT_LN_AUGLAG_EQ` and
/// `NLOPT_LD_AUGLAG_EQ` with Nelder-Mead, Subplex or COBYLA local search.
/// This API defaults to Nelder-Mead, not NLopt's gradient-based `LD` default.
/// Inequalities are passed to COBYLA; Nelder-Mead and Subplex reject them
/// before evaluating the callback. Outer feasibility and penalty consider only
/// equalities, so callers should independently check passed inequalities.
/// Equalities are handled by the same
/// augmented-Lagrangian outer method as `nlopt_auglag`.
///
/// The restrictions and stopping behavior of `nlopt_auglag` also apply.
///
/// ```mbt check
/// test {
///   let result = @search.nlopt_auglag_eq(
///     x => { value: x[0] * x[0], equalities: [x[0] - 0.5], inequalities: [], },
///     [0.8],
///     [-1.0],
///     [1.0],
///     equality_count=1,
///     inequality_count=0,
///     local_step_tolerance={ absolute: 0.0, relative: 0.05, },
///     max_evaluations=100,
///   )
///   assert_true(result.penalty < 0.01)
/// }
/// ```
#alias(nlopt_ln_auglag_eq)
#alias(nlopt_ld_auglag_eq)
pub fn nlopt_auglag_eq(
  objective : (ArrayView[Double]) -> ValueConstraints raise,
  initial : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  equality_count~ : Int32,
  inequality_count~ : Int32,
  local_step_tolerance~ : @common.Tolerance,
  local_solver~ : NloptAuglagLocal = NelderMead,
  constraint_tolerance~ : Double = 0.0,
  max_iterations~ : Int32 = 10000,
  max_evaluations~ : Int32 = 10000,
  target_value? : Double,
  step_tolerance? : @common.Tolerance,
  value_tolerance? : @common.Tolerance,
  local_value_tolerance? : @common.Tolerance,
) -> NloptAuglagSolution raise {
  if inequality_count != 0 && local_solver != Cobyla {
    raise OptimizeError::InvalidInput(
      "AUGLAG_EQ local solver does not support inequality constraints",
    )
  }
  nlopt_auglag_impl(
    objective,
    initial,
    lower,
    upper,
    equality_count~,
    inequality_count~,
    local_step_tolerance~,
    local_solver~,
    constraint_tolerance~,
    max_iterations~,
    max_evaluations~,
    target_value?,
    step_tolerance?,
    value_tolerance?,
    local_value_tolerance?,
    pass_inequalities=true,
  )
}
