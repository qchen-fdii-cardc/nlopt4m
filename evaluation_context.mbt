///|
/// A checked value-only point retained by an evaluation context.
#derive(Debug)
pub(all) struct EvaluatedPoint {
  x : Array[Double]
  value : Double
}

///|
/// A stopped context rejects further evaluations without calling the objective.
#derive(Debug)
pub(all) suberror EvaluationContextError {
  SearchStopped(SearchTermination)
}

///|
/// Value-only evaluation budget with best-so-far recovery and observation.
pub struct EvaluationContext {
  objective : (ArrayView[Double]) -> Double raise
  dimension : Int32
  max_evaluations : Int32
  target_value : Double?
  observer : ((SearchEvent) -> SearchControl raise)?
  mut evaluations : Int32
  mut best : EvaluatedPoint?
  mut cancelled : Bool
}

///|
/// Construct a context without evaluating the objective.
///
/// ```mbt check
/// test {
///   let context = @nlopt4m.EvaluationContext::new(
///     x => x[0] * x[0],
///     1,
///     max_evaluations=2,
///   )
///   assert_eq(context.evaluate([2.0]), 4.0)
///   assert_eq(context.best().unwrap().value, 4.0)
/// }
/// ```
pub fn EvaluationContext::new(
  objective : (ArrayView[Double]) -> Double raise,
  dimension : Int32,
  max_evaluations~ : Int32 = 10000,
  target_value? : Double,
  observer? : (SearchEvent) -> SearchControl raise,
) -> EvaluationContext raise OptimizeError {
  if dimension < 1 || max_evaluations < 1 {
    raise OptimizeError::InvalidInput(
      "invalid evaluation context dimensions or budget",
    )
  }
  if target_value is Some(target) && !target.is_finite() {
    raise OptimizeError::InvalidInput("evaluation target must be finite")
  }
  {
    objective,
    dimension,
    max_evaluations,
    target_value,
    observer,
    evaluations: 0,
    best: None,
    cancelled: false,
  }
}

///|
/// Number of attempted objective callbacks, including callbacks that failed.
pub fn EvaluationContext::evaluations(self : EvaluationContext) -> Int32 {
  self.evaluations
}

///|
/// Return an owned copy of the best valid point, if one has been observed.
pub fn EvaluationContext::best(self : EvaluationContext) -> EvaluatedPoint? {
  self.best.map(point => { x: point.x.copy(), value: point.value, })
}

///|
/// Cancellation takes precedence over target attainment and budget exhaustion.
pub fn EvaluationContext::stop_reason(
  self : EvaluationContext,
) -> SearchTermination? {
  if self.cancelled {
    Some(Cancelled)
  } else if self.best is Some(point) &&
    self.target_value is Some(target) &&
    point.value <= target {
    Some(TargetReached)
  } else if self.evaluations >= self.max_evaluations {
    Some(MaxEvaluations)
  } else {
    None
  }
}

///|
/// Check the point, charge the attempt, evaluate, then update the checkpoint
/// before invoking the observer. Callback errors propagate and the checkpoint
/// remains available through `best`.
pub fn EvaluationContext::evaluate(
  self : EvaluationContext,
  x : ArrayView[Double],
) -> Double raise {
  if x.length() != self.dimension || x.any(value => !value.is_finite()) {
    raise OptimizeError::InvalidInput("invalid evaluation point")
  }
  if self.stop_reason() is Some(reason) {
    raise EvaluationContextError::SearchStopped(reason)
  }
  self.evaluations += 1
  let value = value_only(self.objective, x)
  if self.best is None || (self.best is Some(best) && value < best.value) {
    self.best = Some({ x: x.to_owned(), value, })
  }
  if self.observer is Some(observer) {
    let best_value = self.best.unwrap().value
    let control = observer({
      x: x.to_owned(),
      value,
      best_value,
      evaluations: self.evaluations,
    })
    if control is Stop {
      self.cancelled = true
    }
  }
  value
}
