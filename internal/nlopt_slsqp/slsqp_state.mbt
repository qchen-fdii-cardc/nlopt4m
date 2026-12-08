// Adapted from NLopt 2.11.0 src/algs/slsqp/slsqp.c.
// The corresponding BSD notice is reproduced in THIRD_PARTY_NOTICES.

///|
pub(all) struct SlsqpEvaluation {
  value : Double
  constraints : Array[Double]
  gradient : Array[Double]?
  jacobian : Array[Array[Double]]?
}

///|
pub(all) enum SlsqpRequest {
  ValuesAndGradient
  Values
  Gradient
  Converged
  Incompatible
  RankDeficientEquality
  RankDeficientInequalityObjective
  RankDeficientUnconstrainedObjective
  SubproblemIterationLimit
  IterationLimit
  PositiveDirectionalDerivative
}

///|
pub enum SlsqpPhase {
  Start
  Reset
  Main
  LineWithGradient
  LineValues
  Gradient
  Done
}

///|
pub struct SlsqpState {
  n : Int32
  m : Int32
  equalities : Int32
  lower : Array[Double]
  upper : Array[Double]
  accuracy : Double
  max_iterations : Int32
  x : Array[Double]
  mut f : Double
  mut c : Array[Double]
  mut g : Array[Double]
  mut a : Array[Array[Double]]
  mut factors : Array[Double]
  mu : Array[Double]
  mut multipliers : Array[Double]
  mut step : Array[Double]
  mut old_x : Array[Double]
  mut old_lagrangian_gradient : Array[Double]
  mut iteration : Int32
  mut resets : Int32
  mut line : Int32
  mut alpha : Double
  mut f0 : Double
  mut t0 : Double
  mut h3 : Double
  mut phase : SlsqpPhase
}

///|
pub fn SlsqpState::new(
  initial : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  constraints : Int32,
  equalities : Int32,
  accuracy : Double,
  max_iterations : Int32,
) -> SlsqpState raise @common.OptimizeError {
  let n = initial.length()
  let factor_count = n.to_int64() * (n.to_int64() + 1L) / 2L
  if n <= 0 ||
    factor_count > 2147483647L ||
    constraints < 0 ||
    equalities < 0 ||
    equalities > constraints ||
    equalities > n ||
    max_iterations < 0 ||
    lower.length() != n ||
    upper.length() != n ||
    !accuracy.is_finite() ||
    accuracy < 0.0 ||
    initial.any(x => !x.is_finite()) {
    raise @common.OptimizeError::InvalidInput("invalid SLSQP state")
  }
  for i in 0..<n {
    if lower[i].is_nan() ||
      upper[i].is_nan() ||
      lower[i] > upper[i] ||
      initial[i] < lower[i] ||
      initial[i] > upper[i] {
      raise @common.OptimizeError::InvalidInput("invalid SLSQP initial bounds")
    }
  }
  {
    n,
    m: constraints,
    equalities,
    lower: lower.to_owned(),
    upper: upper.to_owned(),
    accuracy,
    max_iterations,
    x: initial.to_owned(),
    f: 0.0,
    c: Array::make(constraints, 0.0),
    g: Array::make(n, 0.0),
    a: [
      for _ in 0..<n => Array::make(constraints, 0.0)
    ],
    factors: Array::make(factor_count.to_int(), 0.0),
    mu: Array::make(constraints, 0.0),
    multipliers: Array::make(constraints, 0.0),
    step: Array::make(n, 0.0),
    old_x: initial.to_owned(),
    old_lagrangian_gradient: Array::make(n, 0.0),
    iteration: 0,
    resets: 0,
    line: 0,
    alpha: 1.0,
    f0: 0.0,
    t0: 0.0,
    h3: 0.0,
    phase: Start,
  }
}

///|
pub fn SlsqpState::point(self : SlsqpState) -> Array[Double] {
  self.x.copy()
}

///|
pub fn SlsqpState::iterations(self : SlsqpState) -> Int32 {
  self.iteration
}

///|
fn SlsqpState::validate_evaluation(
  self : SlsqpState,
  evaluation : SlsqpEvaluation,
  needs_gradient : Bool,
) -> Unit raise @common.OptimizeError {
  if !evaluation.value.is_finite() ||
    evaluation.constraints.length() != self.m ||
    evaluation.constraints.any(x => !x.is_finite()) {
    raise @common.OptimizeError::InvalidInput("invalid SLSQP evaluation")
  }
  if needs_gradient {
    guard (evaluation.gradient, evaluation.jacobian) is (Some(g), Some(a)) else {
      raise @common.OptimizeError::InvalidInput("missing SLSQP derivatives")
    }
    if g.length() != self.n ||
      a.length() != self.n ||
      g.any(x => !x.is_finite()) {
      raise @common.OptimizeError::InvalidInput("invalid SLSQP derivatives")
    }
    for column in a {
      if column.length() != self.m || column.any(x => !x.is_finite()) {
        raise @common.OptimizeError::InvalidInput("invalid SLSQP Jacobian")
      }
    }
  }
}

///|
fn SlsqpState::store_derivatives(
  self : SlsqpState,
  evaluation : SlsqpEvaluation,
) -> Unit raise @common.OptimizeError {
  guard (evaluation.gradient, evaluation.jacobian) is (Some(g), Some(a)) else {
    raise @common.OptimizeError::InvalidInput("missing SLSQP derivatives")
  }
  self.g = g.copy()
  self.a = [ for column in a => column.copy() ]
}

///|
fn SlsqpState::violation(self : SlsqpState, j : Int32) -> Double {
  if j < self.equalities {
    self.c[j].abs()
  } else {
    (-self.c[j]).max(0.0)
  }
}
