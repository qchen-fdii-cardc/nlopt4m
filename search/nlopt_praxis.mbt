// Adapted from NLopt 2.11.0 src/algs/praxis/praxis.c and src/api/optimize.c.
// The NLopt MIT license is reproduced in THIRD_PARTY_NOTICES.

///|
#derive(Debug, Eq)
pub(all) enum NloptPraxisTermination {
  StopValue
  FunctionTolerance
  ParameterTolerance
  FixedDomain
  IterationLimit
  EvaluationLimit
  Success
}

///|
#derive(Debug)
pub(all) struct NloptPraxisSolution {
  x : Array[Double]
  value : Double
  iterations : Int32
  evaluations : Int32
  termination : NloptPraxisTermination
}

///|
priv suberror NloptPraxisStop {
  NloptPraxisStop
}

///|
priv struct NloptPraxisRun {
  objective : (ArrayView[Double]) -> Double raise
  original : Array[Double]
  lower : Array[Double]
  upper : Array[Double]
  axes : Array[Int32]
  random : @rng.NloptMt19937
  max_iterations : Int32
  max_evaluations : Int32
  target_value : Double?
  step_tolerance : @common.Tolerance?
  value_tolerance : @common.Tolerance?
  mut best : Array[Double]
  mut best_value : Double
  mut previous_best : Array[Double]
  mut previous_value : Double
  mut evaluations : Int32
  mut iterations : Int32
  mut termination : NloptPraxisTermination
}

///|
fn NloptPraxisRun::bounded(
  self : NloptPraxisRun,
  x : ArrayView[Double],
) -> Array[Double] {
  let point = self.original.copy()
  for i, axis in self.axes {
    point[axis] = @nlopt_praxis.apply_bound(
      x[i],
      self.lower[axis],
      self.upper[axis],
    )
  }
  point
}

///|
fn NloptPraxisRun::evaluate(
  self : NloptPraxisRun,
  x : ArrayView[Double],
  tracked : Bool,
) -> Double raise {
  let point = self.bounded(x)
  if point.any(coordinate => !coordinate.is_finite()) {
    raise OptimizeError::NumericalFailure(
      "PRAXIS bound transformation overflow",
    )
  }
  let value = value_only(self.objective, point[:])
  if self.evaluations == 0 || (tracked && value < self.best_value) {
    self.best = x.to_owned()
    self.best_value = value
  }
  self.evaluations += 1
  if tracked {
    if self.evaluations >= self.max_evaluations {
      self.termination = EvaluationLimit
      raise NloptPraxisStop
    }
    if self.target_value is Some(target) && value <= target {
      self.termination = StopValue
      raise NloptPraxisStop
    }
  }
  value
}

///|
fn NloptPraxisRun::function_stopped(self : NloptPraxisRun) -> Bool {
  if self.target_value is Some(target) && self.best_value <= target {
    return true
  }
  if self.value_tolerance is Some(tol) {
    let difference = (self.best_value - self.previous_value).abs()
    return difference < tol.absolute ||
      difference <
      tol.relative * (self.best_value.abs() + self.previous_value.abs()) * 0.5 ||
      (tol.relative > 0.0 && self.best_value == self.previous_value)
  }
  false
}

///|
fn NloptPraxisRun::coordinates_stopped(self : NloptPraxisRun) -> Bool {
  if self.step_tolerance is Some(tol) {
    let mut norm = 0.0
    let mut diff = 0.0
    let mut all_absolute = tol.absolute > 0.0
    for i in 0..<self.best.length() {
      norm += self.best[i].abs()
      let delta = (self.best[i] - self.previous_best[i]).abs()
      diff += delta
      if delta >= tol.absolute {
        all_absolute = false
      }
    }
    return diff < tol.relative * norm || all_absolute
  }
  false
}

///|
priv struct NloptPraxisState {
  curve : @nlopt_praxis.QuadState
  directions : Array[Array[Double]]
  curvatures : Array[Double]
  max_step : Double
  tolerance : Double
  mut min_curvature : Double
  mut previous_step : Double
  mut small_step : Double
  mut stagnation : Int32
  mut ill_conditioned : Bool
}

///|
fn NloptPraxisRun::line(
  self : NloptPraxisRun,
  state : NloptPraxisState,
  direction : Int32,
  step : Double,
  step_value : Double,
  known : Bool,
  retries : Int32,
) -> Double raise {
  let n = state.curve.x.length()
  let mut norm = 0.0
  for coordinate in state.curve.x {
    norm += coordinate * coordinate
  }
  let result = @nlopt_praxis.line_search(
    distance => {
      let point = [
        for i in 0..<n => {
          state.curve.x[i] + distance * state.directions[i][direction]
        }
      ]
      self.evaluate(point[:], true)
    },
    {
      value: state.curve.value,
      curvature: state.curvatures[direction],
      step,
      step_value,
      step_value_known: known,
      point_norm: norm.sqrt(),
      minimum_curvature: state.min_curvature,
      previous_step: state.previous_step,
      tolerance: state.tolerance,
      maximum_step: state.max_step,
      retries,
    },
  )
  state.curve.line_searches += 1
  state.curve.value = result.value
  state.curvatures[direction] = result.curvature
  for i in 0..<n {
    state.curve.x[i] += result.step * state.directions[i][direction]
  }
  result.step
}

///|
fn NloptPraxisRun::run(
  self : NloptPraxisRun,
  x : Array[Double],
  step : Double,
) -> Unit raise {
  let n = x.length()
  let epsilon = 2.2204460492503131e-16
  let small = epsilon * epsilon
  let tolerance = match self.step_tolerance {
    Some(value) => value.absolute + small
    None => small
  }
  let max_step = step.max(tolerance * 100.0)
  let initial_value = self.evaluate(x[:], false)
  self.previous_best = self.best.copy()
  self.previous_value = initial_value
  let state : NloptPraxisState = {
    curve: {
      x,
      q0: x.copy(),
      q1: x.copy(),
      value: initial_value,
      q1_value: initial_value,
      previous_distance: 0.0,
      line_searches: 0,
    },
    directions: [
      for i in 0..<n => [ for j in 0..<n => if i == j { 1.0 } else { 0.0 } ]
    ],
    curvatures: Array::make(n, 0.0),
    max_step,
    tolerance,
    min_curvature: small,
    previous_step: max_step,
    small_step: tolerance,
    stagnation: 0,
    ill_conditioned: false,
  }
  for ;; {
    if self.iterations >= self.max_iterations {
      self.termination = IterationLimit
      return
    }
    let previous_curvature = state.curvatures[0]
    state.curvatures[0] = 0.0
    let first_step = self.line(state, 0, 0.0, state.curve.value, false, 2)
    if first_step <= 0.0 {
      for i in 0..<n {
        state.directions[i][0] = -state.directions[i][0]
      }
    }
    if !(previous_curvature > state.curvatures[0] * 0.9 &&
      previous_curvature * 0.9 < state.curvatures[0]) {
      for i in 1..<n {
        state.curvatures[i] = 0.0
      }
    }
    for k in 1..<n {
      let old_x = state.curve.x.copy()
      let old_value = state.curve.value
      if state.stagnation > 0 {
        state.ill_conditioned = true
      }
      let random_steps = Array::make(n, 0.0)
      let mut greatest_index = k
      for ;; {
        let mut greatest_decrease = 0.0
        greatest_index = k
        if state.ill_conditioned {
          let mut scale = 1.0
          for _ in 0..<state.stagnation {
            scale *= 10.0
          }
          for i in 0..<n {
            let displacement = (
                state.previous_step * 0.1 + state.small_step * scale
              ) *
              self.random.uniform(lower=-0.5, upper=0.5)
            random_steps[i] = displacement
            for j in 0..<n {
              state.curve.x[j] += displacement * state.directions[j][i]
            }
          }
          state.curve.value = self.evaluate(state.curve.x[:], false)
        }
        for i in k..<n {
          let previous = state.curve.value
          let displacement = self.line(state, i, 0.0, previous, false, 2)
          let decrease = if state.ill_conditioned {
            let total = displacement + random_steps[i]
            state.curvatures[i] * (total * total)
          } else {
            previous - state.curve.value
          }
          if greatest_decrease <= decrease {
            greatest_decrease = decrease
            greatest_index = i
          }
        }
        if state.ill_conditioned ||
          greatest_decrease >= (epsilon * 100.0 * state.curve.value).abs() {
          break
        }
        state.ill_conditioned = true
      }
      for i in 0..<k {
        ignore(self.line(state, i, 0.0, state.curve.value, false, 2))
      }
      let new_value = state.curve.value
      state.curve.value = old_value
      let displacement = Array::make(n, 0.0)
      let mut length = 0.0
      for i in 0..<n {
        displacement[i] = state.curve.x[i] - old_x[i]
        state.curve.x[i] = old_x[i]
        length += displacement[i] * displacement[i]
      }
      length = length.sqrt()
      if length > small {
        for offset in 0..<(greatest_index - k) {
          let i = greatest_index - offset - 1
          for j in 0..<n {
            state.directions[j][i + 1] = state.directions[j][i]
          }
          state.curvatures[i + 1] = state.curvatures[i]
        }
        state.curvatures[k] = 0.0
        for i in 0..<n {
          state.directions[i][k] = displacement[i] / length
        }
        length = self.line(state, k, length, new_value, true, 4)
        if length <= 0.0 {
          length = -length
          for i in 0..<n {
            state.directions[i][k] = -state.directions[i][k]
          }
        }
      }
      state.previous_step = (0.01 * state.previous_step).max(length)
      let mut norm = 0.0
      for coordinate in state.curve.x {
        norm += coordinate * coordinate
      }
      state.small_step = epsilon.sqrt() * norm.sqrt() + state.tolerance
      let function_stopped = self.function_stopped()
      let coordinates_stopped = self.coordinates_stopped()
      if state.previous_step > state.small_step * 0.5 &&
        !function_stopped &&
        !coordinates_stopped {
        state.stagnation = -1
      }
      state.stagnation += 1
      if state.stagnation > 1 {
        self.termination = if function_stopped {
          FunctionTolerance
        } else if coordinates_stopped {
          ParameterTolerance
        } else {
          Success
        }
        return
      }
      self.previous_value = self.best_value
      self.previous_best = self.best.copy()
    }
    @nlopt_praxis.quad(
      state.curve,
      point => {
        self.evaluate(point, true) catch {
          NloptPraxisStop => raise @nlopt_praxis.QuadStop
          error => raise error
        }
      },
      state.min_curvature,
      state.previous_step,
      state.tolerance,
      state.max_step,
    )
    let updated = @nlopt_praxis.update_axes(state.directions, state.curvatures)
    state.min_curvature = updated.minimum_curvature
    state.ill_conditioned = updated.ill_conditioned
    self.iterations += 1
  }
}
