// Adapted from NLopt 2.11.0 src/algs/cobyla/cobyla.c.
// The corresponding MIT notices are reproduced in THIRD_PARTY_NOTICES.

///|
#derive(Debug, Eq)
pub(all) enum SolverStop {
  EvaluationLimit
  IterationLimit
  StopValue
  FunctionTolerance
  ParameterTolerance
  Roundoff
}

///|
pub(all) struct SolverResult {
  point : Array[Double]
  values : Array[Double]
  evaluations : Int32
  iterations : Int32
  stop : SolverStop
}

///|
priv struct SolverRun {
  evaluate : (ArrayView[Double]) -> Array[Double] raise
  tolerances : Array[Double]
  target : Double?
  max_evaluations : Int32
  mut evaluations : Int32
}

///|
fn SolverRun::sample(
  self : SolverRun,
  point : ArrayView[Double],
) -> (Array[Double], Bool) raise {
  let values = (self.evaluate)(point)
  let m = self.tolerances.length()
  if values.length() != m + 1 || values.any(value => !value.is_finite()) {
    raise @common.OptimizeError::NumericalFailure(
      "invalid COBYLA callback values",
    )
  }
  self.evaluations += 1
  let mut violation = 0.0
  let mut feasible = true
  for k in 0..<m {
    let residual = -values[k]
    violation = violation.max(residual)
    if residual > self.tolerances[k] {
      feasible = false
    }
  }
  let reached = match self.target {
    Some(target) => feasible && values[m] < target
    None => false
  }
  values.push(violation)
  (values, reached)
}

///|
fn solver_result(
  point : Array[Double],
  values : Array[Double],
  run : SolverRun,
  iterations : Int32,
  stop : SolverStop,
) -> SolverResult {
  { point, values, evaluations: run.evaluations, iterations, stop, }
}

///|
fn solver_pole_result(
  simplex : Simplex,
  run : SolverRun,
  iterations : Int32,
  stop : SolverStop,
) -> SolverResult raise @common.OptimizeError {
  let (point, values) = simplex.pole_sample()
  solver_result(point, values, run, iterations, stop)
}

///|
fn solver_model(simplex : Simplex) -> LinearModel raise @common.OptimizeError {
  let (_, _, inverse, samples) = simplex.state()
  linear_model(
    inverse,
    [
      for row in samples => row[:row.length() - 1].to_owned()
    ],
  )
}

///|
fn solver_function_stopped(
  value : Double,
  previous : Double,
  tolerance : @common.Tolerance?,
) -> Bool {
  match tolerance {
    None => false
    Some(tol) =>
      (value - previous).abs() < tol.absolute ||
      (value - previous).abs() <
      tol.relative * (value.abs() + previous.abs()) * 0.5 ||
      (tol.relative > 0.0 && value == previous)
  }
}

///|
fn solver_reduce_penalty(
  samples : Array[Array[Double]],
  penalty : Double,
) -> Double {
  if penalty <= 0.0 {
    return penalty
  }
  let n = samples.length() - 1
  let m = samples[n].length() - 2
  let mut denominator = 0.0
  let mut minimum = 0.0
  let mut maximum = 0.0
  for k in 0..<=m {
    minimum = samples[n][k]
    maximum = minimum
    for i in 0..<n {
      minimum = minimum.min(samples[i][k])
      maximum = maximum.max(samples[i][k])
    }
    if k < m && minimum < maximum * 0.5 {
      let value = maximum.max(0.0) - minimum
      denominator = if denominator <= 0.0 {
        value
      } else {
        denominator.min(value)
      }
    }
  }
  if denominator == 0.0 {
    0.0
  } else if maximum - minimum < penalty * denominator {
    (maximum - minimum) / denominator
  } else {
    penalty
  }
}

///|
/// Run the scaled COBYLA core. The callback returns nonnegative-form
/// constraints followed by the objective. Bounds are already scaled.
pub fn solve(
  initial : InitialSimplex,
  evaluate : (ArrayView[Double]) -> Array[Double] raise,
  constraint_tolerances : ArrayView[Double],
  max_evaluations : Int32,
  max_iterations : Int32,
  target : Double?,
  function_tolerance : @common.Tolerance?,
) -> SolverResult raise {
  if max_evaluations <= 0 ||
    max_iterations <= 0 ||
    constraint_tolerances.any(value => !value.is_finite() || value < 0.0) {
    raise @common.OptimizeError::InvalidInput(
      "invalid COBYLA stopping criteria",
    )
  }
  let n = initial.point.length()
  let m = constraint_tolerances.length()
  let simplex = Simplex(initial)
  let run : SolverRun = {
    evaluate,
    tolerances: constraint_tolerances.to_owned(),
    target,
    max_evaluations,
    evaluations: 0,
  }
  let mut point = initial.point.copy()
  let mut values : Array[Double] = []
  for _ in 0..<=n {
    if run.evaluations >= run.max_evaluations {
      return solver_pole_result(simplex, run, 0, EvaluationLimit)
    }
    let (sample, reached) = run.sample(point)
    values = sample
    if reached {
      return solver_result(point, values, run, 0, StopValue)
    }
    match simplex.record_initial_sample(values) {
      Some(next) => point = next
      None => ()
    }
  }
  let mut radius = initial.initial_radius
  let mut penalty = 0.0
  let mut previous_value = 1.0 / 0.0
  let mut full = true
  let mut branch = true
  let mut iterations = 0
  let seed = Ref((n + m).reinterpret_as_uint())
  while iterations < max_iterations {
    iterations += 1
    ignore(simplex.select_best(penalty))
    let (pole, _, _, samples) = simplex.state()
    let model = solver_model(simplex)
    let geometry = simplex.geometry(radius)
    if !branch && !geometry.acceptable {
      let repair = simplex.repair_step(
        model,
        geometry,
        radius,
        penalty,
        initial.lower,
        initial.upper,
        seed,
      )
      point = [ for i in 0..<n => pole[i] + repair.displacement[i] ]
      if point.any(value => !value.is_finite()) {
        raise @common.OptimizeError::NumericalFailure(
          "COBYLA repair point overflow",
        )
      }
      if run.evaluations >= run.max_evaluations {
        return solver_pole_result(simplex, run, iterations, EvaluationLimit)
      }
      let (sample, reached) = run.sample(point)
      values = sample
      if reached {
        return solver_result(point, values, run, iterations, StopValue)
      }
      simplex.replace_vertex(repair.vertex, repair.displacement, values)
      branch = true
      continue
    }
    let subproblem = trust_region_step(
      model.gradients,
      model.rhs,
      model.objective_direction,
      radius,
    )
    let step = subproblem.step
    full = subproblem.full
    for i in 0..<n {
      if pole[i] + step[i] > initial.upper[i] {
        step[i] = initial.upper[i] - pole[i]
      }
      if pole[i] + step[i] < initial.lower[i] {
        step[i] = pole[i] - initial.lower[i]
      }
    }
    let mut squared = 0.0
    for value in step {
      squared += value * value
    }
    let short = !full && squared < radius * 0.25 * radius
    if !short {
      let mut predicted_violation = 0.0
      for k in 0..<m {
        let mut sum = model.rhs[k]
        for i in 0..<n {
          sum -= model.gradients[k][i] * step[i]
        }
        predicted_violation = predicted_violation.max(sum)
      }
      let mut objective_change = 0.0
      for i in 0..<n {
        objective_change -= model.objective_direction[i] * step[i]
      }
      let predicted_constraint = samples[n][m + 1] - predicted_violation
      let bound = if predicted_constraint > 0.0 {
        objective_change / predicted_constraint
      } else {
        0.0
      }
      if penalty < bound * 1.5 {
        penalty = bound * 2.0
        if !penalty.is_finite() {
          raise @common.OptimizeError::NumericalFailure(
            "COBYLA merit penalty overflow",
          )
        }
        if simplex.select_best(penalty) {
          continue
        }
      }
      let mut predicted = penalty * predicted_constraint - objective_change
      point = [ for i in 0..<n => pole[i] + step[i] ]
      if point.any(value => !value.is_finite()) || !predicted.is_finite() {
        raise @common.OptimizeError::NumericalFailure("COBYLA trial overflow")
      }
      branch = true
      if run.evaluations >= run.max_evaluations {
        return solver_pole_result(simplex, run, iterations, EvaluationLimit)
      }
      let (sample, reached) = run.sample(point)
      values = sample
      if reached {
        return solver_result(point, values, run, iterations, StopValue)
      }
      let previous_merit = samples[n][m] + penalty * samples[n][m + 1]
      let current_merit = values[m] + penalty * values[m + 1]
      let mut actual = previous_merit - current_merit
      if penalty == 0.0 && values[m] == samples[n][m] {
        predicted = predicted_constraint
        actual = samples[n][m + 1] - values[m + 1]
      }
      if !predicted.is_finite() || !actual.is_finite() {
        raise @common.OptimizeError::NumericalFailure("COBYLA merit overflow")
      }
      let drop = simplex.replacement_vertex(step, actual, radius, geometry)
      if drop is Some(vertex) {
        simplex.replace_vertex(vertex, step, values)
        if actual > 0.0 && actual >= predicted * 0.1 {
          if actual >= predicted * 0.9 &&
            actual <= predicted * 1.1 &&
            geometry.acceptable {
            radius *= 2.0
            if !radius.is_finite() {
              raise @common.OptimizeError::NumericalFailure(
                "COBYLA radius overflow",
              )
            }
          }
          continue
        }
      }
    } else {
      branch = true
    }
    if !geometry.acceptable {
      branch = false
      continue
    }
    let (current_pole, current_values) = simplex.pole_sample()
    let best_value = if full { values[m] } else { current_values[m] }
    if best_value < previous_value &&
      solver_function_stopped(best_value, previous_value, function_tolerance) {
      return solver_result(
        current_pole,
        current_values,
        run,
        iterations,
        FunctionTolerance,
      )
    }
    previous_value = best_value
    if radius > initial.final_radius {
      radius *= 0.5
      if radius <= initial.final_radius * 1.5 {
        radius = initial.final_radius
      }
      let (_, _, _, updated_samples) = simplex.state()
      penalty = solver_reduce_penalty(updated_samples, penalty)
      continue
    }
    let status = if initial.final_radius > 0.0 {
      ParameterTolerance
    } else {
      Roundoff
    }
    return if full {
      solver_result(point, values, run, iterations, status)
    } else {
      solver_result(current_pole, current_values, run, iterations, status)
    }
  }
  solver_pole_result(simplex, run, iterations, IterationLimit)
}
