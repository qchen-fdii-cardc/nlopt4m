// Adapted from NLopt 2.11.0 src/algs/bobyqa/bobyqa.c.
// The corresponding MIT notices are reproduced in THIRD_PARTY_NOTICES.

///|
#derive(Debug, Eq)
pub(all) enum SolverStop {
  StopValue
  FunctionTolerance
  ParameterTolerance
  EvaluationLimit
  IterationLimit
  Roundoff
}

///|
pub(all) struct SolverResult {
  point : Array[Double]
  value : Double
  evaluations : Int32
  iterations : Int32
  stop : SolverStop
}

///|
priv enum SolverPhase {
  TrustStep
  FindGeometry(Double)
  PrepareStep
  RescueModel
  EvaluateStep
  ReduceRadius
}

///|
fn recenter_model_gradient(
  model : QuadraticModel,
  sl : Array[Double],
  su : Array[Double],
  radius : Double,
) -> QuadraticModel raise @common.OptimizeError {
  let state = model.interpolation
  let product = model_product(
    {
      points: state.points,
      point: state.point,
      gradient: model.gradient,
      hessian: model.hessian,
      implicit_hessian: model.implicit_hessian,
      lower: sl,
      upper: su,
      radius,
    },
    state.point,
  )
  let gradient = model.gradient.copy()
  for i in 0..<gradient.length() {
    gradient[i] += product[i]
  }
  check_lagrange_values(gradient)
  { ..model, gradient, }
}

///|
fn solver_point(
  base : ArrayView[Double],
  displacement : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  sl : ArrayView[Double],
  su : ArrayView[Double],
) -> Array[Double] raise @common.OptimizeError {
  let point = Array::make(base.length(), 0.0)
  for i in 0..<base.length() {
    let coordinate = base[i] + displacement[i]
    if !coordinate.is_finite() {
      raise @common.OptimizeError::NumericalFailure("BOBYQA point overflow")
    }
    point[i] = coordinate.max(lower[i]).min(upper[i])
    if displacement[i] == sl[i] {
      point[i] = lower[i]
    }
    if displacement[i] == su[i] {
      point[i] = upper[i]
    }
  }
  check_lagrange_values(point)
  point
}

///|
fn bobyqa_pole_result(
  model : QuadraticModel,
  base : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  sl : ArrayView[Double],
  su : ArrayView[Double],
  evaluations : Int32,
  iterations : Int32,
  stop : SolverStop,
) -> SolverResult raise @common.OptimizeError {
  let state = model.interpolation
  {
    point: solver_point(base, state.point, lower, upper, sl, su),
    value: model.values[state.best],
    evaluations,
    iterations,
    stop,
  }
}

///|
fn bobyqa_function_stopped(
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
/// Run the scaled BOBYQA iteration, including interpolation-model rescue.
pub fn solve(
  scaled : ScaledProblem,
  interpolation_points : Int32,
  evaluate : (ArrayView[Double]) -> Double raise,
  max_evaluations : Int32,
  max_iterations : Int32,
  target : Double?,
  function_tolerance : @common.Tolerance?,
) -> SolverResult raise {
  if max_evaluations <= 0 ||
    max_iterations <= 0 ||
    !scaled.final_radius.is_finite() ||
    scaled.final_radius < 0.0 {
    raise @common.OptimizeError::InvalidInput("invalid BOBYQA solver limits")
  }
  if target is Some(value) && !value.is_finite() {
    raise @common.OptimizeError::InvalidInput("invalid BOBYQA stop value")
  }
  if function_tolerance is Some(tol) &&
    (
      !tol.relative.is_finite() ||
      !tol.absolute.is_finite() ||
      tol.relative < 0.0 ||
      tol.absolute < 0.0
    ) {
    raise @common.OptimizeError::InvalidInput(
      "invalid BOBYQA function tolerance",
    )
  }
  let initial = adjust_initial(
    scaled.point,
    scaled.lower,
    scaled.upper,
    scaled.initial_radius,
  )
  let preliminary = preliminary_model(
    initial,
    scaled.lower,
    scaled.upper,
    scaled.initial_radius,
    interpolation_points,
    evaluate,
    max_evaluations~,
    stop_value?=target,
  )
  let n = initial.point.length()
  let npt = interpolation_points
  let mut base = preliminary.base
  let mut sl = initial.lower_displacement
  let mut su = initial.upper_displacement
  let point = [ for i in 0..<n => preliminary.points[i][preliminary.best] ]
  let mut model : QuadraticModel = {
    interpolation: {
      points: preliminary.points,
      point,
      bmat: preliminary.bmat,
      zmat: preliminary.zmat,
      best: preliminary.best,
    },
    values: preliminary.values,
    gradient: preliminary.gradient,
    hessian: preliminary.hessian,
    implicit_hessian: preliminary.implicit_hessian,
  }
  let mut evaluations = preliminary.evaluations
  let mut iterations = 0
  match preliminary.stop {
    StopValue =>
      return bobyqa_pole_result(
        model,
        base,
        scaled.lower,
        scaled.upper,
        sl,
        su,
        evaluations,
        iterations,
        StopValue,
      )
    EvaluationLimit =>
      return bobyqa_pole_result(
        model,
        base,
        scaled.lower,
        scaled.upper,
        sl,
        su,
        evaluations,
        iterations,
        EvaluationLimit,
      )
    Initialized => ()
  }
  if preliminary.best != 0 {
    model = recenter_model_gradient(model, sl, su, scaled.initial_radius)
  }
  let mut rho = scaled.initial_radius
  let mut delta = rho
  let mut ntrits = 0
  let mut nfsav = evaluations
  let mut nresc = evaluations
  let mut diffa = 0.0
  let mut diffb = 0.0
  let mut diffc = 0.0
  let mut rejected = 0
  let mut ratio = 0.0
  let mut dnorm = 0.0
  let mut dsq = 0.0
  let mut step = Array::make(n, 0.0)
  let mut trial = Array::make(n, 0.0)
  let mut knew = -1
  let mut adelt = 0.0
  let mut denominator = 0.0
  let mut lagrange : LagrangeValues? = None
  let mut phase = TrustStep
  for ;; {
    match phase {
      TrustStep => {
        if iterations >= max_iterations {
          return bobyqa_pole_result(
            model,
            base,
            scaled.lower,
            scaled.upper,
            sl,
            su,
            evaluations,
            iterations,
            IterationLimit,
          )
        }
        iterations += 1
        let state = model.interpolation
        let trust = trust_region_step({
          points: state.points,
          point: state.point,
          gradient: model.gradient,
          hessian: model.hessian,
          implicit_hessian: model.implicit_hessian,
          lower: sl,
          upper: su,
          radius: delta,
        })
        trial = trust.point
        step = trust.step
        dsq = trust.squared_length
        dnorm = delta.min(dsq.sqrt())
        if dnorm < 0.5 * rho {
          ntrits = -1
          let threshold = 10.0 * rho * (10.0 * rho)
          check_lagrange_values([threshold])
          let mut geometry = evaluations - nfsav <= 2
          if !geometry {
            let errbig = diffa.max(diffb).max(diffc)
            let frhosq = rho * 0.125 * rho
            if trust.minimum_curvature > 0.0 &&
              errbig > frhosq * trust.minimum_curvature {
              geometry = true
            } else {
              let bdtol = errbig / rho
              for j in 0..<n {
                let mut bdtest = bdtol
                if trial[j] == sl[j] {
                  bdtest = trust.gradient[j]
                }
                if trial[j] == su[j] {
                  bdtest = -trust.gradient[j]
                }
                if bdtest < bdtol {
                  let wide_j = j.to_int64()
                  let index = ((wide_j + 1L) * (wide_j + 2L) / 2L - 1L).to_int()
                  let mut curvature = model.hessian[index]
                  for k in 0..<npt {
                    let x = state.points[j][k]
                    curvature += model.implicit_hessian[k] * (x * x)
                  }
                  bdtest += 0.5 * curvature * rho
                  check_lagrange_values([curvature, bdtest, bdtol])
                  if bdtest < bdtol {
                    geometry = true
                    break
                  }
                }
              }
            }
          }
          phase = if geometry { FindGeometry(threshold) } else { ReduceRadius }
        } else {
          ntrits += 1
          phase = PrepareStep
        }
      }
      FindGeometry(threshold) => {
        let state = model.interpolation
        let mut largest = threshold
        knew = -1
        for k in 0..<npt {
          let mut distance = 0.0
          for j in 0..<n {
            let difference = state.points[j][k] - state.point[j]
            distance += difference * difference
          }
          check_lagrange_values([distance])
          if distance > largest {
            largest = distance
            knew = k
          }
        }
        if knew >= 0 {
          let distance = largest.sqrt()
          if ntrits == -1 {
            delta = (0.1 * delta).min(0.5 * distance)
            if delta <= 1.5 * rho {
              delta = rho
            }
          }
          ntrits = 0
          adelt = (0.1 * distance).min(delta).max(rho)
          dsq = adelt * adelt
          check_lagrange_values([adelt, dsq])
          phase = PrepareStep
        } else if ntrits == -1 {
          phase = ReduceRadius
        } else if ratio > 0.0 || delta.max(dnorm) > rho {
          phase = TrustStep
        } else {
          phase = ReduceRadius
        }
      }
      PrepareStep => {
        let mut point_sq = 0.0
        for coordinate in model.interpolation.point {
          point_sq += coordinate * coordinate
        }
        check_lagrange_values([point_sq])
        if dsq <= point_sq * 0.001 {
          let shifted = shift_model_base(model, base, trial, sl, su)
          model = shifted.model
          base = shifted.base
          trial = shifted.trial
          sl = shifted.lower
          su = shifted.upper
        }
        let state = model.interpolation
        if ntrits == 0 {
          let alternative = alternative_move({
            points: state.points,
            point: state.point,
            bmat: state.bmat,
            zmat: state.zmat,
            lower: sl,
            upper: su,
            best: state.best,
            replacement: knew,
            radius: adelt,
          })
          trial = alternative.point
          step = [ for i in 0..<n => trial[i] - state.point[i] ]
          let mut terms = lagrange_values(state, step)
          denominator = terms.weights[knew] * terms.weights[knew] +
            alternative.alpha * terms.beta
          check_lagrange_values([denominator])
          if denominator < alternative.cauchy && alternative.cauchy > 0.0 {
            guard alternative.cauchy_point is Some(candidate) else {
              raise @common.OptimizeError::NumericalFailure(
                "BOBYQA Cauchy point missing",
              )
            }
            trial = candidate
            step = [ for i in 0..<n => trial[i] - state.point[i] ]
            terms = lagrange_values(state, step)
            denominator = terms.weights[knew] * terms.weights[knew] +
              alternative.alpha * terms.beta
            check_lagrange_values([denominator])
          }
          if denominator <= 0.5 * terms.weights[knew] * terms.weights[knew] {
            if evaluations > nresc {
              phase = RescueModel
              continue
            }
            return bobyqa_pole_result(
              model,
              base,
              scaled.lower,
              scaled.upper,
              sl,
              su,
              evaluations,
              iterations,
              Roundoff,
            )
          }
          lagrange = Some(terms)
        } else {
          let terms = lagrange_values(state, step)
          let choice = replacement_candidate(
            state,
            terms,
            state.point,
            delta,
            exclude_best=true,
          )
          if choice.unstable {
            if evaluations > nresc {
              phase = RescueModel
              continue
            }
            return bobyqa_pole_result(
              model,
              base,
              scaled.lower,
              scaled.upper,
              sl,
              su,
              evaluations,
              iterations,
              Roundoff,
            )
          }
          guard choice.index is Some(index) && choice.denominator is Some(den) else {
            raise @common.OptimizeError::NumericalFailure(
              "BOBYQA replacement point missing",
            )
          }
          knew = index
          denominator = den
          lagrange = Some(terms)
        }
        phase = EvaluateStep
      }
      RescueModel => {
        let previous_count = evaluations
        let previous_best = model.interpolation.best
        let rescued = rescue_model(
          model,
          base,
          scaled.lower,
          scaled.upper,
          sl,
          su,
          delta,
          evaluate,
          evaluations,
          max_evaluations,
          target,
        )
        model = rescued.model
        base = rescued.base
        sl = rescued.lower
        su = rescued.upper
        evaluations = rescued.evaluations
        match rescued.stop {
          Some(StopValue) =>
            return bobyqa_pole_result(
              model,
              base,
              scaled.lower,
              scaled.upper,
              sl,
              su,
              evaluations,
              iterations,
              StopValue,
            )
          Some(EvaluationLimit) =>
            return bobyqa_pole_result(
              model,
              base,
              scaled.lower,
              scaled.upper,
              sl,
              su,
              evaluations,
              iterations,
              EvaluationLimit,
            )
          None => ()
        }
        nresc = evaluations
        nfsav = previous_count
        if evaluations > previous_count {
          nfsav = evaluations
          if model.interpolation.best != previous_best {
            model = recenter_model_gradient(model, sl, su, delta)
          }
          phase = TrustStep
        } else if ntrits > 0 {
          phase = TrustStep
        } else {
          phase = PrepareStep
        }
      }
      EvaluateStep => {
        if evaluations >= max_evaluations {
          return bobyqa_pole_result(
            model,
            base,
            scaled.lower,
            scaled.upper,
            sl,
            su,
            evaluations,
            iterations,
            EvaluationLimit,
          )
        }
        let actual = solver_point(
          base,
          trial,
          scaled.lower,
          scaled.upper,
          sl,
          su,
        )
        let value = evaluate(actual)
        if !value.is_finite() {
          raise @common.OptimizeError::NumericalFailure(
            "invalid BOBYQA objective value",
          )
        }
        evaluations += 1
        let previous = model.values[model.interpolation.best]
        if ntrits == -1 {
          if value < previous {
            return {
              point: actual,
              value,
              evaluations,
              iterations,
              stop: ParameterTolerance,
            }
          }
          return bobyqa_pole_result(
            model,
            base,
            scaled.lower,
            scaled.upper,
            sl,
            su,
            evaluations,
            iterations,
            ParameterTolerance,
          )
        }
        if target is Some(target_value) && value < target_value {
          return {
            point: actual,
            value,
            evaluations,
            iterations,
            stop: StopValue,
          }
        }
        guard lagrange is Some(terms) else {
          raise @common.OptimizeError::NumericalFailure(
            "BOBYQA Lagrange values missing",
          )
        }
        let prediction = model_prediction(model, terms, step)
        let difference = value - previous - prediction
        check_lagrange_values([difference])
        diffc = diffb
        diffb = diffa
        diffa = difference.abs()
        if dnorm > rho {
          nfsav = evaluations
        }
        if ntrits > 0 {
          if prediction >= 0.0 {
            return bobyqa_pole_result(
              model,
              base,
              scaled.lower,
              scaled.upper,
              sl,
              su,
              evaluations,
              iterations,
              Roundoff,
            )
          }
          ratio = (value - previous) / prediction
          check_lagrange_values([ratio])
          if ratio <= 0.1 {
            delta = (0.5 * delta).min(dnorm)
          } else if ratio <= 0.7 {
            delta = (0.5 * delta).max(dnorm)
          } else {
            delta = (0.5 * delta).max(dnorm + dnorm)
          }
          if delta <= rho * 1.5 {
            delta = rho
          }
          if value < previous {
            let choice = replacement_candidate(
              model.interpolation,
              terms,
              trial,
              delta,
              exclude_best=false,
            )
            if !choice.unstable {
              guard choice.index is Some(index) &&
                choice.denominator is Some(den) else {
                raise @common.OptimizeError::NumericalFailure(
                  "BOBYQA improved replacement point missing",
                )
              }
              knew = index
              denominator = den
            }
          }
        }
        let updated = update_quadratic_model(
          model, terms, step, trial, value, knew, denominator,
        )
        model = updated.model
        if value < previous &&
          bobyqa_function_stopped(value, previous, function_tolerance) {
          return bobyqa_pole_result(
            model,
            base,
            scaled.lower,
            scaled.upper,
            sl,
            su,
            evaluations,
            iterations,
            FunctionTolerance,
          )
        }
        if ntrits > 0 {
          let safeguard = least_norm_update(model, sl, su, rejected)
          model = safeguard.model
          rejected = safeguard.rejected_count
        }
        if ntrits == 0 || value <= previous + 0.1 * prediction {
          phase = TrustStep
        } else {
          let radius_a = 2.0 * delta
          let radius_b = 10.0 * rho
          let threshold = (radius_a * radius_a).max(radius_b * radius_b)
          check_lagrange_values([threshold])
          phase = FindGeometry(threshold)
        }
      }
      ReduceRadius =>
        if rho > scaled.final_radius {
          delta = 0.5 * rho
          let radius_ratio = if scaled.final_radius == 0.0 {
            1.0 / 0.0
          } else {
            rho / scaled.final_radius
          }
          ratio = radius_ratio
          if radius_ratio <= 16.0 {
            rho = scaled.final_radius
          } else if radius_ratio <= 250.0 {
            rho = radius_ratio.sqrt() * scaled.final_radius
          } else {
            rho *= 0.1
          }
          delta = delta.max(rho)
          ntrits = 0
          nfsav = evaluations
          phase = TrustStep
        } else if ntrits == -1 {
          phase = EvaluateStep
        } else {
          return bobyqa_pole_result(
            model,
            base,
            scaled.lower,
            scaled.upper,
            sl,
            su,
            evaluations,
            iterations,
            ParameterTolerance,
          )
        }
    }
  }
}
