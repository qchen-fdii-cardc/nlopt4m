// Adapted from NLopt 2.11.0 src/algs/newuoa/newuoa.c.
// The corresponding MIT notices are reproduced in THIRD_PARTY_NOTICES.

///|
#derive(Debug, Eq)
pub(all) enum SolverStop {
  StopValue
  FunctionTolerance
  ParameterTolerance
  EvaluationLimit
  IterationLimit
  Success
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
  FindGeometry
  PrepareStep
  EvaluateStep
  ReduceRadius
}

///|
fn solver_result(
  base : ArrayView[Double],
  center : ArrayView[Double],
  value : Double,
  evaluations : Int32,
  iterations : Int32,
  stop : SolverStop,
) -> SolverResult raise @common.OptimizeError {
  let point = [ for i in 0..<base.length() => base[i] + center[i] ]
  check_finite(point)
  { point, value, evaluations, iterations, stop, }
}

///|
fn function_stopped(
  value : Double,
  previous : Double,
  tol : @common.Tolerance?,
) -> Bool {
  match tol {
    None => false
    Some(t) =>
      (value - previous).abs() < t.absolute ||
      (value - previous).abs() <
      t.relative * (value.abs() + previous.abs()) * 0.5 ||
      (t.relative > 0.0 && value == previous)
  }
}

///|
/// Run the NLopt NEWUOA iteration on a scaled problem.
pub fn solve(
  initial : ArrayView[Double],
  npt : Int32,
  radius : Double,
  final_radius : Double,
  lower : ArrayView[Double]?,
  upper : ArrayView[Double]?,
  objective : (ArrayView[Double]) -> Double raise,
  max_evaluations : Int32,
  max_iterations : Int32,
  target : Double?,
  function_tolerance : @common.Tolerance?,
) -> SolverResult raise {
  if !final_radius.is_finite() ||
    final_radius < 0.0 ||
    max_evaluations <= 0 ||
    max_iterations <= 0 {
    raise @common.OptimizeError::InvalidInput("invalid NEWUOA solver limits")
  }
  if function_tolerance is Some(tol) &&
    (
      !tol.relative.is_finite() ||
      !tol.absolute.is_finite() ||
      tol.relative < 0.0 ||
      tol.absolute < 0.0
    ) {
    raise @common.OptimizeError::InvalidInput(
      "invalid NEWUOA function tolerance",
    )
  }
  let initial_model = initialize(
    initial,
    npt,
    radius,
    lower,
    upper,
    objective,
    max_evaluations~,
    stop_value?=target,
  )
  let n = initial.length()
  let mut evaluations = initial_model.evaluations
  let mut iterations = 0
  match initial_model.stop {
    StopValue =>
      return {
        point: initial_model.best_point,
        value: initial_model.best_value,
        evaluations,
        iterations,
        stop: StopValue,
      }
    EvaluationLimit =>
      return {
        point: initial_model.best_point,
        value: initial_model.best_value,
        evaluations,
        iterations,
        stop: EvaluationLimit,
      }
    Initialized => ()
  }
  let mut base = initial_model.base
  let mut best = initial_model.best
  let mut best_value = initial_model.values[best]
  let mut values = initial_model.values
  let mut bmat = initial_model.bmat
  let mut zmat = initial_model.zmat
  let mut model : QuadraticModel = {
    points: initial_model.points,
    center: [
      for i in 0..<n => initial_model.points[i][best]
    ],
    gradient: initial_model.gradient,
    hessian: initial_model.hessian,
    implicit_hessian: initial_model.implicit_hessian,
  }
  let mut idz = 1
  let mut rho = radius
  let mut delta = rho
  let mut nfsav = evaluations
  let mut diffa = 0.0
  let mut diffb = 0.0
  let mut diffc = 0.0
  let mut rejected = 0
  let mut ratio = 0.0
  let mut dnorm = 0.0
  let mut dsq = 0.0
  let mut step = Array::make(n, 0.0)
  let mut knew = -1
  let mut dstep = 0.0
  let mut alpha = 0.0
  let mut short_step = false
  let mut lagrange : LagrangeValues? = None
  let mut phase = TrustStep
  for ;; {
    match phase {
      TrustStep => {
        if iterations >= max_iterations {
          return solver_result(
            base,
            model.center,
            best_value,
            evaluations,
            iterations,
            IterationLimit,
          )
        }
        iterations += 1
        let curvature = match (lower, upper) {
          (Some(lb), Some(ub)) => {
            let result = bounded_trust_region(model, delta, base, lb, ub)
            step = result.step
            result.minimum_curvature
          }
          _ => {
            let result = unbounded_trust_region(model, delta)
            step = result.step
            result.minimum_curvature
          }
        }
        dsq = 0.0
        for value in step {
          dsq += value * value
        }
        check_finite([dsq])
        dnorm = delta.min(dsq.sqrt())
        knew = -1
        short_step = dnorm < 0.5 * rho
        if short_step {
          delta *= 0.1
          ratio = -1.0
          if delta <= 1.5 * rho {
            delta = rho
          }
          if evaluations <= nfsav + 2 ||
            curvature * 0.125 * rho * rho <= diffa.max(diffb).max(diffc) {
            phase = FindGeometry
          } else {
            phase = ReduceRadius
          }
        } else {
          phase = PrepareStep
        }
      }
      FindGeometry => {
        let mut largest = delta * 4.0 * delta
        knew = -1
        for k in 0..<npt {
          let mut distance = 0.0
          for j in 0..<n {
            let diff = model.points[j][k] - model.center[j]
            distance += diff * diff
          }
          check_finite([distance])
          if distance > largest {
            largest = distance
            knew = k
          }
        }
        if knew >= 0 {
          short_step = false
          dstep = (0.1 * largest.sqrt()).min(0.5 * delta).max(rho)
          dsq = dstep * dstep
          check_finite([dstep, dsq])
          phase = PrepareStep
        } else if ratio > 0.0 || delta.max(dnorm) > rho {
          phase = TrustStep
        } else {
          phase = ReduceRadius
        }
      }
      PrepareStep => {
        let mut center_sq = 0.0
        for x in model.center {
          center_sq += x * x
        }
        check_finite([center_sq])
        if dsq <= center_sq * 0.001 {
          let shifted = shift_base(model, base, bmat, zmat, idz)
          base = shifted.base
          bmat = shifted.bmat
          model = {
            ..model,
            points: shifted.points,
            center: Array::make(n, 0.0),
            gradient: shifted.gradient,
            hessian: shifted.hessian,
          }
        }
        if knew >= 0 {
          match (lower, upper) {
            (Some(lb), Some(ub)) => {
              let result = bounded_geometry_step(
                model.points,
                model.center,
                bmat,
                zmat,
                idz,
                knew,
                dstep,
                base,
                lb,
                ub,
              )
              step = result.step
              alpha = result.alpha
            }
            _ => {
              let result = unbounded_geometry_step(
                model.points,
                model.center,
                bmat,
                zmat,
                idz,
                knew,
                dstep,
              )
              step = result.step
              alpha = result.alpha
            }
          }
        }
        let computed = lagrange_values(
          model.points,
          model.center,
          bmat,
          zmat,
          idz,
          best,
          step,
          squared_length=dsq,
        )
        if knew >= 0 {
          let tau = computed.vlag[knew]
          if tau == 0.0 {
            raise @common.OptimizeError::NumericalFailure(
              "singular NEWUOA geometry denominator",
            )
          }
          let cancellation = 1.0 + alpha * computed.beta / (tau * tau)
          check_finite([cancellation])
          if cancellation.abs() <= 0.8 {
            let repaired = repair_denominator(
              model.points,
              model.center,
              bmat,
              zmat,
              idz,
              best,
              knew,
              step,
              base,
              lower,
              upper,
            )
            step = repaired.step
            lagrange = Some({
              w: repaired.w,
              vlag: repaired.vlag,
              beta: repaired.beta,
            })
          } else {
            lagrange = Some(computed)
          }
        } else {
          lagrange = Some(computed)
        }
        phase = EvaluateStep
      }
      EvaluateStep => {
        if evaluations >= max_evaluations {
          return solver_result(
            base,
            model.center,
            best_value,
            evaluations,
            iterations,
            EvaluationLimit,
          )
        }
        let xnew = [ for i in 0..<n => model.center[i] + step[i] ]
        let point = [ for i in 0..<n => base[i] + xnew[i] ]
        check_finite(point)
        match (lower, upper) {
          (Some(lb), Some(ub)) =>
            for i in 0..<n {
              point[i] = point[i].max(lb[i]).min(ub[i])
            }
          _ => ()
        }
        let value = objective(point)
        if !value.is_finite() {
          raise @common.OptimizeError::NumericalFailure(
            "invalid NEWUOA objective value",
          )
        }
        evaluations += 1
        if target is Some(target_value) && value < target_value {
          return { point, value, evaluations, iterations, stop: StopValue, }
        }
        if lagrange is None {
          // A final short trust step is evaluated without updating the model.
          if value < best_value {
            return { point, value, evaluations, iterations, stop: Success, }
          }
          return solver_result(
            base,
            model.center,
            best_value,
            evaluations,
            iterations,
            Success,
          )
        }
        guard lagrange is Some(lag) else {
          raise @common.OptimizeError::NumericalFailure(
            "missing NEWUOA update state",
          )
        }
        let mut vquad = 0.0
        let mut ih = 0
        for j in 0..<n {
          vquad += step[j] * model.gradient[j]
          for i in 0..<=j {
            let mut temp = step[i] * xnew[j] + step[j] * model.center[i]
            if i == j {
              temp *= 0.5
            }
            vquad += temp * model.hessian[ih]
            ih += 1
          }
        }
        for k in 0..<npt {
          vquad += model.implicit_hessian[k] * lag.w[k]
        }
        let diff = value - best_value - vquad
        check_finite([vquad, diff])
        diffc = diffb
        diffb = diffa
        diffa = diff.abs()
        if dnorm > rho {
          nfsav = evaluations
        }
        let previous = best_value
        if value < best_value {
          best_value = value
          model = { ..model, center: xnew.copy(), }
          if function_stopped(best_value, previous, function_tolerance) {
            return solver_result(
              base,
              model.center,
              best_value,
              evaluations,
              iterations,
              FunctionTolerance,
            )
          }
        }
        let geometry_step = knew >= 0
        if !geometry_step {
          if vquad >= 0.0 {
            return solver_result(
              base,
              model.center,
              best_value,
              evaluations,
              iterations,
              Success,
            )
          }
          ratio = (value - previous) / vquad
          delta = if ratio <= 0.1 {
            0.5 * dnorm
          } else if ratio <= 0.7 {
            (0.5 * delta).max(dnorm)
          } else {
            (0.5 * delta).max(2.0 * dnorm)
          }
          if delta <= 1.5 * rho {
            delta = rho
          }
          let threshold = (0.1 * delta).max(rho)
          let radius_sq = threshold * threshold
          let mut determinant = if value >= previous { 1.0 } else { 0.0 }
          knew = -1
          for k in 0..<npt {
            let mut hdiag = 0.0
            for j in 0..<zmat.length() {
              let z = zmat[j][k]
              hdiag += (if j + 1 < idz { -1.0 } else { 1.0 }) * z * z
            }
            let mut score = (lag.beta * hdiag + lag.vlag[k] * lag.vlag[k]).abs()
            let mut distance = 0.0
            for j in 0..<n {
              let d = model.points[j][k] - model.center[j]
              distance += d * d
            }
            if distance > radius_sq {
              let factor = distance / radius_sq
              score *= factor * (factor * factor)
            }
            check_finite([score, distance])
            if score > determinant && (value < previous || k != best) {
              determinant = score
              knew = k
            }
          }
          if knew < 0 {
            phase = FindGeometry
            continue
          }
        }
        let update = interpolation_update(
          bmat,
          zmat,
          lag.vlag,
          lag.beta,
          knew,
          idz,
        )
        bmat = update.bmat
        zmat = update.zmat
        idz = update.idz
        let replaced = replace_model_point(
          model, values, bmat, zmat, idz, knew, xnew, value, diff,
        )
        values = replaced.values
        model = {
          ..model,
          points: replaced.points,
          gradient: replaced.gradient,
          hessian: replaced.hessian,
          implicit_hessian: replaced.implicit_hessian,
        }
        let least = least_norm_update(
          model,
          values,
          bmat,
          zmat,
          idz,
          best,
          rejected,
          !geometry_step,
          delta,
          rho,
          ratio,
        )
        model = least.model
        rejected = least.rejected_count
        if value < previous {
          best = knew
        }
        phase = if value <= previous + 0.1 * vquad || geometry_step {
          TrustStep
        } else {
          FindGeometry
        }
      }
      ReduceRadius =>
        if rho > final_radius {
          delta = 0.5 * rho
          let factor = rho / final_radius
          rho = if factor <= 16.0 {
            final_radius
          } else if factor <= 250.0 {
            factor.sqrt() * final_radius
          } else {
            0.1 * rho
          }
          delta = delta.max(rho)
          nfsav = evaluations
          phase = TrustStep
        } else if short_step {
          lagrange = None
          phase = EvaluateStep
        } else {
          return solver_result(
            base,
            model.center,
            best_value,
            evaluations,
            iterations,
            ParameterTolerance,
          )
        }
    }
  }
}
