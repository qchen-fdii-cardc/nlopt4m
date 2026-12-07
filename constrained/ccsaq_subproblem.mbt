///|
priv enum CcsaShape {
  Quadratic
  MovingAsymptotes(Array[Double])
}

///|
priv struct CcsaqModel {
  gradient : Array[Double]
  constraint_values : Array[Double]
  constraint_gradients : Array[Array[Double]]
  lower_step : Array[Double]
  upper_step : Array[Double]
  curvature : Double
  shape : CcsaShape
}

///|
fn CcsaqModel::step(
  self : CcsaqModel,
  lambda : ArrayView[Double],
) -> Array[Double] raise OptimizeError {
  let mut total = 1.0
  for weight in lambda {
    total += weight
  }
  let denominator = self.curvature * total
  if !denominator.is_finite() || denominator <= 0.0 {
    raise OptimizeError::NumericalFailure("CCSA dual denominator overflow")
  }
  let step = self.gradient.mapi((j, value) => {
    let coordinate = match self.shape {
      Quadratic => {
        let mut slope = value
        for i in 0..<lambda.length() {
          slope += lambda[i] * self.constraint_gradients[i][j]
        }
        if !slope.is_finite() {
          raise OptimizeError::NumericalFailure("CCSA dual slope overflow")
        }
        -slope / denominator
      }
      MovingAsymptotes(asymptotes) => {
        let mut positive = value.max(0.0) + self.curvature
        let mut negative = (-value).max(0.0) + self.curvature
        for i in 0..<lambda.length() {
          let derivative = self.constraint_gradients[i][j]
          positive += lambda[i] * (derivative.max(0.0) + self.curvature)
          negative += lambda[i] * ((-derivative).max(0.0) + self.curvature)
        }
        if !positive.is_finite() || !negative.is_finite() {
          raise OptimizeError::NumericalFailure("MMA dual coefficient overflow")
        }
        let scale = positive.max(negative)
        let p = (positive / scale).sqrt()
        let q = (negative / scale).sqrt()
        asymptotes[j] * ((q - p) / (p + q))
      }
    }
    coordinate.clamp(min=self.lower_step[j], max=self.upper_step[j])
  })
  step
}

///|
fn CcsaqModel::term(
  self : CcsaqModel,
  derivative : Double,
  axis : Int32,
  step : Double,
) -> Double raise OptimizeError {
  let value = match self.shape {
    Quadratic => derivative * step + 0.5 * self.curvature * step * step
    MovingAsymptotes(asymptotes) => {
      let pole = asymptotes[axis]
      if step.abs() >= pole {
        raise OptimizeError::NumericalFailure("MMA step reached an asymptote")
      }
      let positive = derivative.max(0.0) + self.curvature
      let negative = (-derivative).max(0.0) + self.curvature
      pole * step * (positive / (pole - step) - negative / (pole + step))
    }
  }
  if !value.is_finite() {
    raise OptimizeError::NumericalFailure("CCSA model term overflow")
  }
  value
}

///|
fn CcsaqModel::objective(
  self : CcsaqModel,
  base : Double,
  step : ArrayView[Double],
) -> Double raise OptimizeError {
  let mut value = base
  for j in 0..<step.length() {
    value += self.term(self.gradient[j], j, step[j])
  }
  if !value.is_finite() {
    raise OptimizeError::NumericalFailure("CCSA objective model overflow")
  }
  value
}

///|
fn CcsaqModel::constraint(
  self : CcsaqModel,
  index : Int32,
  step : ArrayView[Double],
) -> Double raise OptimizeError {
  let mut value = self.constraint_values[index]
  for j in 0..<step.length() {
    value += self.term(self.constraint_gradients[index][j], j, step[j])
  }
  if !value.is_finite() {
    raise OptimizeError::NumericalFailure("CCSA constraint model overflow")
  }
  value
}

///|
fn ccsaq_subproblem(
  model : CcsaqModel,
  penalty : Double,
  max_sweeps : Int32,
) -> Array[Double] raise OptimizeError {
  let lambda = Array::make(model.constraint_values.length(), 0.0)
  if lambda.is_empty() {
    return model.step(lambda[:])
  }
  for _ in 0..<max_sweeps {
    for i in 0..<lambda.length() {
      lambda[i] = 0.0
      let at_zero = model.constraint(i, model.step(lambda[:])[:])
      if at_zero <= 0.0 {
        continue
      }
      lambda[i] = penalty
      let at_limit = model.constraint(i, model.step(lambda[:])[:])
      if at_limit >= 0.0 {
        continue
      }
      let mut low = 0.0
      let mut high = penalty
      for _ in 0..<50 {
        let mid = low + 0.5 * (high - low)
        lambda[i] = mid
        if model.constraint(i, model.step(lambda[:])[:]) > 0.0 {
          low = mid
        } else {
          high = mid
        }
      }
      lambda[i] = low + 0.5 * (high - low)
    }
    let step = model.step(lambda[:])
    let mut residual = 0.0
    for i in 0..<lambda.length() {
      let value = model.constraint(i, step[:])
      let error = if lambda[i] == 0.0 {
        value.max(0.0)
      } else if lambda[i] == penalty {
        (-value).max(0.0)
      } else {
        value.abs()
      }
      residual = residual.max(error)
    }
    if residual <= 1.0e-8 {
      return step
    }
  }
  raise OptimizeError::NumericalFailure("CCSA dual subproblem did not converge")
}
