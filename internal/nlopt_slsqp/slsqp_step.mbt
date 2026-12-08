// Adapted from NLopt 2.11.0 src/algs/slsqp/slsqp.c.
// The corresponding BSD notice is reproduced in THIRD_PARTY_NOTICES.

///|
fn SlsqpState::quadratic_direction(
  self : SlsqpState,
) -> (LsqResult, Double) raise @common.OptimizeError {
  let lower = [ for i in 0..<self.n => self.lower[i] - self.x[i] ]
  let upper = [ for i in 0..<self.n => self.upper[i] - self.x[i] ]
  let result = quadratic_subproblem(
    self.factors,
    self.g,
    self.a,
    self.c,
    self.equalities,
    lower,
    upper,
    None,
  )
  let inconsistent = result is Incompatible ||
    (result is RankDeficientEquality && self.equalities == self.n)
  if !inconsistent {
    return (result, 1.0)
  }
  let augmented = [ for column in self.a => column.copy() ]
  augmented.push(
    [
      for j in 0..<self.m => {
        if j < self.equalities {
          -self.c[j]
        } else {
          (-self.c[j]).max(0.0)
        }
      }
    ],
  )
  let gradient = self.g.copy()
  gradient.push(0.0)
  lower.push(0.0)
  upper.push(1.0)
  let mut diagonal = 100.0
  for attempt in 0..<6 {
    let restored = quadratic_subproblem(
      self.factors,
      gradient,
      augmented,
      self.c,
      self.equalities,
      lower,
      upper,
      Some(diagonal),
    )
    match restored {
      Solution(point, multipliers) =>
        return (
          Solution(point[:self.n].to_owned(), multipliers),
          1.0 - point[self.n],
        )
      Incompatible =>
        if attempt == 5 {
          return (Incompatible, 0.0)
        } else {
          diagonal *= 10.0
        }
      _ => return (restored, 0.0)
    }
  }
  raise @common.OptimizeError::NumericalFailure(
    "invalid SLSQP restoration state",
  )
}

///|
fn SlsqpState::line_request(
  self : SlsqpState,
) -> SlsqpRequest raise @common.OptimizeError {
  self.line += 1
  self.h3 *= self.alpha
  for i in 0..<self.n {
    self.step[i] *= self.alpha
    self.x[i] = (self.old_x[i] + self.step[i]).clamp(
      min=self.lower[i],
      max=self.upper[i],
    )
    if !self.x[i].is_finite() || !self.step[i].is_finite() {
      raise @common.OptimizeError::NumericalFailure(
        "SLSQP line search overflow",
      )
    }
  }
  if self.line == 1 {
    self.phase = LineWithGradient
    ValuesAndGradient
  } else {
    self.phase = LineValues
    Values
  }
}

///|
fn SlsqpState::accept_line(
  self : SlsqpState,
) -> SlsqpRequest raise @common.OptimizeError {
  let mut violation = 0.0
  for j in 0..<self.m {
    violation += self.violation(j)
  }
  self.h3 = violation
  if (
      (self.f - self.f0).abs() < self.accuracy ||
      nnls_norm(self.step[:]) < self.accuracy
    ) &&
    violation < self.accuracy {
    self.phase = Done
    Converged
  } else {
    self.phase = Gradient
    Gradient
  }
}

///|
/// Advance the inexact-line-search SLSQP reverse-communication state.
/// Constraints use the internal convention c >= 0 for inequalities.
pub fn SlsqpState::advance(
  self : SlsqpState,
  evaluation : SlsqpEvaluation,
) -> SlsqpRequest raise @common.OptimizeError {
  match self.phase {
    Start => {
      self.validate_evaluation(evaluation, true)
      self.f = evaluation.value
      self.c = evaluation.constraints.copy()
      self.store_derivatives(evaluation)
      self.phase = Reset
    }
    LineWithGradient | LineValues => {
      let needs_gradient = self.phase is LineWithGradient
      self.validate_evaluation(evaluation, needs_gradient)
      self.f = evaluation.value
      self.c = evaluation.constraints.copy()
      if needs_gradient {
        self.store_derivatives(evaluation)
      }
      let mut merit = self.f
      for j in 0..<self.m {
        merit += self.mu[j] * self.violation(j)
      }
      let change = merit - self.t0
      if !change.is_finite() {
        raise @common.OptimizeError::NumericalFailure("SLSQP merit overflow")
      }
      if change <= self.h3 / 10.0 || self.line > 10 {
        return self.accept_line()
      }
      self.alpha = (self.h3 / (2.0 * (self.h3 - change))).max(0.1)
      if !self.alpha.is_finite() {
        raise @common.OptimizeError::NumericalFailure(
          "invalid SLSQP line search step",
        )
      }
      return self.line_request()
    }
    Gradient => {
      self.validate_evaluation(evaluation, true)
      self.f = evaluation.value
      self.c = evaluation.constraints.copy()
      self.store_derivatives(evaluation)
      self.factors = update_bfgs(
        self.factors,
        self.step,
        self.g,
        self.a,
        self.multipliers,
        self.old_lagrangian_gradient,
      )
      self.phase = Main
    }
    _ =>
      raise @common.OptimizeError::InvalidInput(
        "SLSQP state is not awaiting evaluation",
      )
  }
  for ;; {
    match self.phase {
      Reset => {
        self.resets += 1
        if self.resets > 5 {
          let tolerance = 10.0 * self.accuracy
          self.phase = Done
          return if (
              (self.f - self.f0).abs() < tolerance ||
              nnls_norm(self.step[:]) < tolerance
            ) &&
            self.h3 < tolerance {
            Converged
          } else {
            PositiveDirectionalDerivative
          }
        }
        self.factors.fill(0.0)
        let mut index = 0
        for i in 0..<self.n {
          self.factors[index] = 1.0
          index += self.n - i
        }
        self.phase = Main
      }
      Main => {
        self.iteration += 1
        if self.max_iterations > 0 && self.iteration > self.max_iterations {
          self.phase = Done
          return IterationLimit
        }
        let (subproblem, h4) = self.quadratic_direction()
        match subproblem {
          Solution(point, multipliers) => {
            self.step = point
            self.multipliers = multipliers[:self.m].to_owned()
          }
          Incompatible => {
            self.phase = Done
            return Incompatible
          }
          RankDeficientEquality => {
            self.phase = Done
            return RankDeficientEquality
          }
          RankDeficientInequalityObjective => {
            self.phase = Done
            return RankDeficientInequalityObjective
          }
          RankDeficientUnconstrainedObjective => {
            self.phase = Done
            return RankDeficientUnconstrainedObjective
          }
          IterationLimit => {
            self.phase = Done
            return SubproblemIterationLimit
          }
        }
        self.old_lagrangian_gradient = [
          for i in 0..<self.n => {
            let mut dot = 0.0
            for j in 0..<self.m {
              dot += self.a[i][j] * self.multipliers[j]
            }
            self.g[i] - dot
          }
        ]
        self.f0 = self.f
        self.old_x = self.x.copy()
        let mut gs = 0.0
        for i in 0..<self.n {
          gs += self.g[i] * self.step[i]
        }
        let mut convergence = gs.abs()
        let mut violation = 0.0
        for j in 0..<self.m {
          violation += self.violation(j)
          let multiplier = self.multipliers[j].abs()
          self.mu[j] = multiplier.max((self.mu[j] + multiplier) / 2.0)
          convergence += multiplier * self.c[j].abs()
        }
        if !gs.is_finite() || !convergence.is_finite() || !violation.is_finite() {
          raise @common.OptimizeError::NumericalFailure(
            "SLSQP convergence overflow",
          )
        }
        if convergence < self.accuracy && violation < self.accuracy {
          self.phase = Done
          return Converged
        }
        let mut penalty = 0.0
        for j in 0..<self.m {
          penalty += self.mu[j] * self.violation(j)
        }
        self.t0 = self.f + penalty
        self.h3 = gs - penalty * h4
        if !self.t0.is_finite() || !self.h3.is_finite() {
          raise @common.OptimizeError::NumericalFailure("SLSQP merit overflow")
        }
        if self.h3 >= 0.0 {
          self.phase = Reset
          continue
        }
        self.line = 0
        self.alpha = 1.0
        return self.line_request()
      }
      _ =>
        raise @common.OptimizeError::NumericalFailure(
          "invalid SLSQP state transition",
        )
    }
  }
}
