// Adapted from NLopt 2.11.0 src/algs/cobyla/cobyla.c.
// The corresponding MIT notices are reproduced in THIRD_PARTY_NOTICES.

///|
pub struct Simplex {
  point : Array[Double]
  pole : Array[Double]
  edges : Array[Array[Double]]
  inverse : Array[Array[Double]]
  samples : Array[Array[Double]]
  mut evaluations : Int32
  mut next_vertex : Int32
}

///|
/// Create the scaled initial simplex. Samples must be supplied in the order
/// requested by `record_initial_sample`.
pub fn Simplex::Simplex(
  initial : InitialSimplex,
) -> Simplex raise @common.OptimizeError {
  let n = initial.point.length()
  if n == 0 ||
    initial.diagonal.length() != n ||
    initial.inverse_diagonal.length() != n ||
    initial.point.any(value => !value.is_finite()) ||
    initial.diagonal.any(value => !value.is_finite() || value == 0.0) ||
    initial.inverse_diagonal.any(value => !value.is_finite() || value == 0.0) {
    raise @common.OptimizeError::InvalidInput("invalid COBYLA initial simplex")
  }
  {
    point: initial.point.copy(),
    pole: initial.point.copy(),
    edges: [
      for j in 0..<n => {
        [
          for i in 0..<n => if i == j { initial.diagonal[i] } else { 0.0 }
        ]
      }
    ],
    inverse: [
      for j in 0..<n => {
        [
          for i in 0..<n => {
            if i == j {
              initial.inverse_diagonal[i]
            } else {
              0.0
            }
          }
        ]
      }
    ],
    samples: [
      for _ in 0..<=n => []
    ],
    evaluations: 0,
    next_vertex: n,
  }
}

///|
/// Record constraint values, objective, and maximum constraint violation.
/// Returns the next scaled point, or `None` when the initial simplex is full.
pub fn Simplex::record_initial_sample(
  self : Simplex,
  values : ArrayView[Double],
) -> Array[Double]? raise @common.OptimizeError {
  let n = self.point.length()
  if self.evaluations > n ||
    values.length() < 2 ||
    values.any(value => !value.is_finite()) ||
    (self.evaluations > 0 && values.length() != self.samples[n].length()) {
    raise @common.OptimizeError::InvalidInput("invalid COBYLA simplex sample")
  }
  let j = self.next_vertex
  self.samples[j] = values.to_owned()
  self.evaluations += 1
  if j < n {
    let objective = values.length() - 2
    if self.samples[n][objective] <= values[objective] {
      self.point[j] = self.pole[j]
    } else {
      let displacement = self.point[j] - self.pole[j]
      self.pole[j] = self.point[j]
      self.samples[j] = self.samples[n]
      self.samples[n] = values.to_owned()
      for k in 0..<=j {
        self.edges[k][j] = -displacement
        let mut total = 0.0
        for i in k..<=j {
          total -= self.inverse[i][k]
        }
        if !total.is_finite() {
          raise @common.OptimizeError::NumericalFailure(
            "COBYLA initial simplex inverse overflow",
          )
        }
        self.inverse[j][k] = total
      }
    }
  }
  if self.evaluations <= n {
    self.next_vertex = self.evaluations - 1
    let next = self.next_vertex
    self.point[next] += self.edges[next][next]
    if !self.point[next].is_finite() {
      raise @common.OptimizeError::NumericalFailure(
        "COBYLA initial simplex vertex overflow",
      )
    }
    Some(self.point.copy())
  } else {
    None
  }
}

///|
/// Return the current pole, displacements, inverse and samples as independent
/// arrays. This is available after all initial samples have been recorded.
pub fn Simplex::state(
  self : Simplex,
) -> (
  Array[Double],
  Array[Array[Double]],
  Array[Array[Double]],
  Array[Array[Double]],
) raise @common.OptimizeError {
  if self.evaluations != self.point.length() + 1 {
    raise @common.OptimizeError::InvalidInput(
      "COBYLA initial simplex incomplete",
    )
  }
  (
    self.pole.copy(),
    [
      for edge in self.edges => edge.copy()
    ],
    [
      for row in self.inverse => row.copy()
    ],
    [
      for sample in self.samples => sample.copy()
    ],
  )
}

///|
/// Return the current pole even while the initial simplex is being sampled.
pub fn Simplex::pole_sample(
  self : Simplex,
) -> (Array[Double], Array[Double]) raise @common.OptimizeError {
  if self.evaluations == 0 {
    raise @common.OptimizeError::InvalidInput(
      "COBYLA pole has not been evaluated",
    )
  }
  (self.pole.copy(), self.samples[self.pole.length()].copy())
}

///|
/// Move the vertex with the best COBYLA merit value to the pole.
pub fn Simplex::select_best(
  self : Simplex,
  penalty : Double,
) -> Bool raise @common.OptimizeError {
  let n = self.pole.length()
  if self.evaluations != n + 1 || !penalty.is_finite() || penalty < 0.0 {
    raise @common.OptimizeError::InvalidInput("invalid COBYLA simplex merit")
  }
  let objective = self.samples[n].length() - 2
  let violation = objective + 1
  let mut best = n
  let mut merit = self.samples[n][objective] +
    penalty * self.samples[n][violation]
  if !merit.is_finite() {
    raise @common.OptimizeError::NumericalFailure("COBYLA merit overflow")
  }
  for j in 0..<n {
    let value = self.samples[j][objective] +
      penalty * self.samples[j][violation]
    if !value.is_finite() {
      raise @common.OptimizeError::NumericalFailure("COBYLA merit overflow")
    }
    if value < merit ||
      (
        value == merit &&
        penalty == 0.0 &&
        self.samples[j][violation] < self.samples[best][violation]
      ) {
      best = j
      merit = value
    }
  }
  if best == n {
    return false
  }
  let new_pole = self.pole.copy()
  let edges = [ for edge in self.edges => edge.copy() ]
  let inverse = [ for row in self.inverse => row.copy() ]
  for i in 0..<n {
    let displacement = edges[best][i]
    edges[best][i] = 0.0
    new_pole[i] += displacement
    let mut total = 0.0
    for k in 0..<n {
      edges[k][i] -= displacement
      total -= inverse[k][i]
    }
    inverse[best][i] = total
  }
  if new_pole.any(value => !value.is_finite()) ||
    edges.any(row => row.any(value => !value.is_finite())) ||
    inverse.any(row => row.any(value => !value.is_finite())) {
    raise @common.OptimizeError::NumericalFailure(
      "COBYLA simplex pole overflow",
    )
  }
  for i in 0..<n {
    self.pole[i] = new_pole[i]
    self.edges[i] = edges[i]
    self.inverse[i] = inverse[i]
  }
  let previous = self.samples[n]
  self.samples[n] = self.samples[best]
  self.samples[best] = previous
  true
}

///|
/// Replace one non-pole vertex and update the inverse displacement matrix.
pub fn Simplex::replace_vertex(
  self : Simplex,
  vertex : Int32,
  displacement : ArrayView[Double],
  values : ArrayView[Double],
) -> Unit raise @common.OptimizeError {
  let n = self.pole.length()
  if self.evaluations != n + 1 ||
    vertex < 0 ||
    vertex >= n ||
    displacement.length() != n ||
    displacement.any(value => !value.is_finite()) ||
    values.length() != self.samples[n].length() ||
    values.any(value => !value.is_finite()) {
    raise @common.OptimizeError::InvalidInput("invalid COBYLA simplex vertex")
  }
  let mut denominator = 0.0
  for i in 0..<n {
    denominator += self.inverse[vertex][i] * displacement[i]
  }
  if !denominator.is_finite() || denominator == 0.0 {
    raise @common.OptimizeError::NumericalFailure(
      "singular COBYLA simplex update",
    )
  }
  let inverse = [ for row in self.inverse => row.copy() ]
  for i in 0..<n {
    inverse[vertex][i] /= denominator
  }
  for j in 0..<n {
    if j != vertex {
      let mut product = 0.0
      for i in 0..<n {
        product += inverse[j][i] * displacement[i]
      }
      for i in 0..<n {
        inverse[j][i] -= product * inverse[vertex][i]
      }
    }
  }
  if inverse.any(row => row.any(value => !value.is_finite())) {
    raise @common.OptimizeError::NumericalFailure(
      "COBYLA simplex inverse overflow",
    )
  }
  self.edges[vertex] = displacement.to_owned()
  self.samples[vertex] = values.to_owned()
  for i in 0..<n {
    self.inverse[i] = inverse[i]
  }
}
