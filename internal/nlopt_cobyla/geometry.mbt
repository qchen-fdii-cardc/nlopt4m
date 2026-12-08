// Adapted from NLopt 2.11.0 src/algs/cobyla/cobyla.c.
// The corresponding MIT notices are reproduced in THIRD_PARTY_NOTICES.

///|
pub(all) struct SimplexGeometry {
  sigma : Array[Double]
  eta : Array[Double]
  acceptable : Bool
}

///|
/// Check the inverse and compute the simplex quality measures used by COBYLA.
pub fn Simplex::geometry(
  self : Simplex,
  radius : Double,
) -> SimplexGeometry raise @common.OptimizeError {
  let n = self.pole.length()
  if self.evaluations != n + 1 || !radius.is_finite() || radius <= 0.0 {
    raise @common.OptimizeError::InvalidInput("invalid COBYLA geometry radius")
  }
  let mut error = 0.0
  for i in 0..<n {
    for j in 0..<n {
      let mut value = if i == j { -1.0 } else { 0.0 }
      for k in 0..<n {
        if self.edges[j][k] != 0.0 {
          value += self.inverse[i][k] * self.edges[j][k]
        }
      }
      if !value.is_finite() {
        raise @common.OptimizeError::NumericalFailure(
          "COBYLA simplex inverse overflow",
        )
      }
      error = error.max(value.abs())
    }
  }
  if error > 0.1 {
    raise @common.OptimizeError::NumericalFailure(
      "inaccurate COBYLA simplex inverse",
    )
  }
  let sigma = Array::make(n, 0.0)
  let eta = Array::make(n, 0.0)
  let mut acceptable = true
  for j in 0..<n {
    let mut inverse_norm = 0.0
    let mut edge_norm = 0.0
    for i in 0..<n {
      inverse_norm += self.inverse[j][i] * self.inverse[j][i]
      edge_norm += self.edges[j][i] * self.edges[j][i]
    }
    sigma[j] = 1.0 / inverse_norm.sqrt()
    eta[j] = edge_norm.sqrt()
    if !sigma[j].is_finite() || !eta[j].is_finite() {
      raise @common.OptimizeError::NumericalFailure(
        "COBYLA simplex geometry overflow",
      )
    }
    if sigma[j] < 0.25 * radius || eta[j] > 2.1 * radius {
      acceptable = false
    }
  }
  { sigma, eta, acceptable, }
}

///|
/// Select the vertex replaced by a trial step, following NLopt's geometry and
/// merit-reduction rules. `None` means the trial should not replace a vertex.
pub fn Simplex::replacement_vertex(
  self : Simplex,
  displacement : ArrayView[Double],
  actual_reduction : Double,
  radius : Double,
  geometry : SimplexGeometry,
) -> Int32? raise @common.OptimizeError {
  let n = self.pole.length()
  if self.evaluations != n + 1 ||
    displacement.length() != n ||
    displacement.any(value => !value.is_finite()) ||
    !actual_reduction.is_finite() ||
    !radius.is_finite() ||
    radius <= 0.0 ||
    geometry.sigma.length() != n ||
    geometry.eta.length() != n ||
    geometry.sigma.any(value => !value.is_finite() || value < 0.0) ||
    geometry.eta.any(value => !value.is_finite() || value < 0.0) {
    raise @common.OptimizeError::InvalidInput("invalid COBYLA trial geometry")
  }
  let mut ratio = if actual_reduction <= 0.0 { 1.0 } else { 0.0 }
  let sigma_bar = Array::make(n, 0.0)
  let mut drop = None
  for j in 0..<n {
    let mut product = 0.0
    for i in 0..<n {
      product += self.inverse[j][i] * displacement[i]
    }
    let magnitude = product.abs()
    sigma_bar[j] = magnitude * geometry.sigma[j]
    if !magnitude.is_finite() || !sigma_bar[j].is_finite() {
      raise @common.OptimizeError::NumericalFailure(
        "COBYLA trial geometry overflow",
      )
    }
    if magnitude > ratio {
      drop = Some(j)
      ratio = magnitude
    }
  }
  let mut edge_maximum = 1.1 * radius
  for j in 0..<n {
    if sigma_bar[j] >= 0.25 * radius || sigma_bar[j] >= geometry.sigma[j] {
      let mut distance = geometry.eta[j]
      if actual_reduction > 0.0 {
        let mut squared = 0.0
        for i in 0..<n {
          let difference = displacement[i] - self.edges[j][i]
          squared += difference * difference
        }
        distance = squared.sqrt()
      }
      if !distance.is_finite() {
        raise @common.OptimizeError::NumericalFailure(
          "COBYLA trial distance overflow",
        )
      }
      if distance > edge_maximum {
        drop = Some(j)
        edge_maximum = distance
      }
    }
  }
  drop
}
