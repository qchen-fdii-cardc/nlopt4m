// Adapted from NLopt 2.11.0 src/algs/slsqp/slsqp.c.
// The corresponding BSD notice is reproduced in THIRD_PARTY_NOTICES.

///|
/// Construct or apply SLSQP's strided Householder transformation in place.
/// Indices and offsets are zero-based, and `last` is exclusive.
pub fn householder(
  construct : Bool,
  pivot : Int32,
  first : Int32,
  last : Int32,
  u : Array[Double],
  u_offset : Int32,
  u_stride : Int32,
  initial_up : Double,
  c : Array[Double],
  c_offset : Int32,
  element_stride : Int32,
  vector_stride : Int32,
  count : Int32,
) -> Double raise @common.OptimizeError {
  if pivot < 0 ||
    first <= pivot ||
    last < first ||
    u_offset < 0 ||
    u_stride <= 0 ||
    c_offset < 0 ||
    element_stride <= 0 ||
    vector_stride <= 0 ||
    count < 0 ||
    !initial_up.is_finite() {
    raise @common.OptimizeError::InvalidInput(
      "invalid SLSQP Householder dimensions",
    )
  }
  if first == last {
    return initial_up
  }
  let end_u = u_offset.to_int64() + (last.to_int64() - 1L) * u_stride.to_int64()
  let end_c = if count == 0 {
    c_offset.to_int64()
  } else {
    c_offset.to_int64() +
    (count.to_int64() - 1L) * vector_stride.to_int64() +
    (last.to_int64() - 1L) * element_stride.to_int64()
  }
  if end_u >= u.length().to_int64() ||
    (count > 0 && end_c >= c.length().to_int64()) {
    raise @common.OptimizeError::InvalidInput(
      "SLSQP Householder array too short",
    )
  }
  let pivot_index = u_offset + pivot * u_stride
  if !u[pivot_index].is_finite() {
    raise @common.OptimizeError::InvalidInput(
      "nonfinite SLSQP Householder vector",
    )
  }
  let mut cl = u[pivot_index].abs()
  let mut up = initial_up
  if construct {
    for j in first..<last {
      let value = u[u_offset + j * u_stride]
      if !value.is_finite() {
        raise @common.OptimizeError::InvalidInput(
          "nonfinite SLSQP Householder vector",
        )
      }
      cl = value.abs().max(cl)
    }
    if cl <= 0.0 {
      return up
    }
    let inverse = 1.0 / cl
    let x = u[pivot_index] * inverse
    let mut sum = x * x
    for j in first..<last {
      let x = u[u_offset + j * u_stride] * inverse
      sum += x * x
    }
    cl *= sum.sqrt()
    if u[pivot_index] > 0.0 {
      cl = -cl
    }
    up = u[pivot_index] - cl
    if !cl.is_finite() || !up.is_finite() {
      raise @common.OptimizeError::NumericalFailure(
        "SLSQP Householder overflow",
      )
    }
    u[pivot_index] = cl
  } else if cl <= 0.0 {
    return up
  }
  if count == 0 {
    return up
  }
  let b = up * u[pivot_index]
  if !b.is_finite() {
    raise @common.OptimizeError::NumericalFailure("SLSQP Householder overflow")
  }
  if b >= 0.0 {
    return up
  }
  let inverse_b = 1.0 / b
  for j in 0..<count {
    let start = c_offset + j * vector_stride
    let p = start + pivot * element_stride
    let mut sum = c[p] * up
    for i in first..<last {
      sum += c[start + i * element_stride] * u[u_offset + i * u_stride]
    }
    if !sum.is_finite() || !inverse_b.is_finite() {
      raise @common.OptimizeError::NumericalFailure(
        "SLSQP Householder overflow",
      )
    }
    if sum != 0.0 {
      sum *= inverse_b
      c[p] += sum * up
      if !c[p].is_finite() {
        raise @common.OptimizeError::NumericalFailure(
          "SLSQP Householder overflow",
        )
      }
      for i in first..<last {
        let index = start + i * element_stride
        c[index] += sum * u[u_offset + i * u_stride]
        if !c[index].is_finite() {
          raise @common.OptimizeError::NumericalFailure(
            "SLSQP Householder overflow",
          )
        }
      }
    }
  }
  up
}
