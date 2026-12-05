///|
pub fn dot(a : ArrayView[Double], b : ArrayView[Double]) -> Double {
  let mut result = 0.0
  for i in 0..<a.length() {
    result += a[i] * b[i]
  }
  result
}

///|
pub fn gradient_norm(gradient : ArrayView[Double]) -> Double {
  let mut scale = 0.0
  for g in gradient {
    scale = scale.max(g.abs())
  }
  if scale == 0.0 {
    return 0.0
  }
  let mut sum = 0.0
  for g in gradient {
    let scaled = g / scale
    sum += scaled * scaled
  }
  scale * sum.sqrt()
}

///|
pub fn identity_matrix(n : Int32) -> Array[Array[Double]] {
  [
    for i in 0..<n => [ for j in 0..<n => if i == j { 1.0 } else { 0.0 } ]
  ]
}

///|
pub fn matrix_vector(
  matrix : Array[Array[Double]],
  vector : ArrayView[Double],
) -> Array[Double] {
  matrix.map(row => dot(row[:], vector))
}
