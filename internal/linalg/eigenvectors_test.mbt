///|
test "symmetric eigenvectors are orthonormal and satisfy eigen equations" {
  let a = [[2.0, 1.0, -0.5], [1.0, -1.0, 2.0], [-0.5, 2.0, 3.0]]
  let (values, vectors) = @linalg.symmetric_eigen(a)
  for j in 0..<3 {
    for k in 0..<3 {
      let mut dot = 0.0
      for i in 0..<3 {
        dot += vectors[i][j] * vectors[i][k]
      }
      let expected = if j == k { 1.0 } else { 0.0 }
      assert_true((dot - expected).abs() < 1.0e-12)
    }
    for i in 0..<3 {
      let mut av = 0.0
      for k in 0..<3 {
        av += a[i][k] * vectors[k][j]
      }
      assert_true((av - values[j] * vectors[i][j]).abs() < 1.0e-12)
    }
  }
}
