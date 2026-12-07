///|
test "MLSL critical radius uses box volume and free dimensions" {
  let one_dimensional = mlsl_radius([2.0], 10)
  let expected = 0.2 * @math.ln(10.0)
  assert_true((one_dimensional - expected).abs() < 1.0e-12)
  assert_eq(one_dimensional, mlsl_radius([0.0, 2.0], 10))
  let two_dimensional = mlsl_radius([2.0, 3.0], 10)
  let expected_2d = (12.0 * @math.ln(10.0) / (10.0 * @math.PI)).sqrt()
  assert_true((two_dimensional - expected_2d).abs() < 1.0e-12)
}

///|
test "MLSL excludes nearby better points and already minimized starts" {
  let points : Array[MlslPoint] = [
    { x: [0.0], value: 0.0, started: false, },
    { x: [0.2], value: 1.0, started: false, },
    { x: [0.8], value: 2.0, started: false, },
  ]
  assert_false(mlsl_candidate(points[:], [], points[1], 0.3))
  assert_true(mlsl_candidate(points[:], [], points[2], 0.3))
  let minima : Array[MlslPoint] = [{ x: [0.75], value: -1.0, started: true, }]
  assert_false(mlsl_candidate(points[:], minima[:], points[2], 0.3))
  points[0].started = true
  assert_false(mlsl_candidate(points[:], [], points[0], 0.3))
  assert_true(mlsl_near([0.0, 0.0], [0.3, 0.4], 0.5))
  assert_false(mlsl_near([0.0, 0.0], [0.3, 0.5], 0.5))
}

///|
test "Halton bases and radical inverses are generated independently" {
  let bases = mlsl_prime_bases([1.0, 0.0, 1.0, 1.0, 1.0])
  assert_eq(bases, [2, 3, 5, 7])
  assert_eq(mlsl_radical_inverse(5, 2), 0.625)
  assert_true((mlsl_radical_inverse(4, 3) - 4.0 / 9.0).abs() < 1.0e-15)
}
