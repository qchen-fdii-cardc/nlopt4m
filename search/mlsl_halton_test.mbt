///|
test "Halton MLSL samples the expected sequence over free coordinates" {
  let points : Array[Array[Double]] = []
  let result = @nlopt4m.mlsl_halton_nelder_mead(
    x => {
      points.push(x.to_owned())
      1.0
    },
    [0.8, 7.0, 0.8],
    [0.0, 7.0, 0.0],
    [1.0, 7.0, 1.0],
    samples_per_generation=3,
    max_evaluations=4,
  )
  assert_true(result.termination is MaxEvaluations)
  assert_eq(result.evaluations, 4)
  assert_eq(result.seed, 0UL)
  assert_eq(points[0], [0.8, 7.0, 0.8])
  assert_eq(points[1], [0.5, 7.0, 1.0 / 3.0])
  assert_eq(points[2], [0.25, 7.0, 2.0 / 3.0])
  assert_eq(points[3], [0.75, 7.0, 1.0 / 9.0])
}

///|
test "Halton MLSL reproducibly reaches a target with its local solver" {
  let objective : (ArrayView[Double]) -> Double raise = x => {
    (x[0] - 0.31) * (x[0] - 0.31)
  }
  let a = @nlopt4m.mlsl_halton_nelder_mead(
    objective,
    [0.9],
    [0.0],
    [1.0],
    target_value=1.0e-8,
  )
  let b = @nlopt4m.mlsl_halton_nelder_mead(
    objective,
    [0.9],
    [0.0],
    [1.0],
    target_value=1.0e-8,
  )
  assert_true(a.termination is TargetReached)
  assert_true(a.value <= 1.0e-8)
  assert_eq(a.x, b.x)
  assert_eq(a.evaluations, b.evaluations)
}
