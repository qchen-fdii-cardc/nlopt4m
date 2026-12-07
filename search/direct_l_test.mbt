///|
test "locally biased DIRECT limits tied rectangles per longest-side group" {
  let original = @nlopt4m.direct(
    _ => 0.0,
    [0.0, 0.0],
    [1.0, 1.0],
    max_iterations=2,
  )
  let biased = @nlopt4m.direct_l(
    _ => 0.0,
    [0.0, 0.0],
    [1.0, 1.0],
    max_iterations=2,
  )
  assert_true(original.termination is MaxIterations)
  assert_true(biased.termination is MaxIterations)
  assert_eq(original.evaluations, 21)
  assert_eq(biased.evaluations, 11)
}

///|
test "locally biased unscaled DIRECT uses physical lengths and respects budget" {
  let points : Array[Array[Double]] = []
  let result = @nlopt4m.direct_l_noscal(
    x => {
      points.push(x.to_owned())
      (x[0] + 6.0) * (x[0] + 6.0)
    },
    [-9.0, 7.0],
    [9.0, 9.0],
    max_evaluations=2,
  )
  assert_true(result.termination is MaxEvaluations)
  assert_eq(result.evaluations, 2)
  assert_eq(points[0], [0.0, 8.0])
  assert_eq(points[1], [-6.0, 8.0])
  assert_eq(result.value, 0.0)
}

///|
test "locally biased DIRECT finds an off-center bounded target" {
  let result = @nlopt4m.direct_l(
    x => (x[0] - 0.25) * (x[0] - 0.25),
    [0.0],
    [1.0],
    target_value=1.0e-5,
    max_evaluations=1000,
  )
  assert_true(result.termination is TargetReached)
  assert_true(result.value <= 1.0e-5)
  assert_true(result.evaluations <= 1000)
}
