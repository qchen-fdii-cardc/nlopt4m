///|
test "randomized DIRECT-L reproduces its seeded trajectory" {
  let first : Array[Array[Double]] = []
  let second : Array[Array[Double]] = []
  let a = @nlopt4m.direct_l_rand(
    x => {
      first.push(x.to_owned())
      (x[0] - 0.3) * (x[0] - 0.3) + (x[1] - 0.7) * (x[1] - 0.7)
    },
    [0.0, 0.0],
    [1.0, 1.0],
    seed=123UL,
    max_evaluations=100,
  )
  let b = @nlopt4m.direct_l_rand(
    x => {
      second.push(x.to_owned())
      (x[0] - 0.3) * (x[0] - 0.3) + (x[1] - 0.7) * (x[1] - 0.7)
    },
    [0.0, 0.0],
    [1.0, 1.0],
    seed=123UL,
    max_evaluations=100,
  )
  assert_eq(first, second)
  assert_true((first[1][0] == 0.5) != (first[1][1] == 0.5))
  assert_eq(first[1][0] + first[2][0], 1.0)
  assert_eq(first[1][1] + first[2][1], 1.0)
  assert_eq(a.x, b.x)
  assert_eq(a.value, b.value)
  assert_eq(a.evaluations, 100)
  assert_true(a.termination is MaxEvaluations)
}

///|
test "randomized unscaled DIRECT-L picks one near-longest physical side" {
  let mut saw_first = false
  let mut saw_second = false
  for seed in [0UL, 1UL, 2UL, 3UL, 4UL, 5UL, 6UL, 7UL] {
    let points : Array[Array[Double]] = []
    let result = @nlopt4m.direct_l_rand_noscal(
      x => {
        points.push(x.to_owned())
        0.0
      },
      [0.0, 0.0],
      [1.0, 0.97],
      seed~,
      max_evaluations=2,
    )
    assert_true(result.termination is MaxEvaluations)
    assert_eq(result.evaluations, 2)
    assert_eq(points[0], [0.5, 0.485])
    if points[1][0] != points[0][0] {
      saw_first = true
      assert_eq(points[1][1], points[0][1])
    } else {
      saw_second = true
      assert_true(points[1][1] != points[0][1])
    }
  }
  assert_true(saw_first && saw_second)
  let points : Array[Array[Double]] = []
  ignore(
    @nlopt4m.direct_l_rand_noscal(
      x => {
        points.push(x.to_owned())
        0.0
      },
      [0.0, 0.0],
      [1.0, 0.9],
      seed=7UL,
      max_evaluations=2,
    ),
  )
  assert_true(points[1][0] < points[0][0])
  assert_eq(points[1][1], points[0][1])
}
