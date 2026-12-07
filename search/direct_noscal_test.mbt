///|
test "unscaled DIRECT divides longest physical side instead of normalizing" {
  let scaled_points : Array[Array[Double]] = []
  let physical_points : Array[Array[Double]] = []
  let scaled = @nlopt4m.direct(
    x => {
      scaled_points.push(x.to_owned())
      0.0
    },
    [-9.0, -1.0],
    [9.0, 1.0],
    max_evaluations=5,
  )
  let unscaled = @nlopt4m.direct_noscal(
    x => {
      physical_points.push(x.to_owned())
      0.0
    },
    [-9.0, -1.0],
    [9.0, 1.0],
    max_evaluations=5,
  )
  assert_true(scaled.termination is MaxEvaluations)
  assert_true(unscaled.termination is MaxEvaluations)
  assert_eq(scaled_points.length(), 5)
  assert_eq(physical_points.length(), 5)
  assert_eq(scaled_points[0], [0.0, 0.0])
  assert_eq(physical_points[0], [0.0, 0.0])
  assert_true(scaled_points[3][1] < -0.6)
  assert_eq(physical_points[3][1], 0.0)
  assert_true(physical_points[3][0] < -1.9)
}

///|
test "unscaled DIRECT finds targets and preserves interrupted best points" {
  let result = @nlopt4m.direct_noscal(
    x => {
      assert_eq(x[1], 7.0)
      let difference = x[0] - 0.25
      difference * difference
    },
    [0.0, 7.0],
    [1.0, 7.0],
    target_value=1.0e-5,
    max_evaluations=1000,
  )
  assert_true(result.termination is TargetReached)
  assert_true(result.value <= 1.0e-5)
  assert_true(result.evaluations <= 1000)
  let interrupted = @nlopt4m.direct_noscal(
    x => (x[0] - 0.1) * (x[0] - 0.1),
    [0.0],
    [1.0],
    max_evaluations=2,
  )
  assert_true(interrupted.termination is MaxEvaluations)
  assert_eq(interrupted.evaluations, 2)
  assert_true(interrupted.value < 0.01)
}

///|
test "unscaled DIRECT reports unrepresentable physical rectangle size" {
  try
    @nlopt4m.direct_noscal(_ => 1.0, [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [
      1.6e308, 1.6e308, 1.6e308, 1.6e308, 1.6e308, 1.6e308,
    ])
  catch {
    @nlopt4m.OptimizeError::NumericalFailure(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected unrepresentable rectangle size")
  }
}

///|
test "unscaled DIRECT handles fixed boxes and rejects invalid bounds" {
  let fixed = @nlopt4m.direct_noscal(_ => 1.0, [7.0], [7.0])
  assert_true(fixed.termination is Stagnated)
  assert_eq(fixed.evaluations, 1)
  try @nlopt4m.direct_noscal(_ => 0.0, [1.0], [0.0]) catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected invalid bounds")
  }
}
