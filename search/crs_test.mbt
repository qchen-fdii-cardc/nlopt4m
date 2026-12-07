///|
test "CRS2-LM is reproducible and reaches a bounded target" {
  let objective : (ArrayView[Double]) -> Double raise = x => {
    assert_true(x[0] >= -5.0 && x[0] <= 5.0)
    assert_true(x[1] >= -5.0 && x[1] <= 5.0)
    x[0] * x[0] + x[1] * x[1]
  }
  let a = @nlopt4m.crs2_lm(
    objective,
    [4.0, 4.0],
    [-5.0, -5.0],
    [5.0, 5.0],
    seed=42UL,
    target_value=1.0e-6,
    max_evaluations=5000,
  )
  let b = @nlopt4m.crs2_lm(
    objective,
    [4.0, 4.0],
    [-5.0, -5.0],
    [5.0, 5.0],
    seed=42UL,
    target_value=1.0e-6,
    max_evaluations=5000,
  )
  assert_true(a.termination is TargetReached)
  assert_true(a.value <= 1.0e-6)
  assert_eq(a.x, b.x)
  assert_eq(a.evaluations, b.evaluations)
  assert_eq(a.generations, b.generations)
}

///|
test "CRS2-LM keeps the best from a partial initialization" {
  let points : Array[Array[Double]] = []
  let result = @nlopt4m.crs2_lm(
    x => {
      points.push(x.to_owned())
      x[0] * x[0]
    },
    [0.0],
    [-1.0],
    [1.0],
    population_size=5,
    max_evaluations=2,
  )
  assert_true(result.termination is MaxEvaluations)
  assert_eq(result.evaluations, 2)
  assert_eq(result.generations, 0)
  assert_eq(points[0], [0.0])
  assert_eq(result.x, [0.0])
  assert_eq(result.value, 0.0)
}

///|
test "CRS2-LM tries local mutation after a failed reflection" {
  let points : Array[Array[Double]] = []
  let result = @nlopt4m.crs2_lm(
    x => {
      points.push(x.to_owned())
      match points.length() {
        1 => 0.0
        2 => 1.0
        3 => 2.0
        _ => -1.0
      }
    },
    [0.5],
    [0.0],
    [1.0],
    population_size=2,
    max_evaluations=4,
  )
  assert_true(result.termination is MaxEvaluations)
  assert_eq(result.evaluations, 4)
  assert_eq(result.generations, 1)
  assert_eq(result.value, -1.0)
  assert_eq(result.x, points[3])
  assert_true(points[3][0] >= 0.0 && points[3][0] <= 1.0)
}

///|
test "CRS2-LM handles fixed and extreme bounds and validates population size" {
  let fixed = @nlopt4m.crs2_lm(_ => 1.0, [1.0], [1.0], [1.0], population_size=2)
  assert_true(fixed.termination is Stagnated)
  let no_generations = @nlopt4m.crs2_lm(
    _ => 1.0,
    [1.0],
    [1.0],
    [1.0],
    population_size=2,
    max_generations=0,
  )
  assert_true(no_generations.termination is MaxIterations)
  let extreme = @nlopt4m.crs2_lm(
    x => {
      assert_true(x[0].is_finite() && x[0] >= -8.0e307 && x[0] <= 8.0e307)
      1.0
    },
    [0.0],
    [-8.0e307],
    [8.0e307],
    population_size=2,
    max_evaluations=30,
  )
  assert_true(extreme.termination is MaxEvaluations)
  assert_eq(extreme.evaluations, 30)
  let calls = Ref(0)
  try
    @nlopt4m.crs2_lm(
      _ => {
        calls.val += 1
        0.0
      },
      [0.0, 0.0],
      [-1.0, -1.0],
      [1.0, 1.0],
      population_size=2,
    )
  catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected invalid population")
  }
  assert_eq(calls.val, 0)
}

///|
test "CRS2-LM observer can stop during initialization" {
  let result = @nlopt4m.crs2_lm(x => x[0] * x[0], [0.5], [-1.0], [1.0], observer=_ => {
    Stop
  })
  assert_true(result.termination is Cancelled)
  assert_eq(result.evaluations, 1)
  assert_eq(result.x, [0.5])
}
