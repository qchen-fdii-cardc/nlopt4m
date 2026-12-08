///|
fn check_nlopt_simplex_trace(
  objective : (ArrayView[Double]) -> Double,
  initial : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  step : ArrayView[Double],
  expected : ArrayView[Array[Double]],
) -> Unit raise {
  let points : Array[Array[Double]] = []
  let result = @nlopt4m.nlopt_nelder_mead(
    x => {
      points.push(x.to_owned())
      objective(x)
    },
    initial,
    lower,
    upper,
    step,
    max_evaluations=expected.length(),
  )
  assert_true(result.termination is MaxEvaluations)
  assert_eq(result.evaluations, expected.length())
  assert_eq(points.length(), expected.length())
  for i in 0..<expected.length() {
    for j in 0..<initial.length() {
      assert_true((points[i][j] - expected[i][j]).abs() < 1.0e-12)
    }
  }
}

///|
test "NLopt simplex matches pinned Rosenbrock trial sequence" {
  check_nlopt_simplex_trace(
    x => {
      let a = 1.0 - x[0]
      let b = x[1] - x[0] * x[0]
      a * a + 100.0 * b * b
    },
    [-1.2, 1.0],
    [@double.neg_infinity, @double.neg_infinity],
    [@double.infinity, @double.infinity],
    [0.5, 0.25],
    [
      [-1.2, 1.0],
      [-0.7, 1.0],
      [-1.2, 1.25],
      [-1.7, 1.25],
      [-0.95, 1.0625],
      [-0.95, 1.3125],
      [-1.0125, 1.234375],
      [-0.7625, 1.046875],
      [-1.090625, 1.19921875],
      [-1.028125, 1.02734375],
      [-1.0359375, 0.923828125],
      [-1.16875, 1.1640625],
      [-1.0046875, 1.087890625],
      [-1.1140625, 1.138671875],
      [-1.03203125, 1.1005859375],
      [-0.96953125, 0.9287109375],
      [-0.908984375, 0.79345703125],
      [-0.905078125, 0.72021484375],
      [-1.00029296875, 1.0054931640625],
      [-0.88115234375, 0.7716064453125],
    ],
  )
}

///|
test "NLopt simplex matches pinned bounded trial sequence" {
  check_nlopt_simplex_trace(
    x => {
      let a = x[0] - 0.8
      let b = x[1] - 0.7
      a * a + b * b
    },
    [0.98, 0.02],
    [0.0, 0.0],
    [1.0, 1.0],
    [0.5, 0.5],
    [
      [0.98, 0.02],
      [0.48, 0.02],
      [0.98, 0.52],
      [1.0, 0.52],
      [1.0, 1.0],
      [0.995, 0.77],
      [0.975, 0.77],
      [0.9625, 0.895],
      [0.99, 1.0],
      [0.9825, 0.645],
      [0.9625, 0.645],
      [0.94625, 0.5825],
      [0.955, 0.77],
      [0.94125, 0.8325],
      [0.9425, 0.645],
    ],
  )
}

///|
test "NLopt simplex matches pinned plateau and shrink sequence" {
  check_nlopt_simplex_trace(
    _ => 1.0,
    [0.0, 0.0],
    [@double.neg_infinity, @double.neg_infinity],
    [@double.infinity, @double.infinity],
    [1.0, 1.0],
    [
      [0.0, 0.0],
      [1.0, 0.0],
      [1.0, 1.0],
      [0.0, -1.0],
      [0.75, 0.5],
      [0.5, 0.0],
      [0.5, 0.5],
      [0.0, -0.5],
      [0.375, 0.25],
      [0.25, 0.0],
      [0.25, 0.25],
      [0.0, -0.25],
      [0.1875, 0.125],
      [0.125, 0.0],
      [0.125, 0.125],
    ],
  )
}

///|
test "NLopt simplex uses a strict target and returns the last tied best" {
  let result = @nlopt4m.nlopt_nelder_mead(
    _ => 1.0,
    [0.0, 0.0],
    [@double.neg_infinity, @double.neg_infinity],
    [@double.infinity, @double.infinity],
    [1.0, 1.0],
    target_value=1.0,
    max_evaluations=3,
  )
  assert_true(result.termination is MaxEvaluations)
  assert_eq(result.x, [1.0, 1.0])
  let target = @nlopt4m.nlopt_nelder_mead(
    _ => 1.0,
    [0.0],
    [-1.0],
    [1.0],
    [0.1],
    target_value=2.0,
    max_evaluations=1,
  )
  assert_true(target.termination is TargetReached)
  assert_eq(target.evaluations, 1)
}

///|
test "NLopt simplex preserves fixed coordinates and copies its steps" {
  let steps = [1.0, 1.0]
  let points : Array[Array[Double]] = []
  let result = @nlopt4m.nlopt_nelder_mead(
    x => {
      points.push(x.to_owned())
      steps[0] = 100.0
      steps[1] = 100.0
      x[1] * x[1]
    },
    [3.0, 0.0],
    [3.0, -5.0],
    [3.0, 5.0],
    steps,
    max_evaluations=2,
  )
  assert_true(result.termination is MaxEvaluations)
  assert_eq(points, [[3.0, 0.0], [3.0, 1.0]])
  let fixed = @nlopt4m.nlopt_nelder_mead(
    x => x[0] * x[0],
    [3.0],
    [3.0],
    [3.0],
    [1.0],
  )
  assert_true(fixed.termination is Stagnated)
  assert_eq(fixed.evaluations, 1)
}

///|
test "NLopt simplex initializes with negative and bound-limited steps" {
  let points : Array[Array[Double]] = []
  ignore(
    @nlopt4m.nlopt_nelder_mead(
      x => {
        points.push(x.to_owned())
        x[0]
      },
      [0.02],
      [0.0],
      [1.0],
      [-0.5],
      max_evaluations=2,
    ),
  )
  assert_eq(points, [[0.02], [0.52]])
}

///|
test "NLopt simplex validates inputs and propagates callback errors" {
  try @nlopt4m.nlopt_nelder_mead(_ => 0.0, [0.0], [-1.0], [1.0], [0.0]) catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected invalid step")
  }
  try
    @nlopt4m.nlopt_nelder_mead(
      _ => raise @nlopt4m.OptimizeError::InvalidEvaluation("callback failed"),
      [0.0],
      [-1.0],
      [1.0],
      [0.1],
    )
  catch {
    @nlopt4m.OptimizeError::InvalidEvaluation(message) =>
      assert_eq(message, "callback failed")
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected callback failure")
  }
}
