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
  let result = @nlopt4m.nlopt_ln_neldermead(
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
  assert_true(result.termination is EvaluationLimit)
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
  assert_true(result.termination is EvaluationLimit)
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
  assert_true(target.termination is StopValue)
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
  assert_true(result.termination is EvaluationLimit)
  assert_eq(points, [[3.0, 0.0], [3.0, 1.0]])
  let fixed = @nlopt4m.nlopt_nelder_mead(
    x => x[0] * x[0],
    [3.0],
    [3.0],
    [3.0],
    [1.0],
    max_evaluations=1,
    target_value=10.0,
  )
  assert_true(fixed.termination is FixedDomain)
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
      _ => 0.0,
      [0.0],
      [-1.0],
      [1.0],
      [0.1],
      step_tolerance={ absolute: 0.1, relative: 0.0, },
      absolute_step_tolerances=[0.1],
    )
  catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected conflicting coordinate tolerances")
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

///|
test "NLopt simplex matches pinned function and coordinate tolerances" {
  for case in 0..<6 {
    let absolute : @nlopt4m.Tolerance = { absolute: 0.1, relative: 0.0, }
    let relative : @nlopt4m.Tolerance = { absolute: 0.0, relative: 0.1, }
    let step_tolerance = match case {
      2 => Some(absolute)
      3 | 5 => Some(relative)
      _ => None
    }
    let value_tolerance = match case {
      0 => Some(absolute)
      1 => Some(relative)
      _ => None
    }
    let absolute_step_tolerances = if case == 4 {
      Some([0.05, 0.1])
    } else {
      None
    }
    let step_weights = if case == 5 { Some([0.0, 1.0]) } else { None }
    let result = @nlopt4m.nlopt_nelder_mead(
      x => {
        let a = 1.0 - x[0]
        let b = x[1] - x[0] * x[0]
        a * a + 100.0 * b * b
      },
      [-1.2, 1.0],
      [@double.neg_infinity, @double.neg_infinity],
      [@double.infinity, @double.infinity],
      [0.5, 0.25],
      step_tolerance?,
      value_tolerance?,
      absolute_step_tolerances?,
      step_weights?,
    )
    let (evaluations, x, value) = match case {
      0 => (46, [-0.42791290283203121, 0.20305442810058594], 2.0787154636034644)
      1 => (13, [-1.028125, 1.02734375], 4.2014837741851805)
      2 => (13, [-1.028125, 1.02734375], 4.2014837741851805)
      3 => (9, [-1.090625, 1.19921875], 4.380230569839478)
      4 =>
        (54, [-0.30008049011230464, 0.065962314605712891], 1.7482227526424186)
      _ => (7, [-0.95, 1.0625], 6.362500000000001)
    }
    if case < 2 {
      assert_true(result.termination is FunctionTolerance)
    } else {
      assert_true(result.termination is ParameterTolerance)
    }
    assert_eq(result.evaluations, evaluations)
    assert_true((result.x[0] - x[0]).abs() < 1.0e-12)
    assert_true((result.x[1] - x[1]).abs() < 1.0e-12)
    assert_true((result.value - value).abs() < 1.0e-12)
  }
}

///|
test "NLopt simplex relative function tolerance stops on an equal zero plateau" {
  let result = @nlopt4m.nlopt_nelder_mead(
    _ => 0.0,
    [0.0, 0.0],
    [@double.neg_infinity, @double.neg_infinity],
    [@double.infinity, @double.infinity],
    [1.0, 1.0],
    value_tolerance={ absolute: 0.0, relative: 0.1, },
  )
  assert_true(result.termination is FunctionTolerance)
  assert_eq(result.evaluations, 3)
}

///|
test "NLopt simplex matches pinned weights with fixed coordinates" {
  let result = @nlopt4m.nlopt_nelder_mead(
    x => {
      assert_eq(x[0], 3.0)
      let a = 1.0 - x[1]
      let b = x[2] - x[1] * x[1]
      a * a + 100.0 * b * b
    },
    [3.0, -1.2, 1.0],
    [3.0, @double.neg_infinity, @double.neg_infinity],
    [3.0, @double.infinity, @double.infinity],
    [1.0, 0.5, 0.25],
    step_tolerance={ absolute: 0.0, relative: 0.1, },
    step_weights=[0.0, 1.0, 1.0],
  )
  assert_true(result.termination is ParameterTolerance)
  assert_eq(result.evaluations, 7)
}
