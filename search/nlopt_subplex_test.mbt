///|
test "NLopt Subplex matches pinned Rosenbrock trial sequence" {
  let expected : Array[Array[Double]] = [
    [-1.2, 1.0],
    [-0.7, 1.0],
    [-1.2, 1.25],
    [-1.7, 1.25],
    [-0.95, 1.0625],
    [-0.95, 1.3125],
    [-1.0125, 1.234375],
    [-0.7625, 1.046875],
    [-1.090625, 1.19921875],
    [-1.090625, 1.26171875],
    [-0.965625, 1.19921875],
    [-1.215625, 1.26171875],
    [-1.153125, 1.24609375],
    [-1.028125, 1.21484375],
    [-1.121875, 1.23828125],
    [-1.121875, 1.17578125],
    [-1.0984375, 1.240234375],
    [-1.0671875, 1.201171875],
    [-1.108203125, 1.22900390625],
    [-1.100390625, 1.18798828125],
    [-1.09990234375, 1.2010498046875],
    [-1.08232421875, 1.1712646484375],
    [-1.069384765625, 1.14239501953125],
    [-1.060107421875, 1.14056396484375],
    [-1.0402099609375, 1.110321044921875],
    [-1.0189697265625, 1.053497314453125],
    [-0.98314208984375, 0.9806365966796875],
    [-0.95396728515625, 0.9485626220703125],
    [-0.8968994140625, 0.818878173828125],
    [-0.825244140625, 0.67315673828125],
  ]
  let calls = Ref(0)
  let result = @nlopt4m.nlopt_ln_sbplx(
    x => {
      let index = calls.val
      calls.val += 1
      for i in 0..<2 {
        assert_true((x[i] - expected[index][i]).abs() < 1.0e-12)
      }
      let a = 1.0 - x[0]
      let b = x[1] - x[0] * x[0]
      a * a + 100.0 * b * b
    },
    [-1.2, 1.0],
    [@double.neg_infinity, @double.neg_infinity],
    [@double.infinity, @double.infinity],
    [0.5, 0.25],
    max_evaluations=expected.length(),
  )
  assert_true(result.termination is EvaluationLimit)
  assert_eq(result.evaluations, expected.length())
  assert_eq(calls.val, expected.length())
  assert_true((result.value - 3.3377116783991281).abs() < 1.0e-12)
}

///|
test "NLopt Subplex matches pinned six-dimensional subspace transitions" {
  let calls = Ref(0)
  let result = @nlopt4m.nlopt_subplex(
    x => {
      calls.val += 1
      if calls.val <= 14 {
        assert_eq(x[2], 0.0)
        assert_eq(x[3], 0.0)
        assert_eq(x[4], 0.0)
        assert_eq(x[5], 0.0)
      } else if calls.val <= 33 {
        assert_true((x[0] - 0.15).abs() < 1.0e-12)
        assert_true((x[1] - 0.3).abs() < 1.0e-12)
        assert_eq(x[4], 0.0)
        assert_eq(x[5], 0.0)
      } else {
        assert_true((x[2] - 0.4625).abs() < 1.0e-12)
        assert_true((x[3] - 0.575).abs() < 1.0e-12)
      }
      let mut value = 0.0
      for i in 0..<6 {
        let d = x[i] - (i + 1).to_double() / 7.0
        value += d * d
      }
      value
    },
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [
      @double.neg_infinity, @double.neg_infinity, @double.neg_infinity, @double.neg_infinity,
      @double.neg_infinity, @double.neg_infinity,
    ],
    [
      @double.infinity, @double.infinity, @double.infinity, @double.infinity, @double.infinity,
      @double.infinity,
    ],
    [0.2, 0.2, 0.2, 0.2, 0.2, 0.2],
    max_evaluations=35,
  )
  assert_true(result.termination is EvaluationLimit)
  assert_eq(result.evaluations, 35)
  assert_eq(calls.val, 35)
  assert_true((result.value - 0.69774553571428544).abs() < 1.0e-12)
}

///|
test "NLopt Subplex handles strict target, fixed axes and small steps" {
  let fixed = @nlopt4m.nlopt_subplex(
    x => x[0],
    [2.0],
    [2.0],
    [2.0],
    [1.0],
    max_evaluations=1,
    target_value=3.0,
  )
  assert_true(fixed.termination is FixedDomain)
  assert_eq(fixed.evaluations, 1)
  let plateau = @nlopt4m.nlopt_subplex(
    _ => 1.0,
    [0.0],
    [-1.0],
    [1.0],
    [0.1],
    max_evaluations=1,
    target_value=1.0,
  )
  assert_true(plateau.termination is EvaluationLimit)
  let small = @nlopt4m.nlopt_subplex(
    _ => 1.0,
    [1.0e16],
    [@double.neg_infinity],
    [@double.infinity],
    [1.0],
  )
  assert_true(small.termination is ParameterTolerance)
  assert_eq(small.evaluations, 1)
}

///|
test "NLopt Subplex validates inputs and propagates callback errors" {
  try @nlopt4m.nlopt_subplex(_ => 0.0, [0.0], [-1.0], [1.0], [0.0]) catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected invalid step")
  }
  try
    @nlopt4m.nlopt_subplex(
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
test "NLopt Subplex matches pinned function and coordinate tolerances" {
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
    let result = @nlopt4m.nlopt_subplex(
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
    let (evaluations, x, value) = if case == 0 {
      (107, [0.69962540021532438, 0.49036990212752674], 0.09030485982825634)
    } else {
      (156, [0.9513684784471359, 0.90469782161071155], 0.0023813594330184397)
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
test "NLopt Subplex validates coordinate tolerance settings" {
  try
    @nlopt4m.nlopt_subplex(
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
}

///|
test "NLopt Subplex matches pinned weights with fixed coordinates" {
  let result = @nlopt4m.nlopt_ln_sbplx(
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
    step_tolerance={ absolute: 0.0, relative: 0.15, },
    step_weights=[0.0, 1.0, 1.0],
  )
  assert_true(result.termination is ParameterTolerance)
  assert_eq(result.evaluations, 156)
  assert_true((result.x[1] - 0.9513684784471359).abs() < 1.0e-12)
  assert_true((result.x[2] - 0.90469782161071155).abs() < 1.0e-12)
  assert_true((result.value - 0.0023813594330184397).abs() < 1.0e-12)
}
