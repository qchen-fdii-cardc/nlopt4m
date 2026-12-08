///|
test "NLopt DIRECT matches pinned two-dimensional trial sequence" {
  let expected : Array[Array[Double]] = [
    [0.5, 0.5],
    [0.16666666666666669, 0.5],
    [0.83333333333333326, 0.5],
    [0.5, 0.16666666666666669],
    [0.5, 0.83333333333333326],
    [0.16666666666666669, 0.16666666666666669],
    [0.16666666666666669, 0.83333333333333326],
    [0.05555555555555558, 0.83333333333333326],
    [0.27777777777777779, 0.83333333333333326],
    [0.16666666666666669, 0.7222222222222221],
    [0.16666666666666669, 0.94444444444444442],
    [0.83333333333333326, 0.16666666666666669],
    [0.83333333333333326, 0.83333333333333326],
    [0.05555555555555558, 0.7222222222222221],
    [0.27777777777777779, 0.7222222222222221],
    [0.05555555555555558, 0.5],
    [0.27777777777777779, 0.5],
    [0.16666666666666669, 0.3888888888888889],
    [0.16666666666666669, 0.61111111111111116],
    [0.12962962962962965, 0.7222222222222221],
    [0.20370370370370372, 0.7222222222222221],
    [0.16666666666666669, 0.68518518518518512],
    [0.16666666666666669, 0.75925925925925908],
    [0.05555555555555558, 0.61111111111111116],
    [0.27777777777777779, 0.61111111111111116],
    [0.3888888888888889, 0.83333333333333326],
    [0.61111111111111116, 0.83333333333333326],
    [0.5, 0.7222222222222221],
    [0.5, 0.94444444444444442],
    [0.20370370370370372, 0.68518518518518512],
    [0.20370370370370372, 0.75925925925925908],
    [0.24074074074074076, 0.7222222222222221],
    [0.31481481481481483, 0.7222222222222221],
    [0.27777777777777779, 0.68518518518518512],
    [0.27777777777777779, 0.75925925925925908],
    [0.3888888888888889, 0.7222222222222221],
    [0.3888888888888889, 0.94444444444444442],
    [0.3888888888888889, 0.5],
    [0.61111111111111116, 0.5],
    [0.5, 0.3888888888888889],
  ]
  let calls = Ref(0)
  let result = @nlopt4m.nlopt_gn_direct(
    x => {
      let index = calls.val
      calls.val += 1
      for i in 0..<2 {
        assert_true((x[i] - expected[index][i]).abs() < 1.0e-12)
      }

      let a = x[0] - 0.2
      let b = x[1] - 0.7
      a * a + 3.0 * b * b
    },
    [0.0, 0.0],
    [1.0, 1.0],
    max_evaluations=expected.length(),
  )
  assert_true(result.termination is EvaluationLimit)
  assert_eq(result.evaluations, expected.length())
  assert_eq(calls.val, expected.length())
  assert_true((result.value - 0.00067215363511660003).abs() < 1.0e-12)
}

///|
test "NLopt DIRECT matches pinned equal-value rectangle selection" {
  let expected : Array[Array[Double]] = [
    [0.5, 0.5],
    [0.16666666666666669, 0.5],
    [0.83333333333333326, 0.5],
    [0.5, 0.16666666666666669],
    [0.5, 0.83333333333333326],
    [0.3888888888888889, 0.5],
    [0.61111111111111116, 0.5],
    [0.5, 0.3888888888888889],
    [0.5, 0.61111111111111116],
    [0.3888888888888889, 0.16666666666666669],
    [0.61111111111111116, 0.16666666666666669],
    [0.5, 0.05555555555555558],
    [0.5, 0.27777777777777779],
    [0.3888888888888889, 0.83333333333333326],
    [0.61111111111111116, 0.83333333333333326],
    [0.5, 0.7222222222222221],
    [0.5, 0.94444444444444442],
    [0.16666666666666669, 0.16666666666666669],
    [0.16666666666666669, 0.83333333333333326],
    [0.83333333333333326, 0.16666666666666669],
    [0.83333333333333326, 0.83333333333333326],
    [0.46296296296296297, 0.5],
    [0.53703703703703698, 0.5],
    [0.5, 0.46296296296296297],
    [0.5, 0.53703703703703698],
  ]
  let calls = Ref(0)
  let result = @nlopt4m.nlopt_gn_direct(
    x => {
      let index = calls.val
      calls.val += 1
      for i in 0..<2 {
        assert_true((x[i] - expected[index][i]).abs() < 1.0e-12)
      }
      1.0
    },
    [0.0, 0.0],
    [1.0, 1.0],
    max_evaluations=expected.length(),
  )
  assert_true(result.termination is EvaluationLimit)
  assert_eq(result.evaluations, expected.length())
  assert_eq(result.x, [0.5, 0.5])
}

///|
test "NLopt DIRECT matches initial budget and strict target stopping" {
  let objective : (ArrayView[Double]) -> Double raise = _ => 0.0
  let budget = @nlopt4m.nlopt_gn_direct(
    objective,
    [0.0, 0.0],
    [1.0, 1.0],
    max_evaluations=1,
  )
  assert_true(budget.termination is EvaluationLimit)
  assert_eq(budget.evaluations, 2)
  let target = @nlopt4m.nlopt_gn_direct(
    objective,
    [0.0, 0.0],
    [1.0, 1.0],
    max_evaluations=10,
    target_value=1.0,
  )
  assert_true(target.termination is StopValue)
  assert_eq(target.evaluations, 2)
  let equal = @nlopt4m.nlopt_gn_direct(
    objective,
    [0.0],
    [1.0],
    max_evaluations=3,
    target_value=0.0,
  )
  assert_true(equal.termination is EvaluationLimit)
  let iterations = @nlopt4m.nlopt_gn_direct(
    objective,
    [0.0],
    [1.0],
    max_iterations=0,
  )
  assert_true(iterations.termination is IterationLimit)
  assert_eq(iterations.evaluations, 1)
}

///|
test "NLopt DIRECT handles fixed coordinates and callback errors" {
  let fixed = @nlopt4m.nlopt_gn_direct(x => x[0], [3.0], [3.0])
  assert_true(fixed.termination is FixedDomain)
  assert_eq(fixed.evaluations, 1)
  assert_eq(fixed.x, [3.0])
  let result = @nlopt4m.nlopt_gn_direct(
    x => {
      assert_eq(x[0], 3.0)
      x[1] * x[1]
    },
    [3.0, -2.0],
    [3.0, 2.0],
    max_evaluations=3,
  )
  assert_true(result.termination is EvaluationLimit)
  assert_eq(result.evaluations, 3)
  assert_eq(result.x, [3.0, 0.0])
  try
    @nlopt4m.nlopt_gn_direct(_ => 0.0, [0.0], [1.0], magic_epsilon=-1.0)
  catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected invalid magic epsilon")
  }
  try
    @nlopt4m.nlopt_gn_direct(
      _ => raise @nlopt4m.OptimizeError::InvalidEvaluation("callback failed"),
      [0.0],
      [1.0],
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
test "NLopt DIRECT matches pinned three-dimensional scaled box" {
  let initial : Array[Array[Double]] = [
    [0.0, 0.5, 1.0],
    [-4.0 / 3.0, 0.5, 1.0],
    [4.0 / 3.0, 0.5, 1.0],
    [0.0, 1.0 / 6.0, 1.0],
    [0.0, 5.0 / 6.0, 1.0],
    [0.0, 0.5, -1.0 / 3.0],
    [0.0, 0.5, 7.0 / 3.0],
    [-4.0 / 3.0, 5.0 / 6.0, 1.0],
    [4.0 / 3.0, 5.0 / 6.0, 1.0],
    [0.0, 5.0 / 6.0, -1.0 / 3.0],
    [0.0, 5.0 / 6.0, 7.0 / 3.0],
    [-4.0 / 3.0, 1.0 / 6.0, 1.0],
    [4.0 / 3.0, 1.0 / 6.0, 1.0],
  ]
  let calls = Ref(0)
  let result = @nlopt4m.nlopt_gn_direct(
    x => {
      calls.val += 1
      let expected = if calls.val <= initial.length() {
        Some(initial[calls.val - 1])
      } else {
        match calls.val {
          30 => Some([0.0, 1.0 / 6.0, -1.0 / 3.0])
          50 => Some([-4.0 / 9.0, 5.0 / 6.0, 1.0 / 9.0])
          90 => Some([-4.0 / 9.0, 1.0 / 6.0, -1.0 / 3.0])
          _ => None
        }
      }
      if expected is Some(point) {
        for i in 0..<3 {
          assert_true((x[i] - point[i]).abs() < 1.0e-12)
        }
      }
      let a = x[0] - 0.1
      let b = x[1] - 0.7
      let c = x[2] - 0.35
      a * a + 3.0 * b * b + 2.0 * c * c
    },
    [-2.0, 0.0, -1.0],
    [2.0, 1.0, 3.0],
    max_evaluations=90,
  )
  assert_true(result.termination is EvaluationLimit)
  assert_eq(result.evaluations, 90)
  assert_true((result.value - 0.0031054717268708845).abs() < 1.0e-12)
}

///|
test "NLopt DIRECT matches pinned nonzero magic epsilon" {
  let result = @nlopt4m.nlopt_gn_direct(
    x => {
      let a = x[0] - 0.2
      let b = x[1] - 0.7
      a * a + 3.0 * b * b + 1.0
    },
    [0.0, 0.0],
    [1.0, 1.0],
    magic_epsilon=0.1,
    max_evaluations=80,
  )
  assert_true(result.termination is EvaluationLimit)
  assert_eq(result.evaluations, 80)
  assert_true((result.x[0] - 0.20370370370370372).abs() < 1.0e-12)
  assert_true((result.x[1] - 0.7222222222222221).abs() < 1.0e-12)
  assert_true((result.value - 1.0014951989026064).abs() < 1.0e-12)
}
