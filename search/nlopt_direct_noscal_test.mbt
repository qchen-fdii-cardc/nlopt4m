///|
test "NLopt unscaled DIRECT variants match pinned anisotropic trial sequence" {
  let expected : Array[Array[Double]] = [
    [0.0, 0.0],
    [-6.0, 0.0],
    [6.0, 0.0],
    [-2.0, 0.0],
    [2.0, 0.0],
    [1.3333333333333335, 0.0],
    [2.6666666666666665, 0.0],
    [2.0, -0.66666666666666663],
    [2.0, 0.66666666666666663],
    [4.0, 0.0],
    [8.0, 0.0],
    [1.3333333333333335, 0.66666666666666663],
    [2.6666666666666665, 0.66666666666666663],
    [-8.0, 0.0],
    [-4.0, 0.0],
    [1.1111111111111112, 0.66666666666666663],
    [1.5555555555555558, 0.66666666666666663],
    [1.3333333333333335, 0.44444444444444442],
    [1.3333333333333335, 0.88888888888888884],
    [-0.66666666666666663, 0.0],
    [0.66666666666666663, 0.0],
    [0.0, -0.66666666666666663],
    [0.0, 0.66666666666666663],
    [1.1111111111111112, 0.44444444444444442],
    [1.1111111111111112, 0.88888888888888884],
    [-0.66666666666666663, 0.66666666666666663],
    [0.66666666666666663, 0.66666666666666663],
    [1.0370370370370372, 0.66666666666666663],
    [1.1851851851851851, 0.66666666666666663],
    [1.1111111111111112, 0.59259259259259256],
    [1.1111111111111112, 0.7407407407407407],
    [1.5555555555555558, 0.44444444444444442],
    [1.5555555555555558, 0.88888888888888884],
    [1.3333333333333335, -0.66666666666666663],
    [2.6666666666666665, -0.66666666666666663],
    [1.1851851851851851, 0.59259259259259256],
    [1.1851851851851851, 0.7407407407407407],
    [0.44444444444444442, 0.66666666666666663],
    [0.88888888888888884, 0.66666666666666663],
    [0.66666666666666663, 0.44444444444444442],
  ]
  for variant in 0..<3 {
    let calls = Ref(0)
    let objective : (ArrayView[Double]) -> Double raise = x => {
      let index = calls.val
      calls.val += 1
      for i in 0..<2 {
        assert_true((x[i] - expected[index][i]).abs() < 1.0e-12)
      }
      let a = x[0] - 1.2
      let b = x[1] - 0.7
      a * a + 3.0 * b * b
    }
    let result = if variant == 1 {
      @nlopt4m.nlopt_gn_direct_l_noscal(
        objective,
        [-9.0, -1.0],
        [9.0, 1.0],
        max_evaluations=expected.length(),
      )
    } else if variant == 0 {
      @nlopt4m.nlopt_gn_direct_noscal(
        objective,
        [-9.0, -1.0],
        [9.0, 1.0],
        max_evaluations=expected.length(),
      )
    } else {
      @nlopt4m.nlopt_gn_direct_l_rand_noscal(
        objective,
        [-9.0, -1.0],
        [9.0, 1.0],
        max_evaluations=expected.length(),
      )
    }
    assert_true(result.termination is EvaluationLimit)
    assert_eq(result.evaluations, expected.length())
    assert_eq(calls.val, expected.length())
    assert_true((result.value - 0.0035528120713305888).abs() < 1.0e-12)
  }
}

///|
test "NLopt unscaled DIRECT uses physical coordinates and rejects diameter overflow" {
  let points : Array[Double] = []
  let result = @nlopt4m.nlopt_gn_direct_noscal(
    x => {
      assert_eq(x[0], 3.0)
      points.push(x[1])
      x[1]
    },
    [3.0, 10.0],
    [3.0, 16.0],
    max_evaluations=3,
  )
  assert_true(result.termination is EvaluationLimit)
  assert_eq(points, [13.0, 11.0, 15.0])
  try @nlopt4m.nlopt_gn_direct_noscal(_ => 0.0, [-1.0e100], [1.0e100]) catch {
    @nlopt4m.OptimizeError::NumericalFailure(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected diameter overflow")
  }
}
