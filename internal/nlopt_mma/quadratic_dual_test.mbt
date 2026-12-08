///|
test "NLopt CCSAQ quadratic dual matches pinned C" {
  let expected = [
    [
      -3.1748000000000007, -0.0058823529411764497, 0.64352941176470591, -0.28411764705882359,
      0.041647058823529343, 3.0168235294117651, 0.085882352941176465, -0.041647058823529343,
    ],
    [
      -3.1770588235294124, -0.0058823529411764497, 0.69999999999999996, -0.29463667820069206,
      -0.024567474048442894, 2.9929065743944641, 0.084775086505190306, 0.024567474048442894,
    ],
    [
      -27.653982443820226, -0.086165730337078639, 0.30359550561797749, -0.24462657709727309,
      0.18383954243466732, 3.1913247340929178, 0.21834294320477213, -0.18383954243466732,
    ],
    [
      6.6294588235294114, 0.10000000000000001, 0.64352941176470591, -0.32348096885813149,
      0.23821453287197222, -6.7520830449827001, 0.02110726643598616, -0.23821453287197222,
    ],
  ]
  for case in 0..<4 {
    let model : @nlopt_mma.DualModel = {
      point: [0.2, 0.7],
      lower: [if case == 3 { 0.1 } else { -1.0 }, 0.0],
      upper: [1.0, 2.0],
      sigma: [0.5, if case == 1 { 0.0 } else { 1.2 }],
      objective: 3.2,
      objective_gradient: [if case == 3 { 100.0 } else { 1.5 }, -0.4],
      rho: 1.2,
      constraints: [0.4, -0.3],
      constraint_gradients: [[0.8, 0.2], [-1.0, 1.2]],
      constraint_rho: [0.7, 1.4],
    }
    let multipliers = if case == 2 { [100.0, 0.0] } else { [0.6, 0.3] }
    let result = @nlopt_mma.quadratic_dual_evaluate(model, multipliers)
    let actual = [
      result.value,
      result.point[0],
      result.point[1],
      result.gradient[0],
      result.gradient[1],
      result.objective_model,
      result.model_weight,
      result.constraint_models[1],
    ]
    for i in 0..<actual.length() {
      assert_true((actual[i] - expected[case][i]).abs() < 1.0e-12)
    }
    if case == 0 {
      for i in 0..<2 {
        let plus = multipliers.copy()
        let minus = multipliers.copy()
        plus[i] += 1.0e-6
        minus[i] -= 1.0e-6
        let derivative = (
            @nlopt_mma.quadratic_dual_evaluate(model, plus).value -
            @nlopt_mma.quadratic_dual_evaluate(model, minus).value
          ) /
          2.0e-6
        assert_true((derivative - result.gradient[i]).abs() < 1.0e-8)
      }
    }
  }
}
