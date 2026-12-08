///|
test "NLopt MMA dual model matches pinned C" {
  let expected = [
    [
      -3.2638770165701234, 0.098794567984071407, 0.67223948658757371, -0.34237798300667804,
      0.17539109971342262, 3.1110675566801427, 0.021627938853714036, -0.17539109971342262,
    ],
    [
      -3.0553058089312914, 0.10940061450825181, 0.71672798868298926, 0.0, 0.14509444747137706,
      3.0988341431727044, 0.017070978471447309, -0.14509444747137706,
    ],
    [
      -3.2649874371066203, 0.098794567984071407, 0.7, -0.3476171386982071, 0.14320652510981333,
      3.0993791114206397, 0.02136021011998725, -0.14320652510981333,
    ],
  ]
  for case in 0..<3 {
    let model : @nlopt_mma.DualModel = {
      point: [0.2, 0.7],
      lower: [-1.0, 0.0],
      upper: [1.0, 2.0],
      sigma: [0.5, if case == 2 { 0.0 } else { 1.2 }],
      objective: 3.2,
      objective_gradient: [1.5, -0.4],
      rho: 1.2,
      constraints: [if case == 1 { 0.0 / 0.0 } else { 0.4 }, -0.3],
      constraint_gradients: [[0.8, 0.2], [-1.0, 1.2]],
      constraint_rho: [0.7, 1.4],
    }
    let result = @nlopt_mma.dual_evaluate(model, [0.6, 0.3])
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
      if (actual[i] - expected[case][i]).abs() > 1.0e-12 {
        fail("case \{case}, output \{i}: \{actual[i]}")
      }
    }
    for i in 0..<2 {
      let plus = [0.6, 0.3]
      let minus = [0.6, 0.3]
      plus[i] += 1.0e-6
      minus[i] -= 1.0e-6
      let derivative = (
          @nlopt_mma.dual_evaluate(model, plus).value -
          @nlopt_mma.dual_evaluate(model, minus).value
        ) /
        2.0e-6
      assert_true((derivative - result.gradient[i]).abs() < 1.0e-8)
    }
  }
}

///|
test "NLopt MMA dual rejects invalid multipliers" {
  let model : @nlopt_mma.DualModel = {
    point: [0.0],
    lower: [-1.0],
    upper: [1.0],
    sigma: [1.0],
    objective: 0.0,
    objective_gradient: [1.0],
    rho: 1.0,
    constraints: [0.0],
    constraint_gradients: [[1.0]],
    constraint_rho: [1.0],
  }
  try @nlopt_mma.dual_evaluate(model, [-1.0]) catch {
    @common.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected invalid dual multiplier")
  }
}
