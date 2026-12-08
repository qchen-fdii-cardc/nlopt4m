///|
test "NLopt PRAXIS first parabolic line matches pinned C trials" {
  let trials : Array[Double] = []
  let result = @nlopt_praxis.line_search(
    step => {
      trials.push(step)
      (1.0 + step) * (1.0 + step) + 1.0
    },
    {
      value: 2.0,
      curvature: 0.0,
      step: 0.0,
      step_value: 2.0,
      step_value_known: false,
      point_norm: 2.0.sqrt(),
      minimum_curvature: 2.2204460492503131e-16 * 2.2204460492503131e-16,
      previous_step: 1.0,
      tolerance: 2.2204460492503131e-16 * 2.2204460492503131e-16,
      maximum_step: 1.0,
      retries: 2,
    },
  )
  assert_eq(trials.length(), 3)
  assert_true((1.0 + trials[0] - 1.0001726334915007).abs() < 1.0e-15)
  assert_true((1.0 + trials[1] - 0.99982736650849935).abs() < 1.0e-15)
  assert_true((1.0 + trials[2]).abs() < 1.0e-15)
  assert_eq(result.step, -1.0)
  assert_eq(result.value, 1.0)
  assert_true((result.curvature - 1.0).abs() < 1.0e-8)
}

///|
test "NLopt PRAXIS retries a non-improving predicted line step" {
  let trials : Array[Double] = []
  let result = @nlopt_praxis.line_search(
    step => {
      trials.push(1.0 + step)
      if 1.0 + step == 1.0 {
        0.0
      } else if step > 0.0 {
        0.1
      } else {
        2.0
      }
    },
    {
      value: 0.0,
      curvature: 0.0,
      step: 0.0,
      step_value: 0.0,
      step_value_known: false,
      point_norm: 2.0.sqrt(),
      minimum_curvature: 2.2204460492503131e-16 * 2.2204460492503131e-16,
      previous_step: 1.0,
      tolerance: 2.2204460492503131e-16 * 2.2204460492503131e-16,
      maximum_step: 1.0,
      retries: 2,
    },
  )
  let expected = [
    1.0001451817853169, 0.99985481821468325, 1.00006567747431, 0.99985481821468325,
  ]
  assert_true(trials.length() >= expected.length())
  for i, point in expected {
    if (trials[i] - point).abs() >= 1.0e-15 {
      fail("trial \{i}: \{trials[i]}, expected \{point}")
    }
  }
  assert_eq(result.value, 0.0)
  assert_eq(result.step, 0.0)
}
