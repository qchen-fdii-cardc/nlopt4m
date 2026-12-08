///|
test "BOBYQA Lagrange terms match actual pinned C iterations" {
  let points = [
    [0.0, -0.5, 0.0, 0.5, 0.0, -0.5],
    [0.0, 0.0, 0.5, 0.0, -0.5, 0.5],
  ]
  let bmat = [
    [0.0, -1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0],
  ]
  let zmat = [
    [-5.6568542494923806, 2.8284271247461903, 0.0, 2.8284271247461903, 0.0, 0.0],
    [-5.6568542494923806, 0.0, 2.8284271247461903, 0.0, 2.8284271247461903, 0.0],
    [4.0, -4.0, -4.0, 0.0, 0.0, 4.0],
  ]
  let model : @nlopt_bobyqa.LagrangeModel = {
    points,
    point: [-0.5, 0.5],
    bmat,
    zmat,
    best: 5,
  }
  let result = @nlopt_bobyqa.lagrange_values(model, [
    -0.071428571428571286, 0.042857142857142816,
  ])
  let expected_weights = [
    -0.24408163265306088, -0.016326530612244899, -0.10857142857142826, 0.081632653061224331,
    0.046530612244897906, 1.2408163265306118, 0.0, 0.0,
  ]
  let expected_products = [
    0.0, 0.035714285714285643, 0.021428571428571408, -0.035714285714285643, -0.021428571428571408,
    0.057142857142857051,
  ]
  for i in 0..<expected_weights.length() {
    assert_true((result.weights[i] - expected_weights[i]).abs() < 1.0e-12)
  }
  for i in 0..<expected_products.length() {
    assert_true(
      (result.point_products[i] - expected_products[i]).abs() < 1.0e-12,
    )
  }
  assert_true((result.beta - 1.7347234759768071e-18).abs() < 1.0e-14)
  assert_true((result.squared_length - 0.0069387755102040573).abs() < 1.0e-14)
  let replacement = @nlopt_bobyqa.replacement_candidate(
    model,
    result,
    model.point,
    0.25,
    exclude_best=true,
  )
  assert_true(replacement.index is Some(0))
  guard replacement.denominator is Some(denominator) else {
    fail("expected replacement denominator")
  }
  assert_true((denominator - 0.059575843398583891).abs() < 1.0e-12)
  assert_true(
    (replacement.scaled_denominator - 3.8128539775093691).abs() < 1.0e-12,
  )
  assert_true((replacement.largest_weight - 3.8128539775093602).abs() < 1.0e-12)
  assert_false(replacement.unstable)
  let improved = @nlopt_bobyqa.replacement_candidate(
    model,
    result,
    [-0.57142857142857129, 0.54285714285714282],
    0.1665986255670083,
    exclude_best=false,
  )
  assert_true(improved.index is Some(0))
  guard improved.denominator is Some(improved_denominator) else {
    fail("expected improved replacement denominator")
  }
  assert_true((improved_denominator - 0.059575843398583891).abs() < 1.0e-12)
  assert_true(
    (improved.scaled_denominator - 29.845693775805813).abs() < 1.0e-11,
  )
  assert_true((improved.largest_weight - 29.845693775805746).abs() < 1.0e-11)
  assert_false(improved.unstable)
  let updated_points = [
    [-0.57142857142857129, -0.5, 0.0, 0.5, 0.0, -0.5],
    [0.54285714285714282, 0.0, 0.5, 0.0, -0.5, 0.5],
  ]
  let updated_zmat = [
    [
      36.644592273407937, 4.1759878215246875, 7.5562644965410808, -1.2025409056253018,
      0.083759068053503638, -47.258062753901903,
    ],
    [
      0.0, 2.0000000000000004, -2.0000000000000004, 2.0000000000000004, -2.0000000000000004,
      0.0,
    ],
    [
      0.0, -2.6832815729997477, -2.6832815729997477, 0.89442719099991586, 0.89442719099991586,
      3.5777087639996634,
    ],
  ]
  let next : @nlopt_bobyqa.LagrangeModel = {
    points: updated_points,
    point: [-0.57142857142857129, 0.54285714285714282],
    bmat,
    zmat: updated_zmat,
    best: 0,
  }
  let next_result = @nlopt_bobyqa.lagrange_values(next, [
    -0.024026732598247058, 0.043848786991800948,
  ])
  let next_weights = [
    1.6295156386860268, -0.066234952157859697, 0.054643835530237855, -0.019342950630172238,
    0.02591940606018758, -0.62450097748842037, 0.0, 0.0,
  ]
  let next_products = [
    0.037533188708833112, 0.012013366299123529, 0.021924393495900474, -0.012013366299123529,
    -0.021924393495900474, 0.033937759795024003,
  ]
  for i in 0..<next_weights.length() {
    assert_true((next_result.weights[i] - next_weights[i]).abs() < 1.0e-12)
  }
  for i in 0..<next_products.length() {
    assert_true(
      (next_result.point_products[i] - next_products[i]).abs() < 1.0e-12,
    )
  }
  assert_true((next_result.beta + 1.0408340855860843e-17).abs() < 1.0e-14)
  assert_true((next_result.squared_length - 0.0025).abs() < 1.0e-14)
}
