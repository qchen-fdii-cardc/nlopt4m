///|
test "BOBYQA interpolation update matches pinned C" {
  let bmat = [
    [0.2, -0.1, 0.3, 0.5, 0.7, 0.4, -0.2],
    [-0.4, 0.9, 0.8, -0.6, 0.1, -0.2, 0.6],
  ]
  let zmat = [[0.5, -0.7, 0.3, 0.1, 0.9], [0.4, 0.6, -0.8, 0.2, -0.5]]
  let vlag = [0.3, 0.4, 0.9, -0.1, 0.5, 0.7, -0.6]
  let result = @nlopt_bobyqa.interpolation_update(bmat, zmat, vlag, 0.3, 1.5, 2)
  let expected_bmat = [
    [
      0.32979999999999998, 0.2954666666666666, -0.066466666666666674, 0.54633333333333334,
      0.45873333333333338, 0.36846666666666661, -0.68040000000000012,
    ],
    [
      -0.66560000000000008, 0.45319999999999994, 1.0232000000000001, -0.54879999999999995,
      -0.15200000000000002, -0.68040000000000012, 1.2232000000000003,
    ],
  ]
  let expected_zmat = [
    [
      -0.3554969510302175, -0.87249654916824881, 0.69761498454854509, -0.04204802646593972,
      0.22744159770212835,
    ],
    [
      0.60861396541987889, -0.44475635934529612, 0.0, 0.16385760607458277, 0.66713453901794417,
    ],
  ]
  for j in 0..<2 {
    for i in 0..<7 {
      assert_true((result.bmat[j][i] - expected_bmat[j][i]).abs() < 1.0e-12)
    }
    for i in 0..<5 {
      assert_true((result.zmat[j][i] - expected_zmat[j][i]).abs() < 1.0e-12)
    }
  }
  assert_true((result.vlag[2] - -0.1).abs() < 1.0e-12)
  assert_eq(bmat[0][0], 0.2)
  assert_eq(zmat[1][2], -0.8)
  assert_eq(vlag[2], 0.9)
}

///|
test "BOBYQA interpolation update rejects zero denominator" {
  try
    @nlopt_bobyqa.interpolation_update(
      [[0.0, 0.0, 0.0, 0.0]],
      [[1.0, 2.0, 3.0]],
      [1.0, 0.0, 0.0, 0.0],
      1.0,
      0.0,
      0,
    )
  catch {
    @common.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected invalid denominator")
  }
}

///|
test "BOBYQA interpolation update reports rotation overflow" {
  try
    @nlopt_bobyqa.interpolation_update(
      [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]],
      [[1.0e200, 0.0, 0.0, 0.0, 0.0], [1.0e200, 0.0, 0.0, 0.0, 0.0]],
      [1.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
      1.0,
      1.0,
      0,
    )
  catch {
    @common.OptimizeError::NumericalFailure(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected rotation overflow")
  }
}
