///|
test "NEWUOA base shift matches pinned C and preserves the quadratic" {
  let model : @nlopt_newuoa.QuadraticModel = {
    points: [[0.0, 0.5, 0.0, -0.5, 0.0], [0.0, 0.0, 0.5, 0.0, -0.5]],
    center: [0.3, -0.2],
    gradient: [-0.46, 0.83],
    hessian: [2.0, 0.0, 4.0],
    implicit_hessian: [0.2, 0.0, -0.3, 0.0, 0.0],
  }
  let bmat = [
    [0.0, 1.0, 0.0, -1.0, 0.0, 0.0, 0.0],
    [0.0, 0.0, 1.0, 0.0, -1.0, 0.0, 0.0],
  ]
  let zmat = [
    [-5.6568542494923806, 2.8284271247461903, 0.0, 2.8284271247461903, 0.0],
    [-5.6568542494923806, 0.0, 2.8284271247461903, 0.0, 2.8284271247461903],
  ]
  for idz in [1, 2] {
    let result = @nlopt_newuoa.shift_base(model, [0.1, -0.2], bmat, zmat, idz)
    let expected_b = if idz == 1 {
      [
        [-2.4, 2.2, 0.0, 0.2, 0.0, -0.04, 0.06],
        [1.6, 0.0, 0.2, 0.0, -1.8, 0.06, -0.09],
      ]
    } else {
      [
        [2.4, -0.2, 0.0, -2.2, 0.0, -0.4, 0.06],
        [1.6, 0.0, 0.2, 0.0, -1.8, 0.06, -0.09],
      ]
    }
    let expected_points = [
      [-0.3, 0.2, -0.3, -0.8, -0.3],
      [0.2, 0.2, 0.7, 0.2, -0.3],
    ]
    let expected_base = [0.4, -0.4]
    for j in 0..<2 {
      assert_true((result.base[j] - expected_base[j]).abs() < 1.0e-12)
      for i in 0..<5 {
        assert_true(
          (result.points[j][i] - expected_points[j][i]).abs() < 1.0e-12,
        )
      }
      for i in 0..<7 {
        assert_true((result.bmat[j][i] - expected_b[j][i]).abs() < 1.0e-12)
      }
    }
    let expected_gradient = [0.14, 0.045]
    let expected_hessian = [2.009, -0.051, 4.064]
    for i in 0..<2 {
      assert_true((result.gradient[i] - expected_gradient[i]).abs() < 1.0e-12)
    }
    for i in 0..<3 {
      assert_true((result.hessian[i] - expected_hessian[i]).abs() < 1.0e-12)
    }
    let shifted : @nlopt_newuoa.QuadraticModel = {
      points: result.points,
      center: [0.0, 0.0],
      gradient: result.gradient,
      hessian: result.hessian,
      implicit_hessian: model.implicit_hessian,
    }
    let old_zero = @nlopt_newuoa.quadratic_model(model, [0.0, 0.0])
    let new_zero = @nlopt_newuoa.quadratic_model(shifted, [0.0, 0.0])
    let old_step = @nlopt_newuoa.quadratic_model(model, [0.17, -0.11])
    let new_step = @nlopt_newuoa.quadratic_model(shifted, [0.17, -0.11])
    assert_true(
      (old_step.value - old_zero.value - (new_step.value - new_zero.value)).abs() <
      1.0e-12,
    )
    for i in 0..<2 {
      assert_true((old_step.gradient[i] - new_step.gradient[i]).abs() < 1.0e-12)
    }
  }
}
