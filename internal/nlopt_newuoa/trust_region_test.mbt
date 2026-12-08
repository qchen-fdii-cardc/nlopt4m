///|
test "NEWUOA unbounded trust region matches pinned C" {
  let cases : Array[(Double, Int32, Array[Double], Double)] = [
    (
      0.6,
      0,
      [0.21634513081159515, -0.094736545793289204, 0.55156121261857216],
      0.0,
    ),
    (
      3.0,
      0,
      [0.45656351608733775, -0.20945285857167761, 1.221545549551466],
      1.5771342527137144,
    ),
    (
      0.6,
      1,
      [0.1681194069420647, -0.27163659710830529, 0.50788721594549768],
      0.0,
    ),
    (0.6, 2, [0.0, 0.0, 0.0], 0.0),
  ]
  for (radius, mode, expected, curvature) in cases {
    let center = [0.25, -0.5, 0.75]
    let gradient = [-1.0, 2.0, -3.0]
    let hessian = [2.0, 0.5, 4.0, -0.2, 0.3, 1.5]
    if mode == 1 {
      hessian[0] = -2.0
      hessian[2] = -1.0
      hessian[5] = -3.0
    } else if mode == 2 {
      for i in 0..<3 {
        center[i] = 0.0
        gradient[i] = 0.0
      }
    }
    let model : @nlopt_newuoa.QuadraticModel = {
      points: [
        [0.0, 0.4, -0.3, 0.7],
        [0.2, 0.5, 0.0, -0.1],
        [-0.4, 0.1, 0.3, 0.6],
      ],
      center,
      gradient,
      hessian,
      implicit_hessian: [0.2, -0.4, 0.1, 0.3],
    }
    let result = @nlopt_newuoa.unbounded_trust_region(model, radius)
    for i in 0..<3 {
      assert_true((result.step[i] - expected[i]).abs() < 1.0e-12)
    }
    assert_true((result.minimum_curvature - curvature).abs() < 1.0e-12)
  }
}

///|
test "NEWUOA trust region validates radius and arithmetic" {
  let model : @nlopt_newuoa.QuadraticModel = {
    points: [[0.0]],
    center: [0.0],
    gradient: [1.0],
    hessian: [1.0],
    implicit_hessian: [0.0],
  }
  try @nlopt_newuoa.unbounded_trust_region(model, 0.0) catch {
    @common.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected invalid radius")
  }
  try @nlopt_newuoa.unbounded_trust_region(model, 1.0e200) catch {
    @common.OptimizeError::NumericalFailure(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected radius overflow")
  }
}
