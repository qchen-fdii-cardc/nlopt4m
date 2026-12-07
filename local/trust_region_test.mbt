///|
test "spectral trust-region solves interior and boundary models" {
  let interior = @nlopt4m.trust_region_subproblem(
    [2.0, -4.0],
    [[2.0, 0.0], [0.0, 4.0]],
    3.0,
  )
  assert_true((interior.step[0] + 1.0).abs() < 1.0e-9)
  assert_true((interior.step[1] - 1.0).abs() < 1.0e-9)
  assert_eq(interior.multiplier, 0.0)
  let boundary = @nlopt4m.trust_region_subproblem(
    [2.0, 1.0],
    [[2.0, 1.0], [1.0, 3.0]],
    0.5,
  )
  let x = boundary.step
  assert_true((x[0] * x[0] + x[1] * x[1] - 0.25).abs() < 1.0e-8)
  assert_true(boundary.multiplier > 0.0)
  assert_true((2.0 + (2.0 + boundary.multiplier) * x[0] + x[1]).abs() < 1.0e-8)
  assert_true((1.0 + x[0] + (3.0 + boundary.multiplier) * x[1]).abs() < 1.0e-8)
  assert_true(boundary.value < 0.0)
  let ill_conditioned = @nlopt4m.trust_region_subproblem(
    [1.0, 1.0],
    [[1.0, 0.0], [0.0, 1.0e30]],
    2.0,
  )
  assert_true((ill_conditioned.step[0] + 1.0).abs() < 1.0e-10)
  assert_eq(ill_conditioned.multiplier, 0.0)
}

///|
test "spectral trust-region handles singular and indefinite hard cases" {
  let hard = @nlopt4m.trust_region_subproblem(
    [0.0, 1.0],
    [[-2.0, 0.0], [0.0, 1.0]],
    1.0,
  )
  assert_true((hard.multiplier - 2.0).abs() < 1.0e-10)
  assert_true((hard.step[1] + 1.0 / 3.0).abs() < 1.0e-10)
  assert_true(
    (hard.step[0] * hard.step[0] + hard.step[1] * hard.step[1] - 1.0).abs() <
    1.0e-10,
  )
  assert_true(hard.value < -1.0)
  let zero_gradient = @nlopt4m.trust_region_subproblem(
    [0.0, 0.0],
    [[-2.0, 0.0], [0.0, 1.0]],
    1.0,
  )
  assert_true((zero_gradient.value + 1.0).abs() < 1.0e-10)
  let singular = @nlopt4m.trust_region_subproblem(
    [0.0, 2.0],
    [[0.0, 0.0], [0.0, 2.0]],
    2.0,
  )
  assert_true((singular.step[1] + 1.0).abs() < 1.0e-10)
  assert_eq(singular.multiplier, 0.0)
  let scaled = @nlopt4m.trust_region_subproblem(
    [1.0, 1.0e15],
    [[0.0, 0.0], [0.0, 1.0e30]],
    2.0,
  )
  assert_true((scaled.step[0] + 2.0).abs() < 1.0e-8)
  assert_true(scaled.multiplier > 0.0)
}

///|
test "spectral trust-region handles near-hard case below multiplier precision" {
  let step = @nlopt4m.trust_region_subproblem([1.0e-17], [[-2.0]], 0.1)
  assert_true((step.step[0] + 0.1).abs() < 1.0e-12)
  assert_true(step.value < -0.009)
  let repeated = @nlopt4m.trust_region_subproblem(
    [1.0e-17, 2.0e-17, 0.3],
    [[-2.0, 0.0, 0.0], [0.0, -2.0, 0.0], [0.0, 0.0, 1.0]],
    1.0,
  )
  let x = repeated.step
  assert_true(x[0] < 0.0 && x[1] < 0.0)
  assert_true((x[1] - 2.0 * x[0]).abs() < 1.0e-12)
  assert_true((x[2] + 0.1).abs() < 1.0e-12)
  assert_true((x[0] * x[0] + x[1] * x[1] + x[2] * x[2] - 1.0).abs() < 1.0e-12)
}

///|
test "spectral trust-region rejects invalid inputs" {
  try
    @nlopt4m.trust_region_subproblem([1.0, 2.0], [[1.0, 2.0], [0.0, 1.0]], 1.0)
  catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected nonsymmetric Hessian rejection")
  }
}
