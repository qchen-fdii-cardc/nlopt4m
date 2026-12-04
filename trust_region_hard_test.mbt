///|
test "spectral hard case works in rotated coordinates" {
  let step = @nlopt4m.trust_region_subproblem(
    [1.0, 2.0],
    [[-1.4, 1.2], [1.2, 0.4]],
    2.0,
  )
  let x = step.step
  assert_true((x[0] * x[0] + x[1] * x[1] - 4.0).abs() < 1.0e-8)
  assert_true(
    (1.0 + (-1.4 + step.multiplier) * x[0] + 1.2 * x[1]).abs() < 1.0e-8,
  )
  assert_true(
    (2.0 + 1.2 * x[0] + (0.4 + step.multiplier) * x[1]).abs() < 1.0e-8,
  )
}
