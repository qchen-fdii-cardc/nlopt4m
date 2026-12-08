///|
test "NLopt COBYLA scaled initial simplex matches pinned C" {
  let state = @nlopt_cobyla.initial_simplex(
    [3.9, 4.75, 1.0],
    [0.0, 1.0, 0.0],
    [4.0, 5.0, 1.0],
    [2.0, -1.0, 0.5],
    0.05,
    [0.01, 0.02, 0.03],
  )
  assert_eq(state.scales, [1.0, -0.5, 0.25])
  assert_eq(state.point, [3.9, -9.5, 4.0])
  assert_eq(state.lower, [0.0, -10.0, 0.0])
  assert_eq(state.upper, [4.0, -2.0, 4.0])
  assert_eq(state.diagonal, [-2.0, 2.0, -2.0])
  assert_eq(state.inverse_diagonal, [-0.5, 0.5, -0.5])
  assert_eq(state.initial_radius, 2.0)
  assert_eq(state.final_radius, 0.12)
  let fallback = @nlopt_cobyla.initial_simplex(
    [1.0],
    [0.0],
    [1.0],
    [3.0],
    0.0,
    [0.0],
  )
  assert_eq(fallback.diagonal, [0.5])
  assert_eq(fallback.inverse_diagonal, [2.0])
}

///|
test "NLopt COBYLA simplex repair random stream matches pinned C" {
  let seed = Ref(1U)
  let expected = [
    0.26436568873803262, 0.59199194524250742, 0.16278250056150895, 0.76959427409563086,
    0.97407582325490094,
  ]
  for value in expected {
    let actual = @nlopt_cobyla.simplex_random(seed, 0.01, 1.0)
    assert_true((actual - value).abs() < 1.0e-15)
  }
  assert_eq(seed.val, 4182499122U)
}

///|
test "NLopt COBYLA initialization rejects unrepresentable scaling" {
  try
    @nlopt_cobyla.initial_simplex(
      [0.0, 0.0],
      [-1.0, -1.0],
      [1.0, 1.0],
      [1.0e308, 1.0e-308],
      0.0,
      [0.0, 0.0],
    )
  catch {
    @common.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected unrepresentable scale to be rejected")
  }
}
