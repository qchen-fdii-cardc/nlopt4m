///|
test "original DIRECT initialization matches selected C states" {
  for constrained in [false, true] {
    let calls = Ref(0)
    let state = @nlopt_orig_direct.initialize([-1.0, 0.0], [1.0, 2.0], x => {
      calls.val += 1
      let value = (x[0] - 0.2) * (x[0] - 0.2) + (x[1] - 0.7) * (x[1] - 0.7)
      (value, !constrained || x[0] >= 0.5)
    })
    assert_eq(calls.val, 5)
    assert_true(state.has_feasible)
    assert_eq(state.has_infeasible, constrained)
    assert_eq(state.best, if constrained { 1 } else { 0 })
    assert_true(
      (state.best_value - (if constrained { 0.30777777777777765 } else { 0.13 })).abs() <
      1.0e-12,
    )
    if constrained {
      assert_eq(state.maximum_value, 1.0 / 0.0)
      assert_eq(state.points.map(p => p.flag), [1, 0, 2, 2, 2])
      assert_eq(state.points[1].rectangle.depth, [1, 0])
      assert_eq(state.points[3].rectangle.depth, [1, 1])
    } else {
      assert_true((state.maximum_value - 0.97444444444444422).abs() < 1.0e-12)
      assert_eq(state.points.map(p => p.flag), [0, 0, 0, 0, 0])
      assert_eq(state.points[1].rectangle.depth, [1, 1])
      assert_eq(state.points[3].rectangle.depth, [0, 1])
    }
  }
}

///|
test "original DIRECT initialization retains all infeasible points" {
  let state = @nlopt_orig_direct.initialize([-1.0], [1.0], _ => (0.0, false))
  assert_false(state.has_feasible)
  assert_true(state.has_infeasible)
  assert_eq(state.best_value, 1.0 / 0.0)
  assert_eq(state.points.map(p => p.flag), [1, 2, 2])
}
