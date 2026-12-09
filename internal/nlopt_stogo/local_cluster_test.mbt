///|
test "StoGO clustering before and during local search matches C++" {
  let domain : @nlopt_stogo.Box = {
    lower: [-2.0, -2.0],
    upper: [2.0, 2.0],
    trials: [],
  }
  for initial in [true, false] {
    let old = if initial { [0.05, 0.0] } else { [0.5, -0.3] }
    let box : @nlopt_stogo.Box = {
      ..domain,
      trials: [{ x: old, value: 7.0, }],
    }
    let result = @nlopt_stogo.local_search(
      x => {
        let a = x[0] - 0.5
        let b = x[1] + 0.3
        (a * a + b * b, [2.0 * a, 2.0 * b])
      },
      box,
      domain,
      { x: [0.0, 0.0], value: 1.7976931348623157e308, },
      0.0,
      remaining_evaluations=100,
    )
    assert_true(result.status is Old)
    assert_eq(result.evaluations, if initial { 0 } else { 3 })
    assert_eq(result.trial.value, 7.0)
    assert_eq(result.trial.x, if initial { [0.0, 0.0] } else { old })
  }
}
