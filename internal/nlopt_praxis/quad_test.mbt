///|
test "NLopt PRAXIS skips a curve when consecutive points coincide" {
  let state : @nlopt_praxis.QuadState = {
    x: [1.0, 0.5],
    q0: [-1.0, 0.2],
    q1: [1.0, 0.5],
    value: 0.34,
    q1_value: 0.34,
    previous_distance: 1.0,
    line_searches: 12,
  }
  @nlopt_praxis.quad(
    state,
    _ => fail("no curve should be evaluated"),
    1.0,
    1.0,
    1.0e-8,
    1.0,
  )
  assert_eq(state.x, [1.0, 0.5])
  assert_eq(state.q0, [1.0, 0.5])
  assert_eq(state.previous_distance, 0.0)
  assert_eq(state.line_searches, 12)
}

///|
test "NLopt PRAXIS curved extrapolation matches pinned C trials" {
  for (lines, previous_distance) in [(11, 1.0), (12, 0.0), (12, 1.0)] {
    let state : @nlopt_praxis.QuadState = {
      x: [1.0, 0.5],
      q0: [-1.0, 0.2],
      q1: [0.0, 1.0],
      value: 0.34,
      q1_value: 0.29,
      previous_distance,
      line_searches: lines,
    }

    let trials : Array[Array[Double]] = []
    @nlopt_praxis.quad(
      state,
      point => {
        trials.push(point.to_owned())
        (point[0] - 0.5) * (point[0] - 0.5) +
        (point[1] - 0.8) * (point[1] - 0.8)
      },
      1.0,
      1.0,
      1.0e-8,
      1.0,
    )
    assert_eq(state.q0, [0.0, 1.0])
    assert_eq(state.q1, [1.0, 0.5])
    assert_true((state.previous_distance - 1.1180339887498949).abs() < 1.0e-15)
    assert_eq(state.q1_value, 0.34)
    if lines < 12 || previous_distance == 0.0 {
      assert_eq(trials.length(), 0)
      assert_eq(state.x, [1.0, 0.5])
      assert_eq(state.value, 0.34)
      assert_eq(state.line_searches, lines)
    } else {
      assert_eq(trials.length(), 2)
      let expected = [
        [-1.1246117974981074, 0.027864045000420563],
        [0.49886773188115885, 0.94215761625717154],
      ]
      for i in 0..<2 {
        for j in 0..<2 {
          assert_true((trials[i][j] - expected[i][j]).abs() < 1.0e-14)
        }
      }

      assert_true((state.value - 0.020210069891014173).abs() < 1.0e-14)
      assert_true((state.x[0] - expected[1][0]).abs() < 1.0e-14)
      assert_true((state.x[1] - expected[1][1]).abs() < 1.0e-14)
      assert_eq(state.line_searches, 13)
    }
  }
}
