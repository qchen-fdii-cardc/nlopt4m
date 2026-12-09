///|
test "StoGO regular starts follow reference stack order" {
  let box : @nlopt_stogo.Box = {
    lower: [-2.0, 0.0],
    upper: [4.0, 2.0],
    trials: [],
  }
  let starts = @nlopt_stogo.regular_samples(box, 5)
  let expected = [[1.0, 1.0], [1.0, 0.4], [1.0, 1.6], [-0.8, 1.0], [2.8, 1.0]]
  assert_eq(starts.length(), expected.length())
  for i in 0..<starts.length() {
    for j in 0..<2 {
      assert_true((starts[i][j] - expected[i][j]).abs() < 1.0e-14)
    }
  }
  assert_eq(@nlopt_stogo.regular_samples(box, 1), [[1.0, 1.0]])
  let short = @nlopt_stogo.regular_samples(box, 2)
  assert_eq(short[0], [1.0, 1.0])
  assert_true((short[1][0] - 2.8).abs() < 1.0e-14)
  assert_eq(short[1][1], 1.0)
  assert_eq(@nlopt_stogo.regular_samples(box, 0), [])
}

///|
test "StoGO random starts reverse the generated stream" {
  let box : @nlopt_stogo.Box = {
    lower: [-2.0, 0.0],
    upper: [4.0, 2.0],
    trials: [],
  }
  let random = @rng.nlopt_mt19937(42UL)
  let starts = @nlopt_stogo.random_samples(box, 4, random)
  assert_true((starts[0][0] - -1.6514983269908032).abs() < 1.0e-14)
  assert_true((starts[0][1] - 1.7323522915498704).abs() < 1.0e-14)
}

///|
test "StoGO box dispersion split and lower bound match C" {
  let box : @nlopt_stogo.Box = {
    lower: [0.0, 0.0],
    upper: [8.0, 6.0],
    trials: [
      { x: [1.0, 2.0], value: 3.0, },
      { x: [7.0, 2.0], value: 1.0, },
      { x: [4.0, 4.0], value: 2.0, },
    ],
  }
  assert_eq(@nlopt_stogo.lower_bound(box, 2.0), -4.0)
  let (left, right) = @nlopt_stogo.split(box)
  assert_eq(left.upper, [4.0, 6.0])
  assert_eq(right.lower, [4.0, 0.0])
  assert_eq(left.trials.map(t => t.value), [3.0, 2.0])
  assert_eq(right.trials.map(t => t.value), [1.0])
}

///|
test "StoGO empty box bisects first longest side" {
  let box : @nlopt_stogo.Box = {
    lower: [0.0, 0.0],
    upper: [4.0, 4.0],
    trials: [],
  }
  let (left, right) = @nlopt_stogo.split(box)
  assert_eq(left.upper, [2.0, 4.0])
  assert_eq(right.lower, [2.0, 0.0])
  assert_eq(@nlopt_stogo.lower_bound(left, 2.0), 1.7976931348623157e308)
  let tied : @nlopt_stogo.Box = {
    ..box,
    trials: [{ x: [2.0, 1.0], value: 4.0, }, { x: [2.0, 1.0], value: 4.0, }],
  }
  let (tied_left, tied_right) = @nlopt_stogo.split(tied)
  assert_eq(tied_left.upper, [2.0, 4.0])
  assert_eq(tied_left.trials.length(), 2)
  assert_eq(tied_right.trials.length(), 0)
}
