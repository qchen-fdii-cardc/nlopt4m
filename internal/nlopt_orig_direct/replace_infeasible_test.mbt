///|
test "original DIRECT replacement matches pinned C state" {
  let inf = 1.0 / 0.0
  let points : Array[@nlopt_orig_direct.InitialPoint] = [
    { rectangle: { center: [0.5, 0.5], depth: [0, 0], }, value: inf, flag: 1, },
    { rectangle: { center: [0.8, 0.5], depth: [1, 1], }, value: 1.0, flag: 0, },
    { rectangle: { center: [0.1, 0.5], depth: [1, 0], }, value: inf, flag: 2, },
    { rectangle: { center: [0.5, 0.9], depth: [0, 1], }, value: inf, flag: 2, },
    { rectangle: { center: [0.9, 0.1], depth: [1, 1], }, value: 2.0, flag: 0, },
  ]
  let groups = [[0, 2, 3], [1, 4]]
  @nlopt_orig_direct.replace_infeasible(points, groups, locally_biased=true)
  let expected = 1.0 + 0.0000009999999974752427
  assert_eq(points.map(p => p.flag), [1, 0, 2, 1, 0])
  assert_eq(points[0].value, expected)
  assert_eq(points[2].value, inf)
  assert_eq(points[3].value, expected)
  assert_eq(groups, [[0, 3, 2], [1, 4]])
}

///|
test "original DIRECT replacement includes boundary and negative values" {
  let inf = 1.0 / 0.0
  let points : Array[@nlopt_orig_direct.InitialPoint] = [
    { rectangle: { center: [0.5], depth: [1], }, value: inf, flag: 2, },
    { rectangle: { center: [0.1], depth: [1], }, value: -3.0, flag: 0, },
    {
      rectangle: { center: [0.5 + 1.0 / 3.0], depth: [1], },
      value: -2.0,
      flag: 0,
    },
    { rectangle: { center: [0.9], depth: [1], }, value: inf, flag: 2, },
  ]
  let groups = [[], [1, 2, 0, 3]]
  @nlopt_orig_direct.replace_infeasible(points, groups, locally_biased=true)
  let expected = -2.0 + 2.0 * 0.0000009999999974752427
  assert_eq(points[0].value, expected)
  assert_eq(points[3].value, expected)
  assert_eq(points.map(p => p.flag), [1, 0, 0, 1])
  assert_eq(groups, [[], [1, 2, 0, 3]])
}
