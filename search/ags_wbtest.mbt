///|
test "AGS evolvent matches pinned NLopt reference coordinates" {
  let points = [0.0, 0.0625, 0.25, 0.5, 0.75, 0.9375, 1.0]
  let expected_2d = [
    [0.0625, 0.0625],
    [0.3125, 0.0625],
    [0.0625, 0.5625],
    [0.5625, 0.5625],
    [0.9375, 0.4375],
    [0.8125, 0.0625],
    [0.9375, 0.0625],
  ]
  let expected_3d = [
    [0.0625, 0.0625, 0.0625],
    [0.1875, 0.4375, 0.3125],
    [0.0625, 0.5625, 0.5625],
    [0.5625, 0.9375, 0.4375],
    [0.9375, 0.4375, 0.5625],
    [0.8125, 0.4375, 0.1875],
    [0.9375, 0.0625, 0.0625],
  ]
  for i in 0..<points.length() {
    assert_eq(ags_evolvent(points[i], 2, 3), expected_2d[i])
    assert_eq(ags_evolvent(points[i], 3, 3), expected_3d[i])
  }
}
