///|
test "DIRECT selects the lower envelope and all equal minima" {
  let rectangles : Array[DirectRectangle] = [
    { center: [0.0], half: [1.0], value: 10.0, splittable: true, },
    { center: [0.0], half: [2.0], value: 9.0, splittable: true, },
    { center: [0.0], half: [3.0], value: 10.0, splittable: true, },
    { center: [0.0], half: [2.0], value: 9.0, splittable: true, },
    { center: [0.0], half: [2.0], value: 11.0, splittable: true, },
  ]
  assert_eq(direct_selected(rectangles[:], 9.0, 0.0), [1, 2, 3])
}

///|
test "DIRECT groups permuted rectangles with the same radius" {
  assert_eq(direct_radius([0.5, 0.5 / 3.0]), direct_radius([0.5 / 3.0, 0.5]))
}

///|
test "DIRECT uses the sufficient improvement criterion" {
  let rectangles : Array[DirectRectangle] = [
    { center: [0.0], half: [1.0], value: 9.0, splittable: true, },
    { center: [0.0], half: [2.0], value: 10.0, splittable: true, },
  ]
  assert_eq(direct_selected(rectangles[:], 9.0, 0.0), [0, 1])
  assert_eq(direct_selected(rectangles[:], 9.0, 1.0), [1])
}
