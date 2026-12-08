///|
test "constrained DIRECT replaces infeasible scores using nearby feasible centers" {
  let rectangles : Array[ConstrainedDirectRectangle] = [
    {
      rectangle: { center: [0.2], half: [0.1], value: 0.0, splittable: true, },
      state: { value: -100.0, equalities: [], inequalities: [-1.0], },
      violation: 1.0,
    },
    {
      rectangle: { center: [0.3], half: [0.1], value: 0.0, splittable: true, },
      state: { value: 2.0, equalities: [], inequalities: [1.0], },
      violation: 0.0,
    },
    {
      rectangle: { center: [0.9], half: [0.01], value: 0.0, splittable: true, },
      state: { value: -200.0, equalities: [], inequalities: [-1.0], },
      violation: 1.0,
    },
  ]
  assert_eq(constrained_direct_scores(rectangles[:], [1.0]), 2.0)
  assert_true((rectangles[0].rectangle.value - 2.000002).abs() < 1.0e-12)
  assert_eq(rectangles[2].rectangle.value, 3.0)
  let large : Array[ConstrainedDirectRectangle] = [
    {
      rectangle: { center: [0.0], half: [0.01], value: 0.0, splittable: true, },
      state: { value: 1.0e30, equalities: [], inequalities: [1.0], },
      violation: 0.0,
    },
    {
      rectangle: { center: [1.0], half: [0.01], value: 0.0, splittable: true, },
      state: { value: -1.0, equalities: [], inequalities: [-1.0], },
      violation: 1.0,
    },
  ]
  ignore(constrained_direct_scores(large[:], [1.0]))
  assert_true(large[1].rectangle.value > large[0].rectangle.value)
}

///|
test "constrained DIRECT prioritizes largest rectangles before feasibility" {
  let state : ValueConstraints = {
    value: 0.0,
    equalities: [],
    inequalities: [-1.0],
  }
  let rectangles : Array[ConstrainedDirectRectangle] = [
    {
      rectangle: { center: [0.0], half: [0.1], value: 0.0, splittable: true, },
      state,
      violation: 1.0,
    },
    {
      rectangle: { center: [0.5], half: [0.3], value: 0.0, splittable: true, },
      state,
      violation: 1.0,
    },
    {
      rectangle: { center: [1.0], half: [0.3], value: 0.0, splittable: true, },
      state,
      violation: 1.0,
    },
  ]
  assert_eq(
    constrained_direct_selected(rectangles[:], 0.0, 0.0, false, false),
    [1, 2],
  )
  assert_eq(constrained_direct_selected(rectangles[:], 0.0, 0.0, true, false), [
    1,
  ])
  rectangles[1].rectangle.splittable = false
  assert_eq(constrained_direct_selected(rectangles[:], 0.0, 0.0, true, false), [
    2,
  ])
}
