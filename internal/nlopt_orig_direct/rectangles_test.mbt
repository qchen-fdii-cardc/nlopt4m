///|
test "original DIRECT rectangle levels and longest axes" {
  let (level, axes) = @nlopt_orig_direct.rectangle_level(
    [1, 0, 0],
    locally_biased=false,
  )
  assert_eq(level, 1)
  assert_eq(axes, [1, 2])
  let (local_level, _) = @nlopt_orig_direct.rectangle_level(
    [1, 0, 0],
    locally_biased=true,
  )
  assert_eq(local_level, 0)
  let (other_level, _) = @nlopt_orig_direct.rectangle_level(
    [0, 1, 0],
    locally_biased=false,
  )
  assert_eq(other_level, 1)
}

///|
test "original DIRECT samples and divides longest sides" {
  for tie in [false, true] {
    let rectangle : @nlopt_orig_direct.Rectangle = {
      center: [0.5, 0.5, 0.5],
      depth: [1, 0, 0],
    }

    let samples = @nlopt_orig_direct.sample_rectangles(rectangle, 1.0 / 3.0)
    assert_eq(samples[0].center, [0.5, 0.5 + 1.0 / 3.0, 0.5])
    assert_eq(samples[1].center, [0.5, 0.5 - 1.0 / 3.0, 0.5])
    assert_eq(samples[2].center, [0.5, 0.5, 0.5 + 1.0 / 3.0])
    assert_eq(samples[3].center, [0.5, 0.5, 0.5 - 1.0 / 3.0])
    let values = if tie { [2.0, 1.0, 1.0, 4.0] } else { [3.0, 2.0, 1.0, 4.0] }
    @nlopt_orig_direct.divide_rectangles(rectangle, samples, values)
    assert_eq(rectangle.depth, [1, 1, 1])
    let first = if tie { [1, 1, 0] } else { [1, 1, 1] }
    let second = if tie { [1, 1, 1] } else { [1, 0, 1] }
    assert_eq(samples[0].depth, first)
    assert_eq(samples[1].depth, first)
    assert_eq(samples[2].depth, second)
    assert_eq(samples[3].depth, second)
  }
}

///|
test "original DIRECT divides a wholly infeasible initialization" {
  let rectangle : @nlopt_orig_direct.Rectangle = {
    center: [0.5, 0.5],
    depth: [0, 0],
  }
  let samples = @nlopt_orig_direct.sample_rectangles(rectangle, 1.0 / 3.0)
  let infinity = 1.0 / 0.0
  @nlopt_orig_direct.divide_rectangles(rectangle, samples, [
    infinity, infinity, infinity, infinity,
  ])
  assert_eq(rectangle.depth, [1, 1])
  assert_eq(samples[0].depth, [1, 0])
  assert_eq(samples[2].depth, [1, 1])
}
