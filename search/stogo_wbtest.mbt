///|
test "StoGO dogleg intersects the trust region" {
  let hessian = [[1.0, 0.0], [0.0, 100.0]]
  let inverse = [[1.0, 0.0], [0.0, 0.01]]
  let step = stogo_dogleg([1.0, 1.0], hessian, inverse, 0.2)
  assert_true((@linalg.gradient_norm(step[:]) - 0.2).abs() < 1.0e-12)
  assert_true(step[0] < 0.0 && step[1] < 0.0)
}

///|
test "StoGO BFGS keeps Hessian and inverse consistent" {
  let hessian = [[1.0, 0.0], [0.0, 1.0]]
  let inverse = [[1.0, 0.0], [0.0, 1.0]]
  stogo_bfgs(hessian, inverse, [1.0, 0.0], [2.0, 1.0])
  assert_eq(hessian, [[2.0, 1.0], [1.0, 1.5]])
  assert_eq(inverse, [[0.75, -0.5], [-0.5, 1.0]])
}

///|
test "StoGO partitions distinct stationary points" {
  let box : StogoBox = {
    lower: [0.0, 0.0],
    upper: [1.0, 1.0],
    minima: [{ x: [0.25, 0.2], value: 1.0, }, { x: [0.75, 0.3], value: 2.0, }],
  }
  guard stogo_split(box) is Some((left, right)) else {
    fail("expected subdivision")
  }
  assert_eq(left.upper[0], 0.5)
  assert_eq(right.lower[0], 0.5)
  assert_eq(left.minima.length(), 1)
  assert_eq(right.minima.length(), 1)
  assert_eq(left.minima[0].x[0], 0.25)
  assert_eq(right.minima[0].x[0], 0.75)
}
