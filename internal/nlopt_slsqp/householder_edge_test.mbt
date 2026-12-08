///|
test "SLSQP Householder handles aliased matrix and identity cases" {
  let values = [3.0, 0.0, 4.0, 1.0, 2.0, 3.0]
  let up = @nlopt_slsqp.householder(
    true, 0, 1, 3, values, 0, 1, 0.0, values, 3, 1, 3, 1,
  )
  assert_eq(up, 8.0)
  assert_eq(values, [-5.0, 0.0, 4.0, -3.0, 2.0, 1.0])
  let zero = [0.0, 0.0, 0.0]
  let other = [1.0, 2.0, 3.0]
  assert_eq(
    @nlopt_slsqp.householder(true, 0, 1, 3, zero, 0, 1, 7.0, other, 0, 1, 3, 1),
    7.0,
  )
  assert_eq(other, [1.0, 2.0, 3.0])
  assert_eq(
    @nlopt_slsqp.householder(true, 0, 1, 1, [], 0, 1, 7.0, [], 0, 1, 1, 0),
    7.0,
  )
}
