///|
test "subplex groups ranked coordinates without leaving singleton remainders" {
  let order = [0, 1, 2, 3, 4, 5]
  let progress = [9.0, 8.0, 0.1, 0.1, 0.1, 0.1]
  assert_eq(subplex_group_size(order[:], progress[:], 0), 2)
  assert_eq(subplex_group_size(order[:], progress[:], 2), 4)
  assert_eq(subplex_group_size([0], [1.0], 0), 1)
}
