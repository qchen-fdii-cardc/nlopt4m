///|
test "NLopt Subplex partitions according to cumulative progress" {
  let order = [0, 1, 2, 3, 4, 5]
  let equal = [0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
  assert_eq(nlopt_subplex_group_size(order[:], equal[:], 0, 0.0, 0.0), 2)
  assert_eq(nlopt_subplex_group_size(order[:], equal[:], 2, 0.0, 0.0), 2)
  assert_eq(nlopt_subplex_group_size(order[:], equal[:], 4, 0.0, 0.0), 2)
  let progress = [9.0, 8.0, 7.0, 1.0, 0.5, 0.25]
  assert_eq(nlopt_subplex_group_size(order[:], progress[:], 0, 25.75, 0.0), 3)
  assert_eq(nlopt_subplex_group_size(order[:], progress[:], 3, 25.75, 24.0), 2)
}
