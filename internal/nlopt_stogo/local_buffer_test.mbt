///|
test "StoGO preserves gradient when callback reuses its buffer" {
  let box : @nlopt_stogo.Box = {
    lower: [-2.0, -2.0],
    upper: [2.0, 2.0],
    trials: [],
  }
  let gradient = [0.0, 0.0]
  let result = @nlopt_stogo.local_search(
    x => {
      let a = x[0] - 0.5
      let b = x[1] + 0.3
      gradient[0] = 2.0 * a
      gradient[1] = 16.0 * b
      (a * a + 8.0 * b * b, gradient)
    },
    box,
    box,
    { x: [0.0, 0.0], value: 1.7976931348623157e308, },
    0.0,
    remaining_evaluations=100,
  )
  assert_true(result.status is New)
  assert_eq(result.evaluations, 7)
  assert_true((result.trial.x[0] - 0.50000364305585099).abs() < 1.0e-12)
  assert_true((result.trial.x[1] + 0.29999878031479393).abs() < 1.0e-12)
}
