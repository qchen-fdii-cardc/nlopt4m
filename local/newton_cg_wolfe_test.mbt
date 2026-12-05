///|
test "Newton-CG supports strong Wolfe on a nonconvex function" {
  let result = @nlopt4m.newton_cg(
    x => {
      let a = x[0]
      (a * a * a * a - 2.0 * a * a, [4.0 * a * a * a - 4.0 * a])
    },
    (x, v) => [(12.0 * x[0] * x[0] - 4.0) * v[0]],
    [0.1],
    line_search=StrongWolfe,
  )
  assert_true(result.solution.termination is GradientTolerance)
  assert_true((result.solution.x[0] - 1.0).abs() < 1.0e-5)
  assert_true(result.hessian_products > 0)
}
