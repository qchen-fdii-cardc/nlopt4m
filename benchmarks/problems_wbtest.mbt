///|
test "full catalog matches independent nonoptimal values and gradients" {
  let cases : Array[(Problem, Array[Double], Double)] = [
    (Sphere, [1.0, 2.0], 5.0),
    (Ellipsoid, [1.0, 1.0, 1.0, 1.0], 1010101.0),
    (Rosenbrock, [0.0, 0.0], 1.0),
    (Zakharov, [1.0, 1.0, 1.0, 1.0], 654.0),
    (DixonPrice, [0.0, 0.0, 0.0, 0.0], 1.0),
    (Quartic, [1.0, 1.0, 1.0, 1.0], 10.0),
    (DifferentPowers, [1.0, 1.0, 1.0, 1.0], 4.0),
    (CoshBowl, [1.0, 1.0, 1.0, 1.0], 4.0 * (@math.cosh(1.0) - 1.0)),
    (LogCosh, [1.0, 1.0, 1.0, 1.0], 4.0 * @math.ln(@math.cosh(1.0))),
    (Trid, [0.0, 0.0, 0.0, 0.0], 4.0),
    (Booth, [0.0, 0.0], 74.0),
    (Matyas, [1.0, 2.0], 0.34),
    (Beale, [0.0, 0.0], 14.203125),
    (Himmelblau, [0.0, 0.0], 170.0),
    (ThreeHumpCamel, [1.0, 0.0], 67.0 / 60.0),
    (PowellSingular, [1.0, 1.0, 1.0, 1.0], 122.0),
    (Rastrigin, [1.0, 1.0, 1.0, 1.0], 4.0),
    (Ackley, [1.0, 1.0, 1.0, 1.0], 20.0 * (1.0 - @math.exp(-0.2))),
    (
      Griewank,
      [1.0, 1.0, 1.0, 1.0],
      1.001 -
      @math.cos(1.0) *
      @math.cos(1.0 / 2.0.sqrt()) *
      @math.cos(1.0 / 3.0.sqrt()) *
      @math.cos(0.5),
    ),
    (
      Levy,
      [0.0, 0.0, 0.0, 0.0],
      0.625 +
      3.0 /
      16.0 *
      (
        1.0 +
        10.0 *
        @math.sin(0.75 * @math.PI + 1.0) *
        @math.sin(0.75 * @math.PI + 1.0)
      ),
    ),
    (Easom, [0.0, 0.0], -@math.exp(-2.0 * @math.PI * @math.PI)),
    (Qing, [0.0, 0.0, 0.0, 0.0], 30.0),
    (Brown, [1.0, 1.0, 1.0, 1.0], 6.0),
    (Alpine, [1.0, 1.0, 1.0, 1.0], 4.0 * (@math.sin(1.0) + 0.1)),
    (Schwefel222, [1.0, 1.0, 1.0, 1.0], 5.0),
    (LinearFit, [0.0, 0.0], 22.5),
    (ExponentialFit, [0.0, 0.0], 8.768028532459589),
    (LogisticFit, [0.0, 0.0], 0.18423419028499632),
    (GaussianFit, [1.0, 1.0], 0.08348751286033611),
    (RidgeRegression, [1.0, 1.0, 1.0, 1.0], 27.4),
    (PoissonLikelihood, [1.0, 1.0, 1.0, 1.0], 10.0 * (@math.exp(1.0) - 2.0)),
    (SpringChain, [1.0, 1.0, 1.0, 1.0], 1.0),
    (CoupledQp, [1.0, 2.0], 14.0),
    (SimplexQp, [0.0, 0.0, 0.0, 0.0], 0.25),
    (DiskLinear, [0.0, 0.0], 0.0),
  ]
  assert_eq(cases.length(), catalog().length())
  for (problem, x, expected) in cases {
    let (value, _) = objective(problem, x[:])
    assert_true((value - expected).abs() <= 1.0e-10 * (1.0 + expected.abs()))
    let point = [ for i in 0..<x.length() => 0.31 + 0.17 * i.to_double() ]
    let (_, gradient) = objective(problem, point[:])
    for j in 0..<point.length() {
      let plus = point.copy()
      let minus = point.copy()
      plus[j] += 1.0e-6
      minus[j] -= 1.0e-6
      let numerical = (
          objective(problem, plus[:]).0 - objective(problem, minus[:]).0
        ) /
        2.0e-6
      assert_true(
        (gradient[j] - numerical).abs() <= 2.0e-5 * (1.0 + numerical.abs()),
      )
    }
  }
}

///|
test "catalog reference points satisfy domains and known optima" {
  for problem in catalog() {
    for requested in [4, 128] {
      let (n, lower, upper) = problem_parameters(problem, requested)
      let x = reference_point(problem, n)
      let reference = reference_value(problem, n)
      assert_eq(x.length(), n)
      assert_true(x.all(value => value >= lower && value <= upper))
      assert_true(feasible(problem, x[:]))
      let (value, _) = objective(problem, x[:])
      assert_true((value - reference).abs() <= 1.0e-8 * (1.0 + reference.abs()))
    }
  }
}

///|
test "sphere comparison oracle agrees at the C adapter fixtures" {
  let (value, gradient) = objective(Sphere, [1.0, 2.0])
  assert_eq(value, 5.0)
  assert_eq(gradient, [2.0, 4.0])
  let (boundary, boundary_gradient) = objective(Sphere, [5.0, -5.0])
  assert_eq(boundary, 50.0)
  assert_eq(boundary_gradient, [10.0, -10.0])
}

///|
test "Rosenbrock comparison oracle agrees at the C adapter fixture" {
  let (value, gradient) = objective(Rosenbrock, [1.0, 2.0, 3.0])
  assert_eq(value, 201.0)
  assert_eq(gradient, [-400.0, 1002.0, -200.0])
  let (boundary, boundary_gradient) = objective(Rosenbrock, [-3.0, 3.0])
  assert_eq(boundary, 3616.0)
  assert_eq(boundary_gradient, [-7208.0, -1200.0])
}

///|
test "Rastrigin comparison oracle agrees at the C adapter fixture" {
  let (value, gradient) = objective(Rastrigin, [0.25, 0.5])
  assert_true((value - 30.3125).abs() < 1.0e-12)
  assert_true((gradient[0] - (0.5 + 20.0 * @math.PI)).abs() < 1.0e-12)
  assert_true((gradient[1] - 1.0).abs() < 1.0e-12)
}

///|
test "Booth comparison oracle agrees at the C adapter fixtures" {
  let (value, gradient) = objective(Booth, [2.0, -1.0])
  assert_eq(value, 53.0)
  assert_eq(gradient, [-22.0, -32.0])
  let (center, center_gradient) = objective(Booth, [0.0, 0.0])
  assert_eq(center, 74.0)
  assert_eq(center_gradient, [-34.0, -38.0])
}
