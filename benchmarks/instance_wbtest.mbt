///|
test "instances preserve feasible references and independent seeded shifts" {
  for problem in catalog() {
    let (n, lo, hi) = problem_parameters(problem, 4)
    let reference = reference_point(problem, n)
    let shifted = transformation(problem, 17UL, shift=true).unwrap()
    let both = transformation(problem, 17UL, shift=true, rotate=true).unwrap()
    assert_eq(
      both,
      transformation(problem, 17UL, shift=true, rotate=true).unwrap(),
    )
    assert_eq(shifted.shift, both.shift)
    validate_transformation(both, problem, n, lo, hi)
    let x = [ for i in 0..<n => reference[i] + both.shift[i] ]
    let base = instance_point(problem, both, x[:])
    assert_true(x.all(value => value >= lo && value <= hi))
    for i in 0..<n {
      assert_true((base[i] - reference[i]).abs() < 1.0e-10)
    }
    assert_true(feasible(problem, base[:]))
    let value = objective(problem, base[:]).0
    let optimum = reference_value(problem, n)
    assert_true((value - optimum).abs() <= 1.0e-8 * (1.0 + optimum.abs()))
  }
}

///|
test "rotated gradients follow the chain rule and rotations remain proper" {
  let t = transformation(Ellipsoid, 2UL, dimension=4, shift=true, rotate=true).unwrap()
  let x = [0.23, -0.17, 0.35, 0.41]
  let base = instance_point(Ellipsoid, t, x[:])
  let gradient = instance_gradient(t, objective(Ellipsoid, base[:]).1[:])
  for i in 0..<x.length() {
    let plus = x.copy()
    let minus = x.copy()
    plus[i] += 1.0e-5
    minus[i] -= 1.0e-5
    let a = objective(Ellipsoid, instance_point(Ellipsoid, t, plus[:])[:]).0
    let b = objective(Ellipsoid, instance_point(Ellipsoid, t, minus[:])[:]).0
    let numerical = (a - b) / 2.0e-5
    assert_true(
      (gradient[i] - numerical).abs() < 1.0e-6 * (1.0 + numerical.abs()),
    )
  }
  for n in [1, 20, 128] {
    let rotation = transformation(Sphere, 17UL, dimension=n, rotate=true).unwrap()
    validate_transformation(rotation, Sphere, n, -5.0, 5.0)
    if n == 1 {
      assert_true((rotation.rotation[0][0] - 1.0).abs() < 1.0e-12)
    }
  }
}

///|
test "transformed constrained runs report base-feasible points" {
  let t = transformation(DiskLinear, 5UL, shift=true, rotate=true).unwrap()
  let result = run(
    DiskLinear,
    DifferentialEvolution,
    42UL,
    budget_per_dimension=500,
    transformation=t,
  )
  let point = result.best_x.unwrap()
  assert_true(feasible(DiskLinear, instance_point(DiskLinear, t, point[:])[:]))
  assert_true(result.termination != "TargetReached")
}
