///|
test "particle swarm is reproducible and finds a bounded target" {
  let objective : (ArrayView[Double]) -> Double raise = x => {
    assert_true(x[0] >= -5.0 && x[0] <= 5.0)
    assert_true(x[1] == 2.0)
    x[0] * x[0]
  }
  let a = @nlopt4m.particle_swarm(
    objective,
    [-5.0, 2.0],
    [5.0, 2.0],
    seed=17UL,
    population_size=20,
    max_evaluations=2000,
    target_value=1.0e-8,
  )
  let b = @nlopt4m.particle_swarm(
    objective,
    [-5.0, 2.0],
    [5.0, 2.0],
    seed=17UL,
    population_size=20,
    max_evaluations=2000,
    target_value=1.0e-8,
  )
  assert_true(a.termination is TargetReached)
  assert_true(a.value <= 1.0e-8)
  assert_eq(a.x, b.x)
  assert_eq(a.evaluations, b.evaluations)
}

///|
test "particle swarm respects partial generation budgets" {
  let calls = Ref(0)
  let result = @nlopt4m.particle_swarm(
    x => {
      calls.val += 1
      if calls.val == 5 {
        -1.0
      } else {
        x[0] * x[0]
      }
    },
    [-2.0],
    [2.0],
    population_size=4,
    initial_population=[[-1.0], [0.2], [1.0], [2.0]],
    max_evaluations=5,
  )
  assert_true(result.termination is MaxEvaluations)
  assert_eq(result.evaluations, 5)
  assert_eq(result.generations, 0)
  assert_eq(result.value, -1.0)
  assert_eq(calls.val, 5)
}

///|
test "particle swarm validates all input before calling objective" {
  let calls = Ref(0)
  try
    @nlopt4m.particle_swarm(
      _ => {
        calls.val += 1
        0.0
      },
      [-1.0],
      [1.0],
      population_size=2,
      initial_population=[[0.0], [2.0]],
    )
  catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected invalid population")
  }
  assert_eq(calls.val, 0)
  try @nlopt4m.particle_swarm(_ => 0.0, [-1.0], [1.0], social=-1.0) catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected invalid social coefficient")
  }
  try @nlopt4m.particle_swarm(_ => 0.0, [-1.0], [1.0], inertia=1.0) catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected invalid inertia")
  }
}

///|
test "particle swarm enforces velocity limits" {
  let observed : Array[Double] = []
  let result = @nlopt4m.particle_swarm(
    x => {
      observed.push(x[0])
      x[0] * x[0]
    },
    [-1.0],
    [1.0],
    population_size=2,
    initial_population=[[-1.0], [1.0]],
    max_evaluations=4,
    velocity_limit=0.1,
    social=100.0,
    seed=42UL,
  )
  assert_true(result.termination is MaxEvaluations)
  assert_eq(result.generations, 1)
  assert_true((observed[3] - observed[1]).abs() <= 0.200000000000001)
  assert_true(observed[3] < observed[1])
}
