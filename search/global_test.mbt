///|
test "differential evolution is seeded and finds a bounded sphere target" {
  let objective : (ArrayView[Double]) -> Double raise = x => {
    assert_true(x[0] >= -5.0 && x[0] <= 5.0)
    assert_true(x[1] >= -5.0 && x[1] <= 5.0)
    x[0] * x[0] + x[1] * x[1]
  }
  let first = @nlopt4m.differential_evolution(
    objective,
    [-5.0, -5.0],
    [5.0, 5.0],
    seed=42UL,
    population_size=30,
    max_evaluations=5000,
    target_value=1.0e-8,
  )
  let second = @nlopt4m.differential_evolution(
    objective,
    [-5.0, -5.0],
    [5.0, 5.0],
    seed=42UL,
    population_size=30,
    max_evaluations=5000,
    target_value=1.0e-8,
  )
  assert_true(first.termination is TargetReached)
  assert_true(first.value <= 1.0e-8)
  assert_eq(first.x, second.x)
  assert_eq(first.evaluations, second.evaluations)
  assert_eq(first.generations, second.generations)
}

///|
test "differential evolution keeps the best of a partial initialization" {
  let calls = Ref(0)
  let result = @nlopt4m.differential_evolution(
    x => {
      calls.val += 1
      x[0] * x[0]
    },
    [-2.0],
    [2.0],
    population_size=4,
    initial_population=[[-1.0], [0.2], [1.0], [2.0]],
    max_evaluations=2,
  )
  assert_true(result.termination is MaxEvaluations)
  assert_eq(result.evaluations, 2)
  assert_eq(calls.val, 2)
  assert_eq(result.x, [0.2])
  assert_eq(result.generations, 0)
}

///|
test "differential evolution counts complete generations and fixed dimensions" {
  let result = @nlopt4m.differential_evolution(
    x => x[0] * x[0] + x[1] * x[1],
    [0.0, -1.0],
    [0.0, 1.0],
    population_size=4,
    max_evaluations=8,
    crossover=0.0,
    seed=3UL,
  )
  assert_true(result.termination is MaxEvaluations)
  assert_eq(result.evaluations, 8)
  assert_eq(result.generations, 1)
  assert_eq(result.x[0], 0.0)
  assert_true(result.diversity >= 0.0 && result.diversity <= 1.0)
  let initialization = @nlopt4m.differential_evolution(
    _ => 1.0,
    [1.0],
    [1.0],
    population_size=4,
    max_generations=0,
  )
  assert_true(initialization.termination is MaxIterations)
  assert_eq(initialization.evaluations, 4)
  assert_eq(initialization.diversity, 0.0)
}

///|
test "differential evolution validates the whole population before callbacks" {
  let calls = Ref(0)
  try
    @nlopt4m.differential_evolution(
      _ => {
        calls.val += 1
        0.0
      },
      [-1.0],
      [1.0],
      population_size=4,
      initial_population=[[0.0], [0.5], [2.0], [0.0]],
    )
  catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected invalid population")
  }
  assert_eq(calls.val, 0)
}

///|
test "differential evolution returns a partial generation's best trial" {
  let observed : Array[Double] = []
  let result = @nlopt4m.differential_evolution(
    x => {
      observed.push(x[0])
      if observed.length() == 5 {
        -1.0
      } else {
        1.0
      }
    },
    [0.0],
    [4.0],
    seed=3UL,
    population_size=4,
    initial_population=[[0.0], [1.0], [2.0], [4.0]],
    max_evaluations=5,
    crossover=0.0,
  )
  assert_true(result.termination is MaxEvaluations)
  assert_eq(result.generations, 0)
  assert_eq(result.evaluations, 5)
  assert_eq(result.value, -1.0)
  assert_eq(result.x[0], observed[4])
  assert_true(observed[4] != observed[0])
}

///|
suberror GlobalCallbackFailure {
  GlobalCallbackFailure
}

///|
test "differential evolution validates options and propagates callback errors" {
  let calls = Ref(0)
  try
    @nlopt4m.differential_evolution(
      _ => {
        calls.val += 1
        0.0
      },
      [-1.0],
      [1.0],
      population_size=4,
      crossover=1.1,
    )
  catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected invalid crossover")
  }
  assert_eq(calls.val, 0)
  try
    @nlopt4m.differential_evolution(_ => raise GlobalCallbackFailure, [-1.0], [
      1.0,
    ])
  catch {
    GlobalCallbackFailure => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected callback failure")
  }
  try @nlopt4m.differential_evolution(_ => 0.0 / 0.0, [-1.0], [1.0]) catch {
    @nlopt4m.OptimizeError::InvalidEvaluation(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected non-finite value")
  }
}
