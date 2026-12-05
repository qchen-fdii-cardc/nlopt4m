///|
test "population observers cancel after validated evaluations" {
  for use_swarm in [false, true] {
    let calls = Ref(0)
    let observer : (@nlopt4m.SearchEvent) -> @nlopt4m.SearchControl raise = event => {
      calls.val += 1
      assert_eq(event.evaluations, calls.val)
      if calls.val == 3 {
        assert_true((event.best_value - 0.04).abs() < 1.0e-12)
        event.x[0] = 100.0
        Stop
      } else {
        Continue
      }
    }
    let result = if use_swarm {
      @nlopt4m.particle_swarm(
        x => x[0] * x[0],
        [-2.0],
        [2.0],
        population_size=4,
        initial_population=[[1.0], [0.2], [0.3], [0.4]],
        observer~,
      )
    } else {
      @nlopt4m.differential_evolution(
        x => x[0] * x[0],
        [-2.0],
        [2.0],
        population_size=4,
        initial_population=[[1.0], [0.2], [0.3], [0.4]],
        observer~,
      )
    }
    assert_true(result.termination is Cancelled)
    assert_eq(result.evaluations, 3)
    assert_eq(calls.val, 3)
    assert_eq(result.x, [0.2])
  }
}

///|
test "observer cancellation precedes target and budget stops" {
  let result = @nlopt4m.differential_evolution(
    _ => 0.0,
    [-1.0],
    [1.0],
    max_evaluations=1,
    target_value=1.0,
    observer=_ => Stop,
  )
  assert_true(result.termination is Cancelled)
  assert_eq(result.evaluations, 1)
}

///|
test "population observer errors propagate" {
  try
    @nlopt4m.particle_swarm(_ => 0.0, [-1.0], [1.0], observer=_ => {
      raise GlobalCallbackFailure
    })
  catch {
    GlobalCallbackFailure => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected observer error")
  }
}
