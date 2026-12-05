///|
test "evaluation context retains best point across callback errors" {
  let context = @nlopt4m.EvaluationContext::new(
    x => {
      if x[0] == 3.0 {
        raise GlobalCallbackFailure
      }
      x[0] * x[0]
    },
    1,
    max_evaluations=3,
  )
  assert_eq(context.evaluate([2.0]), 4.0)
  let copy = context.best().unwrap()
  copy.x[0] = 100.0
  assert_eq(context.best().unwrap().x, [2.0])
  try context.evaluate([3.0]) catch {
    GlobalCallbackFailure => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected callback failure")
  }
  assert_eq(context.evaluations(), 2)
  assert_eq(context.best().unwrap().value, 4.0)
  try context.evaluate([1.0, 2.0]) catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected invalid point")
  }
  assert_eq(context.evaluations(), 2)
  assert_eq(context.evaluate([1.0]), 1.0)
  assert_true(context.stop_reason() is Some(MaxEvaluations))
  try context.evaluate([0.0]) catch {
    @nlopt4m.EvaluationContextError::SearchStopped(MaxEvaluations) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected budget stop")
  }
}

///|
test "evaluation context records before observer cancellation or failure" {
  let context = @nlopt4m.EvaluationContext::new(
    _ => 0.0,
    1,
    max_evaluations=1,
    target_value=0.0,
    observer=event => {
      assert_eq(event.evaluations, 1)
      assert_eq(event.best_value, 0.0)
      event.x[0] = 5.0
      Stop
    },
  )
  assert_eq(context.evaluate([1.0]), 0.0)
  assert_true(context.stop_reason() is Some(Cancelled))
  assert_eq(context.best().unwrap().x, [1.0])
  let failing = @nlopt4m.EvaluationContext::new(_ => 2.0, 1, observer=_ => {
    raise GlobalCallbackFailure
  })
  try failing.evaluate([3.0]) catch {
    GlobalCallbackFailure => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected observer failure")
  }
  assert_eq(failing.evaluations(), 1)
  assert_eq(failing.best().unwrap().x, [3.0])
}

///|
test "evaluation context checks gradients before recording and observing" {
  let observed = Ref(0)
  let context = @nlopt4m.EvaluationContext::new_with_gradient(
    (x, requested) => {
      if x[0] == 3.0 {
        raise GlobalCallbackFailure
      }
      (
        x[0] * x[0],
        if !requested {
          None
        } else if x[0] == 1.0 {
          Some([])
        } else {
          Some([2.0 * x[0]])
        },
      )
    },
    1,
    max_evaluations=4,
    observer=_ => {
      observed.val += 1
      Continue
    },
  )
  assert_eq(context.evaluate([2.0]), 4.0)
  try context.evaluate_with_gradient([1.0]) catch {
    @nlopt4m.OptimizeError::InvalidEvaluation(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected malformed gradient")
  }
  assert_eq(context.best().unwrap().value, 4.0)
  assert_eq(observed.val, 1)
  try context.evaluate_with_gradient([3.0]) catch {
    GlobalCallbackFailure => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected callback failure")
  }
  let (value, gradient) = context.evaluate_with_gradient([0.5])
  assert_eq(value, 0.25)
  assert_eq(gradient, [1.0])
  assert_eq(context.evaluations(), 4)
  assert_eq(context.gradient_evaluations(), 3)
  assert_eq(observed.val, 2)
  assert_true(context.stop_reason() is Some(MaxEvaluations))
}

///|
test "value-only contexts reject gradient requests without charging" {
  let context = @nlopt4m.EvaluationContext::new(_ => 1.0, 1)
  try context.evaluate_with_gradient([0.0]) catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected missing gradient callback")
  }
  assert_eq(context.evaluations(), 0)
  assert_eq(context.gradient_evaluations(), 0)
}

///|
test "evaluation context attaches a detached checkpoint to failures" {
  let context = @nlopt4m.EvaluationContext::new_with_gradient(
    (x, requested) => {
      (x[0] * x[0], if requested { Some([2.0 * x[0]]) } else { None })
    },
    1,
  )
  let original : Error = GlobalCallbackFailure
  assert_true(context.failure(original) is GlobalCallbackFailure)
  ignore(context.evaluate_with_gradient([2.0]))
  let failure = context.failure(original)
  match failure {
    @nlopt4m.EvaluationContextError::SearchFailure(
      source~,
      last_point~,
      evaluations~,
      gradient_evaluations~,
    ) => {
      assert_true(source is GlobalCallbackFailure)
      assert_eq(last_point.x, [2.0])
      assert_eq(last_point.value, 4.0)
      assert_eq(evaluations, 1)
      assert_eq(gradient_evaluations, 1)
      last_point.x[0] = 100.0
      assert_eq(context.best().unwrap().x, [2.0])
    }
    _ => fail("expected checkpointed failure")
  }
}
