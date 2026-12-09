///|
fn reference_fixture() -> Json {
  {
    "algorithm": "NLOPT_LD_SLSQP",
    "runtime_version": "2.11.0",
    "case": "active_constraints",
    "dimension": 2,
    "seed": 42,
    "maxeval": 100,
    "maxtime_seconds": 2,
    "initial": [1.0, 1.0],
    "lower": [-2.0, -2.0],
    "upper": [2.0, 2.0],
    "stopval": 0.000001,
    "constraint_tolerance": 0.00000001,
    "local_optimizer": null,
    "phase": "optimize",
    "step": "optimize",
    "result": 5,
    "evaluations": 2,
    "objective_calls": 2,
    "objective_gradients": 2,
    "inequality_calls": 2,
    "inequality_gradients": 2,
    "equality_calls": 2,
    "equality_gradients": 2,
    "outside_bounds": 0,
    "feasible_score": {
      "feasibility_tolerance": 0.00000001,
      "target_value": 1.062501,
      "hit_evaluation": 2,
      "best_value": 1.0625,
      "best_x": [1.0, 0.25],
      "best_within_budget": 1.0625,
      "best_x_within_budget": [1.0, 0.25],
    },
  }
}

///|
test "SQP and SLSQP retain feasible hits and raw status" {
  let row = reference_fixture()
  let (paired, failed) = compare(row)
  assert_false(failed)
  guard paired
    is {
      "reference_hit_within_budget": hit,
      "reference_failed": reference_failed,
      "local": {
        "hit_evaluation": Number(2.0, ..),
        "best_value": Number(1.0625, ..),
        "termination": String("KktTolerance"),
        ..
      },
      "reference": raw,
      ..
    } else {
    fail("expected feasible target hits and KKT termination")
  }
  assert_eq(hit, Json::boolean(true))
  assert_eq(reference_failed, Json::boolean(false))
  assert_eq(raw, row)
}

///|
test "NLopt-derived SLSQP pair preserves selected result and status" {
  let row = reference_fixture()
  let (paired, failed) = compare(row, nlopt_slsqp=true)
  assert_false(failed)
  guard paired
    is {
      "family": String("slsqp-nlopt-derived"),
      "reference": raw,
      "local": {
        "algorithm": String("nlopt_ld_slsqp"),
        "evaluations": Number(100.0, ..),
        "hit_evaluation": Number(2.0, ..),
        "reported_x": Array([Number(x, ..), Number(y, ..)]),
        "reported_value": Number(value, ..),
        "reported_feasible": True,
        "termination": String("EvaluationLimit"),
        "error": Null,
        ..
      },
      ..
    } else {
    fail("expected NLopt-derived SLSQP comparison")
  }
  assert_true((x - 0.999999999999404).abs() < 1.0e-12)
  assert_true((y - 0.25).abs() < 1.0e-12)
  assert_true((value - 1.062499999998808).abs() < 1.0e-12)
  assert_eq(raw, row)
  try compare(row, cobyla=true, nlopt_slsqp=true) catch {
    @benchmarks.BenchmarkError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected incompatible comparison families")
  }
}

///|
test "COBYLA pair preserves reference and scores the bounded search" {
  let row = reference_fixture()
  guard row is Object(fields) else { fail("expected reference object") }
  fields["algorithm"] = @json.to_json("NLOPT_LN_COBYLA")
  fields["objective_gradients"] = @json.to_json(0)
  fields["inequality_gradients"] = @json.to_json(0)
  fields["equality_gradients"] = @json.to_json(0)
  let (paired, failed) = compare(row, cobyla=true)
  assert_false(failed)
  guard paired
    is {
      "family": String("cobyla-related"),
      "reference": raw,
      "local": {
        "algorithm": String("cobyla"),
        "bound_handling": String("native"),
        "hit_within_budget": True,
        "error": Null,
        ..
      },
      ..
    } else {
    fail("expected scored COBYLA family pair")
  }
  assert_eq(raw, row)
  try decode_reference(row) catch {
    @benchmarks.BenchmarkError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected algorithm mismatch")
  }
}

///|
test "ISRES pair retains missing feasible hits without reporting a failure" {
  let row = reference_fixture()
  guard row is Object(fields) && fields["feasible_score"] is Object(score) else {
    fail("invalid fixture")
  }
  fields["algorithm"] = @json.to_json("NLOPT_GN_ISRES")
  fields["objective_gradients"] = @json.to_json(0)
  fields["inequality_gradients"] = @json.to_json(0)
  fields["equality_gradients"] = @json.to_json(0)
  for
    key in [
      "hit_evaluation", "best_value", "best_x", "best_within_budget", "best_x_within_budget",
    ] {
    score[key] = Json::null()
  }
  let (paired, failed) = compare(row, isres=true)
  assert_false(failed)
  guard paired
    is {
      "family": String("isres-related"),
      "reference_hit_within_budget": False,
      "reference": raw,
      "local": {
        "hit_evaluation": Null,
        "best_value": Null,
        "best_violation": Number(violation, ..),
        "reported_x": Array(_),
        "reported_value": Number(_, ..),
        "reported_feasible": False,
        "termination": String("MaxEvaluations"),
        "error": Null,
        ..
      },
      ..
    } else {
    fail("expected unsuccessful feasible-target comparison")
  }
  assert_true(violation > 0.0)
  assert_eq(raw, row)
}

///|
test "NLopt-derived ISRES pair preserves the reference and result fields" {
  let row = reference_fixture()
  guard row is Object(fields) && fields["feasible_score"] is Object(score) else {
    fail("invalid fixture")
  }
  fields["algorithm"] = @json.to_json("NLOPT_GN_ISRES")
  fields["objective_gradients"] = @json.to_json(0)
  fields["inequality_gradients"] = @json.to_json(0)
  fields["equality_gradients"] = @json.to_json(0)
  for
    key in [
      "hit_evaluation", "best_value", "best_x", "best_within_budget", "best_x_within_budget",
    ] {
    score[key] = Json::null()
  }
  let (paired, failed) = compare(row, nlopt_isres=true)
  assert_false(failed)
  guard paired
    is {
      "family": String("isres-nlopt-derived"),
      "reference": raw,
      "local": {
        "algorithm": String("nlopt_gn_isres"),
        "evaluations": Number(100.0, ..),
        "reported_penalty": Number(penalty, ..),
        "reported_x": Array([Number(x, ..), Number(y, ..)]),
        "reported_value": Number(value, ..),
        "termination": String("EvaluationLimit"),
        "error": Null,
        ..
      },
      ..
    } else {
    fail("expected NLopt-derived ISRES pair")
  }
  assert_true((x - 1.0431401944675898).abs() < 1.0e-12)
  assert_true((y - 0.24510879027798493).abs() < 1.0e-12)
  assert_true((value - 1.1482197843854183).abs() < 1.0e-12)
  assert_true((penalty - 0.000023923932544734702).abs() < 1.0e-12)
  assert_eq(raw, row)
}

///|
test "NLopt-derived AUGLAG pair checks subsidiary settings and overshoot" {
  let row = reference_fixture()
  guard row is Object(fields) && fields["feasible_score"] is Object(score) else {
    fail("invalid fixture")
  }
  fields["algorithm"] = @json.to_json("NLOPT_AUGLAG")
  fields["local_optimizer"] = @json.to_json("NLOPT_LN_NELDERMEAD")
  fields["local_xtol_rel"] = @json.to_json(0.05)
  fields["local_maxeval"] = @json.to_json(100)
  fields["objective_gradients"] = @json.to_json(0)
  fields["inequality_gradients"] = @json.to_json(0)
  fields["equality_gradients"] = @json.to_json(0)
  score["hit_evaluation"] = Json::null()
  score["best_value"] = @json.to_json(2.3125)
  score["best_x"] = @json.to_json([1.5, 0.25])
  score["best_within_budget"] = @json.to_json(2.3125)
  score["best_x_within_budget"] = @json.to_json([1.5, 0.25])
  let (paired, failed) = compare(row, nlopt_auglag=true)
  assert_false(failed)
  guard paired
    is {
      "family": String("auglag-nlopt-derived"),
      "reference": raw,
      "local": {
        "evaluations": Number(101.0, ..),
        "reported_x": Array([Number(x, ..), Number(y, ..)]),
        "reported_value": Number(value, ..),
        "reported_feasible": False,
        "best_within_budget": Number(2.3125, ..),
        "termination": String("EvaluationLimit"),
        "error": Null,
        ..
      },
      ..
    } else {
    fail("expected NLopt-derived AUGLAG pair")
  }
  assert_true((x - 1.0015649795532227).abs() < 1.0e-12)
  assert_true((y - 0.20926761627197266).abs() < 1.0e-12)
  assert_true((value - 1.046925343487601).abs() < 1.0e-12)
  assert_eq(raw, row)
  fields["local_xtol_rel"] = @json.to_json(0.01)
  try decode_reference(row, algorithm="NLOPT_AUGLAG") catch {
    @benchmarks.BenchmarkError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected subsidiary-setting mismatch")
  }
}

///|
test "feasibility checks both constraint signs, equality and bounds" {
  assert_true(feasible([1.0, 0.25]))
  assert_false(feasible([0.999999, 0.25]))
  assert_false(feasible([1.0, 0.250001]))
  assert_false(feasible([2.000001, 0.25]))
  assert_false(feasible([1.0]))
}

///|
test "late reference hits remain raw but not budget successes" {
  let row = reference_fixture()
  guard row is Object(fields) && fields["feasible_score"] is Object(score) else {
    fail("invalid fixture")
  }
  fields["evaluations"] = @json.to_json(101)
  fields["objective_calls"] = @json.to_json(101)
  score["hit_evaluation"] = @json.to_json(101)
  score["best_x_within_budget"] = @json.to_json([1.01, 0.25])
  score["best_within_budget"] = @json.to_json(1.01 * 1.01 + 0.25 * 0.25)
  let (paired, failed) = compare(row)
  assert_false(failed)
  guard paired is Object(output) else { fail("expected object") }
  assert_eq(output["reference_hit_within_budget"], Json::boolean(false))
}

///|
test "reference validation rejects missing or inconsistent scores" {
  let row = reference_fixture()
  guard row is Object(fields) && fields["feasible_score"] is Object(score) else {
    fail("invalid fixture")
  }
  score.remove("hit_evaluation")
  try decode_reference(row) catch {
    @benchmarks.BenchmarkError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected missing score rejection")
  }
  score["hit_evaluation"] = @json.to_json(2)
  score["best_x"] = @json.to_json([0.0, 0.25])
  try decode_reference(row) catch {
    @benchmarks.BenchmarkError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected infeasible best rejection")
  }
}

///|
test "reference setup failures remain visible in paired output" {
  let row = reference_fixture()
  guard row is Object(fields) && fields["feasible_score"] is Object(score) else {
    fail("invalid fixture")
  }
  fields["phase"] = @json.to_json("setup")
  fields["step"] = @json.to_json("inequality")
  fields["result"] = @json.to_json(-2)
  for
    key in [
      "evaluations", "objective_calls", "objective_gradients", "inequality_calls",
      "inequality_gradients", "equality_calls", "equality_gradients",
    ] {
    fields[key] = @json.to_json(0)
  }
  for
    key in [
      "hit_evaluation", "best_value", "best_x", "best_within_budget", "best_x_within_budget",
    ] {
    score[key] = Json::null()
  }
  let (paired, failed) = compare(row)
  assert_true(failed)
  guard paired is Object(output) else { fail("expected object") }
  assert_eq(output["reference_failed"], Json::boolean(true))
}
