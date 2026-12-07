///|
fn matrix_fixture() -> Array[Json] {
  let rows : Array[Json] = []
  for algorithm in @benchmarks.nlopt_catalog() {
    for
      case_name in [
        "box", "unbounded", "partial_bounds", "box_inequality", "box_equality", "box_both",
        "active_box", "active_constraints",
      ] {
      let lower : Json = match case_name {
        "unbounded" => Json::null()
        "partial_bounds" => [@json.to_json(-2.0), Json::null()]
        _ => @json.to_json([-2.0, -2.0])
      }
      let upper : Json = match case_name {
        "unbounded" => Json::null()
        "partial_bounds" => [@json.to_json(2.0), Json::null()]
        _ => @json.to_json([2.0, 2.0])
      }
      rows.push({
        "runtime_version": "2.11.0",
        "algorithm": @json.to_json(algorithm.id),
        "case": @json.to_json(case_name),
        "dimension": 2,
        "seed": 42,
        "maxeval": 100,
        "maxtime_seconds": 2,
        "stopval": 0.000001,
        "constraint_tolerance": 0.00000001,
        "phase": "optimize",
        "step": "optimize",
        "result": 1,
        "initial": [1.0, 1.0],
        "lower": lower,
        "upper": upper,
        "local_optimizer": if algorithm.subsidiary {
          @json.to_json("NLOPT_LN_COBYLA")
        } else {
          Json::null()
        },
      })
    }
  }
  rows
}

///|
test "join complete matrix without equating nominal and observed status" {
  let rows = matrix_fixture()
  let joined = compare_matrix(rows[:])
  assert_eq(joined.length(), 352)
  let seven_rows = rows.filter(row => {
    !(row is { "case": String("active_constraints"), .. })
  })
  assert_eq(compare_matrix(seven_rows[:]).length(), 308)
  let old_rows = rows.filter(row => {
    !(row is { "case": String("active_box" | "active_constraints"), .. })
  })
  assert_eq(compare_matrix(old_rows[:]).length(), 264)
  guard joined[1]
    is {
      "nominal_assessment": String("incompatible"),
      "probe_outcome": String("positive_status"),
      ..
    } else {
    fail("expected nominal incompatibility and independent positive status")
  }
}

///|
test "reject incomplete duplicate or mismatched matrices" {
  let rows = matrix_fixture()
  try compare_matrix(rows[:351]) catch {
    @benchmarks.BenchmarkError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected incomplete matrix to fail")
  }
  rows[351] = rows[0]
  try compare_matrix(rows[:]) catch {
    @benchmarks.BenchmarkError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected duplicate matrix row to fail")
  }
  let changed = matrix_fixture()
  guard changed[0] is Object(fields) else { fail("expected object") }
  fields["maxeval"] = @json.to_json(10)
  try compare_matrix(changed[:]) catch {
    @benchmarks.BenchmarkError::InvalidInput(_) => ()
    error => fail("unexpected error: \{Repr(error)}")
  } noraise {
    _ => fail("expected changed configuration to fail")
  }
}
