///|
fn compare(
  row : Json,
  cobyla~ : Bool = false,
  nlopt_cobyla~ : Bool = false,
  isres~ : Bool = false,
  nlopt_isres~ : Bool = false,
  nlopt_auglag~ : Bool = false,
  nlopt_slsqp~ : Bool = false,
) -> (Json, Bool) raise {
  if (
      nlopt_cobyla &&
      (cobyla || isres || nlopt_isres || nlopt_auglag || nlopt_slsqp)
    ) ||
    (cobyla && (isres || nlopt_isres || nlopt_auglag || nlopt_slsqp)) ||
    (isres && (nlopt_isres || nlopt_auglag || nlopt_slsqp)) ||
    (nlopt_isres && (nlopt_auglag || nlopt_slsqp)) ||
    (nlopt_auglag && nlopt_slsqp) {
    invalid("only one comparison family can be selected")
  }
  let reference = decode_reference(
    row,
    algorithm=if nlopt_auglag {
      "NLOPT_AUGLAG"
    } else if cobyla || nlopt_cobyla {
      "NLOPT_LN_COBYLA"
    } else if isres || nlopt_isres {
      "NLOPT_GN_ISRES"
    } else {
      "NLOPT_LD_SLSQP"
    },
  )
  let (local_record, local_failed) = if nlopt_slsqp {
    nlopt_slsqp_run()
  } else if nlopt_auglag {
    nlopt_auglag_run()
  } else if nlopt_isres {
    nlopt_isres_run()
  } else if isres {
    isres_run()
  } else if nlopt_cobyla {
    nlopt_cobyla_run()
  } else if cobyla {
    cobyla_run()
  } else {
    local_run()
  }
  let score = reference.feasible_score
  let reference_hit = match score.hit_evaluation {
    Some(hit) => hit <= budget
    None => false
  }
  let reference_failed = reference.result < 0
  (
    {
      "schema_version": 1,
      "problem": "active_constraints",
      "family": if nlopt_slsqp {
        "slsqp-nlopt-derived"
      } else if nlopt_auglag {
        "auglag-nlopt-derived"
      } else if nlopt_cobyla {
        "cobyla-nlopt-derived"
      } else if cobyla {
        "cobyla-related"
      } else if nlopt_isres {
        "isres-nlopt-derived"
      } else if isres {
        "isres-related"
      } else {
        "sqp-slsqp"
      },
      "initial": [1.0, 1.0],
      "lower": [-2.0, -2.0],
      "upper": [2.0, 2.0],
      "budget": @json.to_json(budget),
      "feasibility_tolerance": @json.to_json(feasibility_tolerance),
      "target_value": @json.to_json(target_value),
      "reference_hit_within_budget": @json.to_json(reference_hit),
      "reference_failed": @json.to_json(reference_failed),
      "local": local_record,
      "reference": row,
    },
    local_failed || reference_failed,
  )
}

///|
async fn main {
  let args = @env.args()
  if args.length() < 2 ||
    args.length() > 3 ||
    (
      args.length() == 3 &&
      args[2] != "--cobyla" &&
      args[2] != "--nlopt-cobyla" &&
      args[2] != "--isres" &&
      args[2] != "--nlopt-isres" &&
      args[2] != "--nlopt-auglag" &&
      args[2] != "--nlopt-slsqp"
    ) {
    invalid(
      "usage: constrained_compare REFERENCE_MATRIX.jsonl [--cobyla|--nlopt-cobyla|--isres|--nlopt-isres|--nlopt-auglag|--nlopt-slsqp]",
    )
  }
  let cobyla = args.length() == 3 && args[2] == "--cobyla"
  let nlopt_cobyla = args.length() == 3 && args[2] == "--nlopt-cobyla"
  let isres = args.length() == 3 && args[2] == "--isres"
  let nlopt_isres = args.length() == 3 && args[2] == "--nlopt-isres"
  let nlopt_auglag = args.length() == 3 && args[2] == "--nlopt-auglag"
  let nlopt_slsqp = args.length() == 3 && args[2] == "--nlopt-slsqp"
  let algorithm = if nlopt_auglag {
    "NLOPT_AUGLAG"
  } else if cobyla || nlopt_cobyla {
    "NLOPT_LN_COBYLA"
  } else if isres || nlopt_isres {
    "NLOPT_GN_ISRES"
  } else {
    "NLOPT_LD_SLSQP"
  }
  let mut selected : Json? = None
  for line in @fs.read_lines(args[1]) {
    let row = @json.parse(line[:], reject_duplicate_keys=true)
    if row
      is { "algorithm": String(name), "case": String("active_constraints"), .. } &&
      name == algorithm {
      if selected is Some(_) {
        invalid("duplicate reference row")
      }
      selected = Some(row)
    }
  }
  guard selected is Some(reference) else {
    invalid("missing reference row")
    return
  }
  let (record, failed) = compare(
    reference,
    cobyla~,
    nlopt_cobyla~,
    isres~,
    nlopt_isres~,
    nlopt_auglag~,
    nlopt_slsqp~,
  )
  println(record.stringify())
  if failed {
    fail("constrained comparison recorded a solver failure")
  }
}
