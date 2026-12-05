///|
using @common {
  type OptimizeError,
  type Solution,
  type Termination,
  type Tolerance,
}

///|
using @bounds {validate_box}

///|
using @linalg {gradient_norm}

///|
using @support {evaluate, validate_tolerance, stagnation_reason}
