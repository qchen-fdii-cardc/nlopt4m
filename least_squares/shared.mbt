///|
using @common {
  type OptimizeError,
  type Solution,
  type Termination,
  type Tolerance,
}

///|
using @linalg {dot, gradient_norm}

///|
using @support {validate_tolerance, stagnation_reason}
