///|
using @common {
  type OptimizeError,
  type Solution,
  type Termination,
  type Tolerance,
}

///|
using @linalg {dot, gradient_norm, identity_matrix, matrix_vector}

///|
using @support {validate_tolerance, stagnation_reason}

///|
using @local {minimize}
