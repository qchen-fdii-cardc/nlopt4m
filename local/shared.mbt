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
using @support {evaluate, validate_tolerance, stagnation_reason}

///|
using @line_search {strong_wolfe}
