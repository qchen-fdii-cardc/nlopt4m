///|
fn quasi_newton_update(
  inverse : Array[Array[Double]],
  x : ArrayView[Double],
  gradient : ArrayView[Double],
  next_x : ArrayView[Double],
  next_gradient : ArrayView[Double],
  algorithm : Algorithm,
) -> Array[Array[Double]] {
  if algorithm is Bfgs {
    return bfgs_update(inverse, x, gradient, next_x, next_gradient)
  }
  let s = x.mapi((i, value) => next_x[i] - value)
  let y = gradient.mapi((i, value) => next_gradient[i] - value)
  let hy = matrix_vector(inverse, y[:])
  let updated = if algorithm is Sr1 {
    let residual = s.mapi((i, value) => value - hy[i])
    let denominator = dot(residual[:], y[:])
    let scale = gradient_norm(residual[:]) * gradient_norm(y[:])
    if !denominator.is_finite() ||
      !scale.is_finite() ||
      denominator.abs() <= 1.0e-8 * scale ||
      denominator == 0.0 {
      return inverse
    }
    inverse.mapi((i, row) => {
      row.mapi((j, element) => element + residual[i] * residual[j] / denominator)
    })
  } else {
    let sy = dot(s[:], y[:])
    let yhy = dot(y[:], hy[:])
    let scale = gradient_norm(s[:]) * gradient_norm(y[:])
    if !sy.is_finite() ||
      !yhy.is_finite() ||
      !scale.is_finite() ||
      sy <= 1.0e-10 * scale ||
      sy <= 0.0 ||
      yhy <= 0.0 {
      return identity_matrix(x.length())
    }
    let phi = match algorithm {
      Broyden(value) => value
      _ => 0.0
    }
    let correction = s.mapi((i, value) => value / sy - hy[i] / yhy)
    inverse.mapi((i, row) => {
      row.mapi((j, element) => {
        element +
        s[i] * s[j] / sy -
        hy[i] * hy[j] / yhy +
        phi * yhy * correction[i] * correction[j]
      })
    })
  }
  if updated.any(row => row.any(value => !value.is_finite())) {
    identity_matrix(x.length())
  } else {
    updated
  }
}
