// Adapted from NLopt 2.11.0 src/algs/slsqp/slsqp.c.
// The corresponding BSD notice is reproduced in THIRD_PARTY_NOTICES.

///|
#derive(Debug, Eq)
pub(all) enum NnlsStop {
  Solved
  IterationLimit
}

///|
pub(all) struct NnlsResult {
  matrix : Array[Array[Double]]
  rhs : Array[Double]
  solution : Array[Double]
  dual : Array[Double]
  indices : Array[Int32]
  passive_count : Int32
  residual_norm : Double
  stop : NnlsStop
}

///|
priv enum NnlsPhase {
  Dual
  Candidate
  Solve
  Remove
  Finish
}

///|
fn nnls_norm(values : ArrayView[Double]) -> Double raise @common.OptimizeError {
  let mut largest = 0.0
  for value in values {
    largest = largest.max(value.abs())
  }
  if largest == 0.0 {
    return 0.0
  }
  let inverse = 1.0 / largest
  let mut sum = 0.0
  for value in values {
    let scaled = value * inverse
    sum += scaled * scaled
  }
  let norm = largest * sum.sqrt()
  if !norm.is_finite() {
    raise @common.OptimizeError::NumericalFailure("SLSQP norm overflow")
  }
  norm
}

///|
fn nnls_rotation(
  a : Double,
  b : Double,
) -> (Double, Double, Double) raise @common.OptimizeError {
  let (scale, sign) = if a.abs() > b.abs() {
    (a.abs(), a)
  } else {
    (b.abs(), b)
  }
  if scale == 0.0 {
    return (0.0, 1.0, 0.0)
  }
  let inverse = 1.0 / scale
  let x = a * inverse
  let y = b * inverse
  let radius = (if sign < 0.0 { -scale } else { scale }) *
    (x * x + y * y).sqrt()
  let cosine = a / radius
  let sine = b / radius
  if !radius.is_finite() || !cosine.is_finite() || !sine.is_finite() {
    raise @common.OptimizeError::NumericalFailure("SLSQP rotation overflow")
  }
  (radius, cosine, sine)
}

///|
/// Solve SLSQP's nonnegative least-squares subproblem with column-major A.
pub fn nonnegative_least_squares(
  columns : ArrayView[Array[Double]],
  right_hand_side : ArrayView[Double],
) -> NnlsResult raise @common.OptimizeError {
  let m = right_hand_side.length()
  let n = columns.length()
  if m <= 0 ||
    n <= 0 ||
    n.to_int64() * 3L > 2147483647L ||
    right_hand_side.any(x => !x.is_finite()) {
    raise @common.OptimizeError::InvalidInput(
      "invalid SLSQP NNLS dimensions or rhs",
    )
  }
  for column in columns {
    if column.length() != m || column.any(x => !x.is_finite()) {
      raise @common.OptimizeError::InvalidInput("invalid SLSQP NNLS matrix")
    }
  }
  let a = [ for column in columns => column.copy() ]
  let b = right_hand_side.to_owned()
  let x = Array::make(n, 0.0)
  let w = Array::make(n, 0.0)
  let z = Array::make(m, 0.0)
  let indices = [ for i in 0..<n => i ]
  let mut active = 0
  let mut iterations = 0
  let mut removed_position = -1
  let mut stop = Solved
  let mut phase = Dual
  for ;; {
    match phase {
      Dual =>
        if active >= n || active >= m {
          phase = Finish
        } else {
          for iz in active..<n {
            let column = indices[iz]
            let mut sum = 0.0
            for row in active..<m {
              sum += a[column][row] * b[row]
            }
            if !sum.is_finite() {
              raise @common.OptimizeError::NumericalFailure(
                "SLSQP NNLS dual overflow",
              )
            }
            w[column] = sum
          }
          phase = Candidate
        }
      Candidate => {
        let mut largest = 0.0
        let mut selected = -1
        for iz in active..<n {
          let column = indices[iz]
          if w[column] > largest {
            largest = w[column]
            selected = iz
          }
        }
        if selected < 0 {
          phase = Finish
          continue
        }
        let column = indices[selected]
        let saved = a[column][active]
        let up = householder(
          true,
          active,
          active + 1,
          m,
          a[column],
          0,
          1,
          0.0,
          z,
          0,
          1,
          1,
          0,
        )
        let norm = nnls_norm(a[column][:active])
        let t = 0.01 * a[column][active].abs()
        if norm + t - norm <= 0.0 {
          a[column][active] = saved
          w[column] = 0.0
          continue
        }
        for i in 0..<m {
          z[i] = b[i]
        }
        ignore(
          householder(
            false,
            active,
            active + 1,
            m,
            a[column],
            0,
            1,
            up,
            z,
            0,
            1,
            1,
            1,
          ),
        )
        let candidate = z[active] / a[column][active]
        if !candidate.is_finite() {
          raise @common.OptimizeError::NumericalFailure(
            "invalid SLSQP NNLS candidate",
          )
        }
        if candidate <= 0.0 {
          a[column][active] = saved
          w[column] = 0.0
          continue
        }
        for i in 0..<m {
          b[i] = z[i]
        }
        indices[selected] = indices[active]
        indices[active] = column
        active += 1
        for iz in active..<n {
          let other = indices[iz]
          ignore(
            householder(
              false,
              active - 1,
              active,
              m,
              a[column],
              0,
              1,
              up,
              a[other],
              0,
              1,
              1,
              1,
            ),
          )
        }
        for row in active..<m {
          a[column][row] = 0.0
        }
        w[column] = 0.0
        phase = Solve
      }
      Solve => {
        for offset in 0..<active {
          let ip = active - 1 - offset
          if ip < active - 1 {
            let previous = indices[ip + 1]
            for row in 0..<=ip {
              z[row] += -z[ip + 1] * a[previous][row]
            }
          }
          let column = indices[ip]
          z[ip] /= a[column][ip]
          if !z[ip].is_finite() {
            raise @common.OptimizeError::NumericalFailure(
              "singular SLSQP NNLS system",
            )
          }
        }
        iterations += 1
        if iterations > 3 * n {
          stop = IterationLimit
          phase = Finish
          continue
        }
        let mut alpha = 1.0
        removed_position = -1
        for ip in 0..<active {
          if z[ip] <= 0.0 {
            let column = indices[ip]
            let t = -x[column] / (z[ip] - x[column])
            if alpha >= t {
              alpha = t
              removed_position = ip
            }
          }
        }
        if !alpha.is_finite() {
          raise @common.OptimizeError::NumericalFailure(
            "invalid SLSQP NNLS step",
          )
        }
        for ip in 0..<active {
          let column = indices[ip]
          x[column] = (1.0 - alpha) * x[column] + alpha * z[ip]
          if !x[column].is_finite() {
            raise @common.OptimizeError::NumericalFailure(
              "SLSQP NNLS step overflow",
            )
          }
        }
        phase = if removed_position < 0 { Dual } else { Remove }
      }
      Remove => {
        let removed = indices[removed_position]
        x[removed] = 0.0
        for j in (removed_position + 1)..<active {
          let column = indices[j]
          indices[j - 1] = column
          let (radius, cosine, sine) = nnls_rotation(
            a[column][j - 1],
            a[column][j],
          )
          for k in 0..<n {
            let old_x = a[k][j - 1]
            let old_y = a[k][j]
            a[k][j - 1] = cosine * old_x + sine * old_y
            a[k][j] = cosine * old_y - sine * old_x
          }
          a[column][j - 1] = radius
          a[column][j] = 0.0
          let old_x = b[j - 1]
          let old_y = b[j]
          b[j - 1] = cosine * old_x + sine * old_y
          b[j] = cosine * old_y - sine * old_x
        }
        active -= 1
        indices[active] = removed
        if active <= 0 {
          stop = IterationLimit
          phase = Finish
          continue
        }
        removed_position = -1
        for ip in 0..<active {
          if x[indices[ip]] <= 0.0 {
            removed_position = ip
            break
          }
        }
        if removed_position < 0 {
          for i in 0..<m {
            z[i] = b[i]
          }
          phase = Solve
        }
      }
      Finish => {
        let norm = nnls_norm(b[active:])
        if active >= m {
          for j in 0..<n {
            w[j] = 0.0
          }
        }
        for column in a {
          if column.any(value => !value.is_finite()) {
            raise @common.OptimizeError::NumericalFailure(
              "SLSQP NNLS matrix overflow",
            )
          }
        }
        if b.any(value => !value.is_finite()) ||
          w.any(value => !value.is_finite()) {
          raise @common.OptimizeError::NumericalFailure(
            "SLSQP NNLS output overflow",
          )
        }
        return {
          matrix: a,
          rhs: b,
          solution: x,
          dual: w,
          indices,
          passive_count: active,
          residual_norm: norm,
          stop,
        }
      }
    }
  }
}
