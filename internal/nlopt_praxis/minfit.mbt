// Adapted from NLopt 2.11.0 src/algs/praxis/praxis.c (minfit_).
// The NLopt MIT license is reproduced in THIRD_PARTY_NOTICES.

///|
fn minfit_hypot(a : Double, b : Double) -> Double {
  if a.abs() >= b.abs() {
    if a == 0.0 {
      0.0
    } else {
      let r = b / a
      a.abs() * (r * r + 1.0).sqrt()
    }
  } else {
    let r = a / b
    b.abs() * (r * r + 1.0).sqrt()
  }
}

///|
/// NLopt PRAXIS's square MINFIT. Overwrites the row-major matrix with its
/// right singular vectors and returns the singular values in NLopt's order.
pub fn minfit(matrix : Array[Array[Double]]) -> Array[Double] {
  let n = matrix.length()
  if n == 0 || matrix.any(row => row.length() != n) {
    abort("MINFIT requires a nonempty square matrix")
  }
  let q = Array::make(n, 0.0)
  if n == 1 {
    q[0] = matrix[0][0]
    matrix[0][0] = 1.0
    return q
  }
  let e = Array::make(n, 0.0)
  let epsilon = 2.2204460492503131e-16
  let small = epsilon * epsilon
  let tolerance = small * small
  let mut g = 0.0
  let mut scale = 0.0
  for i in 0..<n {
    e[i] = g
    let mut sum = 0.0
    for j in i..<n {
      sum += matrix[j][i] * matrix[j][i]
    }
    g = 0.0
    if sum >= tolerance {
      let f = matrix[i][i]
      g = sum.sqrt()
      if f >= 0.0 {
        g = -g
      }
      let h = f * g - sum
      matrix[i][i] = f - g
      for j in (i + 1)..<n {
        let mut projection = 0.0
        for k in i..<n {
          projection += matrix[k][i] * matrix[k][j]
        }
        projection /= h
        for k in i..<n {
          matrix[k][j] += projection * matrix[k][i]
        }
      }
    }
    q[i] = g
    sum = 0.0
    for j in (i + 1)..<n {
      sum += matrix[i][j] * matrix[i][j]
    }
    g = 0.0
    if sum >= tolerance && i + 1 < n {
      let f = matrix[i][i + 1]
      g = sum.sqrt()
      if f >= 0.0 {
        g = -g
      }
      let h = f * g - sum
      matrix[i][i + 1] = f - g
      for j in (i + 1)..<n {
        e[j] = matrix[i][j] / h
      }
      for j in (i + 1)..<n {
        let mut projection = 0.0
        for k in (i + 1)..<n {
          projection += matrix[j][k] * matrix[i][k]
        }
        for k in (i + 1)..<n {
          matrix[j][k] += projection * e[k]
        }
      }
    }
    scale = scale.max(q[i].abs() + e[i].abs())
  }
  matrix[n - 1][n - 1] = 1.0
  g = e[n - 1]
  for offset in 1..<n {
    let i = n - 1 - offset
    if g != 0.0 {
      let h = matrix[i][i + 1] * g
      for j in (i + 1)..<n {
        matrix[j][i] = matrix[i][j] / h
      }
      for j in (i + 1)..<n {
        let mut projection = 0.0
        for k in (i + 1)..<n {
          projection += matrix[i][k] * matrix[k][j]
        }
        for k in (i + 1)..<n {
          matrix[k][j] += projection * matrix[k][i]
        }
      }
    }
    for j in (i + 1)..<n {
      matrix[i][j] = 0.0
      matrix[j][i] = 0.0
    }
    matrix[i][i] = 1.0
    g = e[i]
  }
  let eps = epsilon * scale
  for offset in 0..<n {
    let k = n - 1 - offset
    let mut iterations = 0
    for ;; {
      iterations += 1
      if iterations > 30 {
        e[k] = 0.0
      }
      let mut l = k
      let mut cancel = false
      for distance in 0..<=k {
        l = k - distance
        if e[l].abs() <= eps {
          break
        }
        if l > 0 && q[l - 1].abs() <= eps {
          cancel = true
          break
        }
      }
      if cancel {
        let mut c = 0.0
        let mut s = 1.0
        for i in l..<=k {
          let f = s * e[i]
          e[i] *= c
          if f.abs() <= eps {
            break
          }
          let mut g = q[i]
          let mut h = minfit_hypot(f, g)
          q[i] = h
          if h == 0.0 {
            g = 1.0
            h = 1.0
          }
          c = g / h
          s = -f / h
        }
      }
      let z = q[k]
      if l == k {
        if z < 0.0 {
          q[k] = -z
          for j in 0..<n {
            matrix[j][k] = -matrix[j][k]
          }
        }
        break
      }
      let mut x = q[l]
      let mut y = q[k - 1]
      g = e[k - 1]
      let mut h = e[k]
      let mut f = ((y - z) * (y + z) + (g - h) * (g + h)) / (h * 2.0 * y)
      g = (f * f + 1.0).sqrt()
      let temp = if f >= 0.0 { f + g } else { f - g }
      f = ((x - z) * (x + z) + h * (y / temp - h)) / x
      let mut c = 1.0
      let mut s = 1.0
      for i in (l + 1)..<=k {
        g = e[i]
        y = q[i]
        h = s * g
        g *= c
        let mut z = minfit_hypot(f, h)
        e[i - 1] = z
        if z == 0.0 {
          f = 1.0
          z = 1.0
        }
        c = f / z
        s = h / z
        f = x * c + g * s
        g = -x * s + g * c
        h = y * s
        y *= c
        for j in 0..<n {
          x = matrix[j][i - 1]
          z = matrix[j][i]
          matrix[j][i - 1] = x * c + z * s
          matrix[j][i] = -x * s + z * c
        }
        z = minfit_hypot(f, h)
        q[i - 1] = z
        if z == 0.0 {
          f = 1.0
          z = 1.0
        }
        c = f / z
        s = h / z
        f = c * g + s * y
        x = -s * g + c * y
      }
      e[l] = 0.0
      e[k] = f
      q[k] = x
    }
  }
  q
}
