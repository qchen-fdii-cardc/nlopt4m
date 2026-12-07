///|
fn mlsl_prime_bases(
  widths : ArrayView[Double],
) -> Array[Int32] raise OptimizeError {
  let primes : Array[Int32] = []
  for width in widths {
    if width == 0.0 {
      continue
    }
    let mut candidate = if primes.is_empty() {
      2
    } else {
      let previous = primes[primes.length() - 1]
      if previous == 2147483647 {
        raise OptimizeError::InvalidInput("too many Halton dimensions")
      }
      previous + 1
    }
    for ;; {
      let mut prime = true
      for divisor in primes {
        if divisor > candidate / divisor {
          break
        }
        if candidate % divisor == 0 {
          prime = false
          break
        }
      }
      if prime {
        primes.push(candidate)
        break
      }
      if candidate == 2147483647 {
        raise OptimizeError::InvalidInput("too many Halton dimensions")
      }
      candidate += 1
    }
  }
  primes
}

///|
fn mlsl_radical_inverse(index : Int32, base : Int32) -> Double {
  let mut remaining = index
  let mut place = 1.0 / base.to_double()
  let mut result = 0.0
  while remaining > 0 {
    result += (remaining % base).to_double() * place
    remaining /= base
    place /= base.to_double()
  }
  result
}

///|
fn mlsl_halton_point(
  index : Int32,
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  widths : ArrayView[Double],
  bases : ArrayView[Int32],
) -> Array[Double] {
  let mut axis = 0
  [
    for i in 0..<widths.length() => {
      if widths[i] == 0.0 {
        lower[i]
      } else {
        let fraction = mlsl_radical_inverse(index, bases[axis])
        axis += 1
        (lower[i] + widths[i] * fraction).clamp(min=lower[i], max=upper[i])
      }
    }
  ]
}
