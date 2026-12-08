// Adapted from NLopt 2.11.0 src/algs/praxis/praxis.c (axis update, sort_).
// The NLopt MIT license is reproduced in THIRD_PARTY_NOTICES.

///|
pub(all) struct AxisUpdate {
  minimum_curvature : Double
  ill_conditioned : Bool
}

///|
/// Update PRAXIS's directions and curvatures with NLopt's default scbd=1.
/// The columns of `directions` are the search directions.
pub fn update_axes(
  directions : Array[Array[Double]],
  curvatures : Array[Double],
) -> AxisUpdate {
  let n = curvatures.length()
  if n == 0 ||
    directions.length() != n ||
    directions.any(row => row.length() != n) {
    abort("PRAXIS axes require a nonempty square matrix")
  }
  let epsilon = 2.2204460492503131e-16
  let small = epsilon * epsilon
  let very_small = small * small
  let large = 1.0 / small
  let very_large = 1.0 / very_small
  let mut scale = 0.0
  for i in 0..<n {
    curvatures[i] = 1.0 / curvatures[i].sqrt()
    if scale < curvatures[i] {
      scale = curvatures[i]
    }
  }
  for j in 0..<n {
    let factor = curvatures[j] / scale
    for i in 0..<n {
      directions[i][j] *= factor
    }
  }
  for i in 1..<n {
    for j in 0..<i {
      let value = directions[i][j]
      directions[i][j] = directions[j][i]
      directions[j][i] = value
    }
  }
  let singular_values = minfit(directions)
  for i in 0..<n {
    let value = scale * singular_values[i]
    curvatures[i] = if value > large {
      very_small
    } else if value < small {
      very_large
    } else {
      1.0 / (value * value)
    }
  }
  for i in 0..<(n - 1) {
    let mut largest = i
    let mut value = curvatures[i]
    for j in (i + 1)..<n {
      if curvatures[j] > value {
        largest = j
        value = curvatures[j]
      }
    }
    if largest != i {
      curvatures[largest] = curvatures[i]
      curvatures[i] = value
      for row in directions {
        let temporary = row[i]
        row[i] = row[largest]
        row[largest] = temporary
      }
    }
  }
  let minimum_curvature = curvatures[n - 1].max(small)
  {
    minimum_curvature,
    ill_conditioned: epsilon.sqrt() * curvatures[0] > minimum_curvature,
  }
}
