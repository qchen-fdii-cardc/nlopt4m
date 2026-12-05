///|
/// Recorded affine instance: base coordinates are
/// `reference + rotation * (x - reference - shift)`. When rotation is
/// disabled, the rotation matrix is empty.
#derive(Debug, Eq, ToJson)
pub(all) struct Transformation {
  version : Int32
  seed : UInt64
  shift_enabled : Bool
  rotation_enabled : Bool
  shift : Array[Double]
  rotation : Array[Array[Double]]
}

///|
fn instance_rng(seed : UInt64) -> @rng.RustChaCha8 {
  @rng.rust_chacha8(seed)
}

///|
fn instance_identity(problem : Problem, n : Int32) -> UInt64 {
  let mut identity = 0xcbf29ce484222325UL
  for character in problem.id() {
    identity = (identity ^ character.to_int().to_uint64()) * 0x100000001b3UL
  }
  for byte in n.to_uint64().to_le_bytes() {
    identity = (identity ^ byte.to_uint64()) * 0x100000001b3UL
  }
  identity
}

///|
fn random_rotation(
  n : Int32,
  random : @rng.RustChaCha8,
) -> Array[Array[Double]] raise BenchmarkError {
  let a = [ for _ in 0..<n => Array::make(n, 0.0) ]
  for j in 0..<n {
    for i in 0..<n {
      let u = 1.0 - random.double()
      let angle = 2.0 * @math.PI * random.double()
      a[i][j] = (-2.0 * @math.ln(u)).sqrt() * @math.cos(angle)
    }
  }
  let q = [
    for i in 0..<n => [ for j in 0..<n => if i == j { 1.0 } else { 0.0 } ]
  ]
  let mut determinant_sign = 1.0
  for k in 0..<n {
    let v = [ for i in k..<n => a[i][k] ]
    let length = v.fold(init=0.0, (sum, x) => sum + x * x).sqrt()
    if length <= 1.0e-14 || !length.is_finite() {
      raise BenchmarkError::InvalidInput(
        "random rotation is numerically singular",
      )
    }
    v[0] += if v[0] >= 0.0 { length } else { -length }
    let norm = v.fold(init=0.0, (sum, x) => sum + x * x).sqrt()
    for i in 0..<v.length() {
      v[i] /= norm
    }
    for j in k..<n {
      let mut dot = 0.0
      for i in 0..<v.length() {
        dot += v[i] * a[k + i][j]
      }
      for i in 0..<v.length() {
        a[k + i][j] -= 2.0 * v[i] * dot
      }
    }
    for i in 0..<n {
      let mut dot = 0.0
      for j in 0..<v.length() {
        dot += q[i][k + j] * v[j]
      }
      for j in 0..<v.length() {
        q[i][k + j] -= 2.0 * dot * v[j]
      }
    }
    determinant_sign = -determinant_sign
  }
  for j in 0..<n {
    if a[j][j] < 0.0 {
      for i in 0..<n {
        q[i][j] = -q[i][j]
      }
      determinant_sign = -determinant_sign
    }
  }
  if determinant_sign < 0.0 {
    for i in 0..<n {
      q[i][n - 1] = -q[i][n - 1]
    }
  }
  q
}

///|
/// Generate a recorded instance independently of solver seeds. Shifted
/// references are sampled in the central 60% of the original box. Rotations
/// are Gaussian-QR proper orthogonal matrices. The random inputs follow the
/// Rust benchmark stream; recorded coefficients remain authoritative for replay.
/// With both switches disabled, no transformation is needed.
///
/// ```mbt check
/// test {
///   let instance = @benchmarks.transformation(
///     Sphere,
///     17UL,
///     dimension=2,
///     shift=true,
///     rotate=true,
///   ).unwrap()
///   let record = @benchmarks.run(
///     Sphere,
///     Bfgs,
///     42UL,
///     dimension=2,
///     transformation=instance,
///   )
///   assert_true(record.hit_evaluation is Some(_))
/// }
/// ```
pub fn transformation(
  problem : Problem,
  seed : UInt64,
  dimension~ : Int32 = 4,
  shift~ : Bool = false,
  rotate~ : Bool = false,
) -> Transformation? raise BenchmarkError {
  let (n, lower, upper) = problem_parameters(problem, dimension)
  if !shift && !rotate {
    return None
  }
  let key = seed ^ instance_identity(problem, n)
  let shift_rng = instance_rng(key)
  let rotation_rng = instance_rng(key ^ 0xa0761d6478bd642fUL)
  let reference = reference_point(problem, n)
  let displacement = [
    for i in 0..<n => {
      if shift {
        lower +
        (0.2 + 0.6 * shift_rng.double()) * (upper - lower) -
        reference[i]
      } else {
        0.0
      }
    }
  ]
  Some({
    version: 1,
    seed,
    shift_enabled: shift,
    rotation_enabled: rotate,
    shift: displacement,
    rotation: if rotate {
      random_rotation(n, rotation_rng)
    } else {
      []
    },
  })
}

///|
fn validate_transformation(
  instance : Transformation,
  problem : Problem,
  n : Int32,
  lower : Double,
  upper : Double,
) -> Unit raise BenchmarkError {
  if instance.version != 1 ||
    (!instance.shift_enabled && !instance.rotation_enabled) ||
    instance.shift.length() != n ||
    instance.shift.any(v => !v.is_finite()) ||
    (!instance.shift_enabled && instance.shift.any(v => v != 0.0)) {
    raise BenchmarkError::InvalidInput("invalid benchmark transformation")
  }
  let reference = reference_point(problem, n)
  for i in 0..<n {
    let point = reference[i] + instance.shift[i]
    if !point.is_finite() || point < lower || point > upper {
      raise BenchmarkError::InvalidInput(
        "transformed reference is outside the box",
      )
    }
  }
  if !instance.rotation_enabled {
    if !instance.rotation.is_empty() {
      raise BenchmarkError::InvalidInput("disabled rotation must be empty")
    }
    return
  }
  if instance.rotation.length() != n ||
    instance.rotation.any(row => {
      row.length() != n || row.any(v => !v.is_finite())
    }) {
    raise BenchmarkError::InvalidInput("invalid rotation dimensions or entries")
  }
  let matrix = instance.rotation.map(row => row.copy())
  for i in 0..<n {
    for j in 0..<n {
      let mut dot = 0.0
      for k in 0..<n {
        dot += matrix[k][i] * matrix[k][j]
      }
      let expected = if i == j { 1.0 } else { 0.0 }
      if (dot - expected).abs() > 1.0e-10 {
        raise BenchmarkError::InvalidInput("rotation must be orthogonal")
      }
    }
  }
  let mut determinant = 1.0
  for k in 0..<n {
    let mut pivot = k
    for i in (k + 1)..<n {
      if matrix[i][k].abs() > matrix[pivot][k].abs() {
        pivot = i
      }
    }
    if matrix[pivot][k].abs() < 1.0e-14 {
      raise BenchmarkError::InvalidInput("rotation is singular")
    }
    if pivot != k {
      let row = matrix[k]
      matrix[k] = matrix[pivot]
      matrix[pivot] = row
      determinant = -determinant
    }
    let diagonal = matrix[k][k]
    determinant *= diagonal
    for i in (k + 1)..<n {
      let factor = matrix[i][k] / diagonal
      for j in (k + 1)..<n {
        matrix[i][j] -= factor * matrix[k][j]
      }
    }
  }
  if (determinant - 1.0).abs() > 1.0e-10 {
    raise BenchmarkError::InvalidInput("rotation must have determinant +1")
  }
}

///|
fn instance_point(
  problem : Problem,
  instance : Transformation,
  x : ArrayView[Double],
) -> Array[Double] {
  if !instance.rotation_enabled {
    return [ for i in 0..<x.length() => x[i] - instance.shift[i] ]
  }
  let reference = reference_point(problem, x.length())
  let displacement = [
    for i in 0..<x.length() => x[i] - reference[i] - instance.shift[i]
  ]
  [
    for i in 0..<x.length() => {
      let mut value = reference[i]
      for j in 0..<x.length() {
        value += instance.rotation[i][j] * displacement[j]
      }
      value
    }
  ]
}

///|
fn instance_gradient(
  instance : Transformation,
  gradient : ArrayView[Double],
) -> Array[Double] {
  if !instance.rotation_enabled {
    return gradient.to_owned()
  }
  [
    for j in 0..<gradient.length() => {
      let mut value = 0.0
      for i in 0..<gradient.length() {
        value += instance.rotation[i][j] * gradient[i]
      }
      value
    }
  ]
}
