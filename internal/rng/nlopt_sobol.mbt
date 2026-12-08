// Adapted from NLopt 2.11.0 src/util/sobolseq.c.
// The NLopt MIT license is reproduced in THIRD_PARTY_NOTICES.

///|
/// Sobol generator matching the pinned NLopt direction table.
pub struct NloptSobol {
  directions : Array[Array[UInt32]]
  state : Array[UInt32]
  mut index : UInt32
}

///|
/// Create a Sobol generator for 1 through 1111 dimensions.
pub fn nlopt_sobol(dimension : Int32) -> NloptSobol? {
  if dimension < 1 || dimension > 1111 {
    return None
  }
  let directions : Array[Array[UInt32]] = []
  for i in 0..<dimension {
    let m : Array[UInt32] = Array::make(32, 1)
    if i > 0 {
      let polynomial = nlopt_sobol_polynomials[i - 1]
      let mut a = polynomial
      let mut degree = -1
      while a != 0 {
        degree += 1
        a = a >> 1
      }
      for j in 0..<degree {
        m[j] = nlopt_sobol_initial[j][i - 1]
      }
      for j in degree..<32 {
        a = polynomial
        m[j] = m[j - degree]
        for k in 0..<degree {
          m[j] = m[j] ^ (((a & 1) * m[j - degree + k]) << (degree - k))
          a = a >> 1
        }
      }
    }
    for j in 0..<32 {
      m[j] = m[j] << (31 - j)
    }
    directions.push(m)
  }
  Some({ directions, state: Array::make(dimension, 0), index: 0, })
}

///|
/// Initialize at NLopt's skipped power-of-two prefix.
pub fn NloptSobol::skip_initial(
  self : NloptSobol,
  anticipated : UInt32,
) -> Unit {
  let mut count : UInt32 = 1
  while count < 0x80000000 && count * 2 < anticipated {
    count *= 2
  }
  let gray = count ^ (count >> 1)
  for i in 0..<self.state.length() {
    let mut value : UInt32 = 0
    for bit in 0..<32 {
      if (gray & (1U << bit)) != 0 {
        value = value ^ self.directions[i][bit]
      }
    }
    self.state[i] = value
  }
  self.index = count
}

///|
/// Produce the next unit-cube point, falling back to NLopt's random stream
/// after its 32-bit sequence is exhausted.
pub fn NloptSobol::next(
  self : NloptSobol,
  random : NloptMt19937,
) -> Array[Double] {
  if self.index == 0xffffffffU {
    return [
      for _ in 0..<self.state.length() => random.uniform(lower=0.0, upper=1.0)
    ]
  }
  let mut trailing = self.index
  let mut bit = 0
  while (trailing & 1) != 0 {
    bit += 1
    trailing = trailing >> 1
  }
  self.index += 1
  [
    for i in 0..<self.state.length() => {
      self.state[i] = self.state[i] ^ self.directions[i][bit]
      self.state[i].to_double() * (1.0 / 4294967296.0)
    }
  ]
}
