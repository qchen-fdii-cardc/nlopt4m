// Adapted from NLopt 2.11.0 src/util/mt19937ar.c.
// Copyright (C) 1997 - 2002, Makoto Matsumoto and Takuji Nishimura.
// All rights reserved.
//
// Redistribution and use in source and binary forms, with or without
// modification, are permitted provided that the following conditions are met:
//
// 1. Redistributions of source code must retain the above copyright notice,
//    this list of conditions and the following disclaimer.
// 2. Redistributions in binary form must reproduce the above copyright notice,
//    this list of conditions and the following disclaimer in the documentation
//    and/or other materials provided with the distribution.
// 3. The names of its contributors may not be used to endorse or promote
//    products derived from this software without specific prior written
//    permission.
//
// THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS
// "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT
// LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS
// FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE
// COPYRIGHT OWNER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT,
// INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES
// (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR
// SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION)
// HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT,
// STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
// ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED
// OF THE POSSIBILITY OF SUCH DAMAGE.

///|
pub struct NloptMt19937 {
  state : Array[UInt32]
  mut index : Int32
}

///|
pub fn nlopt_mt19937(seed : UInt64) -> NloptMt19937 {
  let state = Array::make(624, 0U)
  state[0] = seed.to_uint()
  for i in 1..<624 {
    let previous = state[i - 1]
    state[i] = 1812433253U * (previous ^ (previous >> 30)) +
      i.reinterpret_as_uint()
  }
  { state, index: 624, }
}

///|
fn NloptMt19937::next32(self : NloptMt19937) -> UInt32 {
  if self.index >= 624 {
    for i in 0..<624 {
      let next = if i == 623 { 0 } else { i + 1 }
      let source = if i < 227 { i + 397 } else { i - 227 }
      let y = (self.state[i] & 0x80000000U) | (self.state[next] & 0x7fffffffU)
      let odd = if (y & 1U) != 0U { 0x9908b0dfU } else { 0U }
      self.state[i] = self.state[source] ^ (y >> 1) ^ odd
    }
    self.index = 0
  }
  let mut y = self.state[self.index]
  self.index += 1
  y = y ^ (y >> 11)
  y = y ^ ((y << 7) & 0x9d2c5680U)
  y = y ^ ((y << 15) & 0xefc60000U)
  y = y ^ (y >> 18)
  y
}

///|
pub fn NloptMt19937::int(self : NloptMt19937, limit~ : Int32) -> Int32 {
  guard limit > 0 else { abort("NLopt random limit must be positive") }
  (self.next32() % limit.reinterpret_as_uint()).reinterpret_as_int()
}

///|
pub fn NloptMt19937::uniform(
  self : NloptMt19937,
  lower~ : Double,
  upper~ : Double,
) -> Double {
  let a = (self.next32() >> 5).to_double()
  let b = (self.next32() >> 6).to_double()
  lower + (upper - lower) * ((a * 67108864.0 + b) * (1.0 / 9007199254740992.0))
}

///|
pub fn NloptMt19937::normal(self : NloptMt19937) -> Double {
  for ;; {
    let a = self.uniform(lower=-1.0, upper=1.0)
    let b = self.uniform(lower=-1.0, upper=1.0)
    let s = a * a + b * b
    if s < 1.0 {
      return if s == 0.0 { 0.0 } else { a * (-2.0 * @math.ln(s) / s).sqrt() }
    }
  }
}
