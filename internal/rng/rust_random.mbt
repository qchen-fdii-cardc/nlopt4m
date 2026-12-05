///|
pub struct RustChaCha8 {
  key : Array[UInt32]
  block : Array[UInt32]
  mut index : Int32
  mut counter : UInt64
}

///|
fn rotate_left32(x : UInt32, bits : Int32) -> UInt32 {
  (x << bits) | (x >> (32 - bits))
}

///|
pub fn rust_chacha8(seed : UInt64) -> RustChaCha8 {
  let mut state = seed
  let key = []
  for _ in 0..<8 {
    state = state * 6364136223846793005UL + 11634580027462260723UL
    let word = (((state >> 18) ^ state) >> 27).to_uint()
    let rotate = (state >> 59).to_int()
    key.push(
      if rotate == 0 {
        word
      } else {
        (word >> rotate) | (word << (32 - rotate))
      },
    )
  }
  { key, block: Array::make(16, 0U), index: 16, counter: 0UL, }
}

///|
fn chacha_quarter(
  words : Array[UInt32],
  a : Int32,
  b : Int32,
  c : Int32,
  d : Int32,
) -> Unit {
  words[a] += words[b]
  words[d] = rotate_left32(words[d] ^ words[a], 16)
  words[c] += words[d]
  words[b] = rotate_left32(words[b] ^ words[c], 12)
  words[a] += words[b]
  words[d] = rotate_left32(words[d] ^ words[a], 8)
  words[c] += words[d]
  words[b] = rotate_left32(words[b] ^ words[c], 7)
}

///|
fn RustChaCha8::refill(self : RustChaCha8) -> Unit {
  let initial : Array[UInt32] = [
    0x61707865U, 0x3320646eU, 0x79622d32U, 0x6b206574U,
  ]
  initial.append(self.key)
  initial.push(self.counter.to_uint())
  initial.push((self.counter >> 32).to_uint())
  initial.push(0U)
  initial.push(0U)
  let words = initial.copy()
  for _ in 0..<4 {
    chacha_quarter(words, 0, 4, 8, 12)
    chacha_quarter(words, 1, 5, 9, 13)
    chacha_quarter(words, 2, 6, 10, 14)
    chacha_quarter(words, 3, 7, 11, 15)
    chacha_quarter(words, 0, 5, 10, 15)
    chacha_quarter(words, 1, 6, 11, 12)
    chacha_quarter(words, 2, 7, 8, 13)
    chacha_quarter(words, 3, 4, 9, 14)
  }
  for i in 0..<16 {
    self.block[i] = words[i] + initial[i]
  }
  self.counter += 1UL
  self.index = 0
}

///|
fn RustChaCha8::next32(self : RustChaCha8) -> UInt32 {
  if self.index == 16 {
    self.refill()
  }
  let word = self.block[self.index]
  self.index += 1
  word
}

///|
pub fn RustChaCha8::uint64(self : RustChaCha8) -> UInt64 {
  let low = self.next32().to_uint64()
  let high = self.next32().to_uint64()
  low | (high << 32)
}

///|
pub fn RustChaCha8::double(self : RustChaCha8) -> Double {
  (self.uint64() >> 11).to_double() / 9007199254740992.0
}

///|
pub fn RustChaCha8::int(self : RustChaCha8, limit~ : Int32) -> Int32 {
  let range = limit.reinterpret_as_uint().to_uint64()
  let product = self.next32().to_uint64() * range
  let mut result = product >> 32
  let low = product.to_uint()
  let threshold = 0U - limit.reinterpret_as_uint()
  if low > threshold {
    let extra = (self.next32().to_uint64() * range) >> 32
    if low.to_uint64() + extra > 0xffffffffUL {
      result += 1UL
    }
  }
  result.to_int()
}
