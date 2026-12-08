// The MIT License (MIT)
//
// Copyright (c) 2018 Sovrasov V.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

///|
// Adapted from NLopt 2.11.0 src/algs/ags/evolvent.cc, mapd key=1.
fn ags_evolvent_node(
  digit : Int32,
  dimension : Int32,
  count : Int32,
) -> (Int32, Int32, Array[Int32], Array[Int32]) {
  let last = dimension - 1
  let u = Array::make(dimension, -1)
  let v = Array::make(dimension, -1)
  let mut axis = last
  let mut orientation = 0
  if digit == count - 1 {
    u[0] = 1
    v[0] = 1
    v[last] = 1
  } else if digit != 0 {
    let mut remaining = digit
    let mut divisor = count
    let mut previous = -1
    for i in 0..<dimension {
      divisor /= 2
      let next = if remaining >= divisor {
        if remaining == divisor && remaining != 1 {
          axis = i
          orientation = -1
        }
        remaining -= divisor
        1
      } else {
        if remaining == divisor - 1 && remaining != 0 {
          axis = i
          orientation = 1
        }
        -1
      }
      let sign = -previous * next
      u[i] = sign
      v[i] = sign
      previous = next
    }
    v[axis] *= orientation
    v[last] = -v[last]
  }
  (axis, orientation, u, v)
}

///|
fn ags_evolvent(
  x : Double,
  dimension : Int32,
  density : Int32,
) -> Array[Double] {
  if dimension == 0 {
    return []
  }
  if dimension == 1 {
    return [x]
  }
  let count = 1 << dimension
  let signs = Array::make(dimension, 1)
  let image = Array::make(dimension, 0.5)
  let mut remaining = x
  let mut radius = 0.5
  let mut axis = 0
  for _ in 0..<density {
    let digit = if x == 1.0 {
      remaining = 0.0
      count - 1
    } else {
      remaining *= count.to_double()
      let digit = remaining.to_int()
      remaining -= digit.to_double()
      digit
    }
    let (next_axis, _, u, v) = ags_evolvent_node(digit, dimension, count)
    let u0 = u[0]
    u[0] = u[axis]
    u[axis] = u0
    let v0 = v[0]
    v[0] = v[axis]
    v[axis] = v0
    let new_axis = if next_axis == 0 {
      axis
    } else if next_axis == axis {
      0
    } else {
      next_axis
    }
    radius *= 0.5
    axis = new_axis
    for i in 0..<dimension {
      u[i] *= signs[i]
      signs[i] = -v[i] * signs[i]
      image[i] += radius * u[i].to_double()
    }
  }
  image
}
