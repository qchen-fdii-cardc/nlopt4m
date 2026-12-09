// Adapted from NLopt 2.11.0 src/algs/stogo/global.cc and tools.h.
// Copyright (c) 1998 S. Zertchaninov and K. Madsen.
// The MIT license notice is reproduced in THIRD_PARTY_NOTICES.

///|
fn box_minimum(box : Box) -> Double {
  let mut best = 1.7976931348623157e308
  for trial in box.trials {
    best = best.min(trial.value)
  }
  best
}

///|
fn heap_push(heap : Array[Box], box : Box) -> Unit {
  let value = box_minimum(box)
  heap.push(box)
  let mut index = heap.length() - 1
  while index > 0 {
    let parent = (index - 1) / 2
    if !(box_minimum(heap[parent]) > value) {
      break
    }
    heap[index] = heap[parent]
    index = parent
  }
  heap[index] = box
}

///|
fn heap_pop(heap : Array[Box]) -> Box {
  let first = heap[0]
  guard heap.pop() is Some(last) else { abort("empty StoGO queue") }
  if !heap.is_empty() {
    let mut index = 0
    while 2 * index + 1 < heap.length() {
      let left = 2 * index + 1
      let right = left + 1
      let child = if right < heap.length() &&
        !(box_minimum(heap[right]) > box_minimum(heap[left])) {
        right
      } else {
        left
      }
      heap[index] = heap[child]
      index = child
    }
    let value = box_minimum(last)
    while index > 0 {
      let parent = (index - 1) / 2
      if !(box_minimum(heap[parent]) > value) {
        break
      }
      heap[index] = heap[parent]
      index = parent
    }
    heap[index] = last
  }
  first
}
