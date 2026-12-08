// Adapted from NLopt 2.11.0 src/algs/esch/esch.c.
// Copyright (c) 2008-2013 Carlos Henrique da Silva Santos.
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in
// all copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN
// THE SOFTWARE.

///|
/// Why an NLopt-derived ESCH search stopped.
#derive(Debug, Eq)
pub(all) enum NloptEschTermination {
  StopValue
  FixedDomain
  IterationLimit
  EvaluationLimit
}

///|
/// Best point evaluated by an NLopt-derived ESCH search.
#derive(Debug)
pub(all) struct NloptEschSolution {
  x : Array[Double]
  value : Double
  generations : Int32
  evaluations : Int32
  termination : NloptEschTermination
}

///|
fn nlopt_esch_coordinate(
  random : @rng.NloptMt19937,
  low : Double,
  high : Double,
) -> Double {
  let mut cauchy = 0.0
  for ;; {
    let uniform = random.uniform(lower=0.0, upper=1.0)
    cauchy = @math.tan((uniform - 0.5) * 3.14159265358979323846)
    if cauchy >= -5.0 && cauchy <= 5.0 {
      break
    }
  }
  let shifted = if cauchy < 0.0 { -cauchy } else { cauchy + 5.0 }
  low + (high - low) * (shifted / 10.0)
}

///|
/// NLopt 2.11.0-derived `NLOPT_GN_ESCH`, separate from `esch`.
/// The low 32 bits of `seed` initialize a private NLopt MT19937 stream.
/// `population_size` controls parents; offspring count is 1.5 times that
/// number rounded down. Zero selects NLopt's defaults of 40 and 60.
/// `max_generations` is an additional nlopt4m limit. NLopt ESCH does not
/// use function or coordinate tolerances; time limits and cancellation are
/// unsupported here. Equal-fitness sorting may vary across implementations.
///
/// ```mbt check
/// test {
///   let result = @search.nlopt_gn_esch(
///     x => x[0] * x[0],
///     [0.8],
///     [-1.0],
///     [1.0],
///     seed=42UL,
///     max_evaluations=100,
///   )
///   assert_true(result.value <= 0.64)
/// }
/// ```
pub fn nlopt_gn_esch(
  objective : (ArrayView[Double]) -> Double raise,
  initial : ArrayView[Double],
  lower : ArrayView[Double],
  upper : ArrayView[Double],
  seed~ : UInt64,
  population_size~ : Int32 = 0,
  max_generations~ : Int32 = 10000,
  max_evaluations~ : Int32 = 10000,
  target_value? : Double,
) -> NloptEschSolution raise {
  validate_search_limits(max_generations, max_evaluations, target_value)
  let (lo, hi, widths) = validate_box(initial, lower, upper)
  let axes = [ for i in 0..<widths.length() if widths[i] > 0.0 => i ]
  let n = axes.length()
  if population_size < 0 || population_size > 1431655764 {
    raise OptimizeError::InvalidInput("invalid ESCH population size")
  }
  let parent_count = if population_size == 0 { 40 } else { population_size }
  let offspring_count = if population_size == 0 {
    60
  } else {
    population_size + population_size / 2
  }
  if n > 0 &&
    (
      parent_count > 2147483647 - offspring_count ||
      offspring_count > 2147483647 / n
    ) {
    raise OptimizeError::InvalidInput("invalid ESCH population size")
  }
  if n == 0 {
    return {
      x: initial.to_owned(),
      value: value_only(objective, initial),
      generations: 0,
      evaluations: 1,
      termination: FixedDomain,
    }
  }
  let random = @rng.nlopt_mt19937(seed)
  let parents : Array[EschIndividual] = []
  for _ in 0..<parent_count {
    let point = initial.to_owned()
    for axis in axes {
      point[axis] = nlopt_esch_coordinate(random, lo[axis], hi[axis])
    }
    parents.push({ x: point, value: 0.0, })
  }
  parents[0] = { x: initial.to_owned(), value: 0.0, }
  let offspring : Array[Array[Double]] = []
  for _ in 0..<offspring_count {
    let point = initial.to_owned()
    for axis in axes {
      point[axis] = nlopt_esch_coordinate(random, lo[axis], hi[axis])
    }
    offspring.push(point)
  }
  let mut best = initial.to_owned()
  let mut best_value = 0.0
  let mut evaluations = 0
  let mut generations = 0
  let mut termination : NloptEschTermination = IterationLimit
  let mut stopped = false
  for i in 0..<parent_count {
    let value = value_only(objective, parents[i].x[:])
    if evaluations == 0 || value < best_value {
      best = parents[i].x.copy()
      best_value = value
    }
    evaluations += 1
    parents[i] = { x: parents[i].x, value, }
    if target_value is Some(target) && best_value < target {
      termination = StopValue
      stopped = true
      break
    }
    if evaluations >= max_evaluations {
      termination = EvaluationLimit
      stopped = true
      break
    }
  }
  while !stopped && generations < max_generations {
    for child in offspring {
      let first = parents[random.int(limit=parent_count)].x
      let second = parents[random.int(limit=parent_count)].x
      let crossover = random.int(limit=n)
      for i, axis in axes {
        child[axis] = if i < crossover { first[axis] } else { second[axis] }
      }
    }
    let mutations = (offspring_count * n / 10).max(1)
    for _ in 0..<mutations {
      let child = random.int(limit=offspring_count)
      let axis = axes[random.int(limit=n)]
      offspring[child][axis] = nlopt_esch_coordinate(random, lo[axis], hi[axis])
    }
    let candidates = parents.copy()
    for child in offspring {
      let value = value_only(objective, child[:])
      evaluations += 1
      if value < best_value {
        best = child.copy()
        best_value = value
      }
      if target_value is Some(target) && best_value < target {
        termination = StopValue
        stopped = true
        break
      }
      if evaluations >= max_evaluations {
        termination = EvaluationLimit
        stopped = true
        break
      }
      candidates.push({ x: child, value, })
    }
    if !stopped {
      candidates.sort_by((a, b) => a.value.compare(b.value))
      parents.clear()
      for i in 0..<parent_count {
        parents.push(candidates[i])
      }
      // NLopt recycles the remaining individuals as offspring buffers.
      offspring.clear()
      for i in parent_count..<candidates.length() {
        offspring.push(candidates[i].x)
      }
      generations += 1
    }
  }
  { x: best, value: best_value, generations, evaluations, termination, }
}
