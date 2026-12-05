///|
fn external_pattern(
  objective : (ArrayView[Double]) -> Double raise,
  dimension : Int32,
  lower : Double,
  upper : Double,
  budget : Int32,
  target_value : Double?,
) -> @nlopt4m.SearchSolution raise {
  let context = @nlopt4m.EvaluationContext::new(
    objective,
    dimension,
    max_evaluations=budget,
    target_value?,
  )
  let width = upper - lower
  let mut point = Array::make(dimension, lower + 0.5 * width)
  ignore(context.evaluate(point[:]))
  let mut step = 0.5
  let mut iterations = 0
  while step > 1.0e-7 && context.stop_reason() is None {
    let before = context.best().unwrap().value
    for i in 0..<dimension {
      if width != 0.0 {
        for sign in [-1.0, 1.0] {
          if context.stop_reason() is Some(_) {
            break
          }
          let trial = point.copy()
          trial[i] = (trial[i] + sign * step * width).clamp(
            min=lower,
            max=upper,
          )
          ignore(
            context.evaluate(trial[:]) catch {
              error => raise context.failure(error)
            },
          )
        }
      }
    }
    let best = context.best().unwrap()
    point = best.x
    if best.value >= before {
      step *= 0.5
    }
    iterations += 1
  }
  let best = context.best().unwrap()
  {
    x: best.x,
    value: best.value,
    evaluations: context.evaluations(),
    iterations,
    termination: context.stop_reason().unwrap_or(Stagnated),
  }
}
