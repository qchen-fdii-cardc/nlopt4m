// Adapted from NLopt 2.11.0 src/algs/bobyqa/bobyqa.c.
// The corresponding MIT notices are reproduced in THIRD_PARTY_NOTICES.

///|
pub(all) struct ReplacementCandidate {
  index : Int32?
  denominator : Double?
  scaled_denominator : Double
  largest_weight : Double
  unstable : Bool
}

///|
/// Select the interpolation point to replace using BOBYQA's denominator
/// criterion. Excluding the current best is required before evaluation; after
/// an improving trial, pass the trial point and include every point. An
/// unstable pre-evaluation choice calls for rescue; an unstable improved-trial
/// choice calls for retaining the earlier selection.
pub fn replacement_candidate(
  model : LagrangeModel,
  values : LagrangeValues,
  reference_point : ArrayView[Double],
  radius : Double,
  exclude_best~ : Bool,
) -> ReplacementCandidate raise @common.OptimizeError {
  validate_lagrange(model)
  let n = model.point.length()
  let npt = model.points[0].length()
  if reference_point.length() != n ||
    reference_point.any(x => !x.is_finite()) ||
    values.weights.length() != npt + n ||
    values.weights.any(x => !x.is_finite()) ||
    !values.beta.is_finite() ||
    !radius.is_finite() ||
    radius <= 0.0 {
    raise @common.OptimizeError::InvalidInput(
      "invalid BOBYQA replacement selection",
    )
  }
  let radius_sq = radius * radius
  if !radius_sq.is_finite() || radius_sq == 0.0 {
    raise @common.OptimizeError::NumericalFailure(
      "BOBYQA replacement radius overflow",
    )
  }
  let mut scaled_denominator = 0.0
  let mut largest_weight = 0.0
  let mut selected : Int32? = None
  let mut denominator : Double? = None
  for k in 0..<npt {
    if exclude_best && k == model.best {
      continue
    }
    let mut diagonal = 0.0
    for column in model.zmat {
      diagonal += column[k] * column[k]
    }
    let weight_sq = values.weights[k] * values.weights[k]
    let den = values.beta * diagonal + weight_sq
    let mut distance_sq = 0.0
    for j in 0..<n {
      let difference = model.points[j][k] - reference_point[j]
      distance_sq += difference * difference
    }
    let ratio = distance_sq / radius_sq
    let scale = 1.0.max(ratio * ratio)
    let scaled = scale * den
    let weighted = scale * weight_sq
    check_lagrange_values([
      diagonal, weight_sq, den, distance_sq, ratio, scale, scaled, weighted,
    ])
    if scaled > scaled_denominator {
      scaled_denominator = scaled
      selected = Some(k)
      denominator = Some(den)
    }
    largest_weight = largest_weight.max(weighted)
  }
  {
    index: selected,
    denominator,
    scaled_denominator,
    largest_weight,
    unstable: scaled_denominator <= 0.5 * largest_weight,
  }
}
