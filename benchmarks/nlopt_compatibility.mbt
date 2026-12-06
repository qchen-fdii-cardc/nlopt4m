///|
/// Whether a problem supplies no bounds, a finite box, or partially
/// unbounded bounds. This classification does not validate bound values.
#derive(Debug, Eq)
pub(all) enum NloptProblemBounds {
  NoBounds
  FiniteBounds
  PartiallyUnbounded
}

///|
/// Coarse problem properties used to exclude clearly incompatible algorithms.
#derive(Debug, Eq)
pub(all) struct NloptProblemClass {
  dimension : Int32
  bounds : NloptProblemBounds
  inequalities : Bool
  equalities : Bool
}

///|
/// A candidate has passed only the catalog's coarse checks. It is not proof
/// that a particular NLopt build or problem can run the algorithm.
#derive(Debug, Eq)
pub(all) enum NloptCompatibility {
  Candidate
  NeedsSubsidiary
  Incompatible(String)
}

///|
/// Check nominal problem-class compatibility, without loading NLopt.
/// A subsidiary solver must be checked separately, including its constraints
/// for AUGLAG_EQ. The reference build and other algorithm-specific limits
/// must still be checked before running a candidate.
///
/// ```mbt check
/// test {
///   let catalog = @benchmarks.nlopt_catalog()
///   let direct = catalog.filter(a => a.id == "NLOPT_GN_DIRECT")[0]
///   let problem = @benchmarks.NloptProblemClass::{
///     dimension: 2,
///     bounds: NoBounds,
///     inequalities: false,
///     equalities: false,
///   }
///   assert_true(direct.assess(problem) is Incompatible(_))
/// }
/// ```
pub fn NloptAlgorithm::assess(
  self : NloptAlgorithm,
  problem : NloptProblemClass,
) -> NloptCompatibility {
  if problem.dimension < 1 {
    return Incompatible("dimension must be positive")
  }
  if self.build is LegacyUnavailable {
    return Incompatible("identifier has no implementation in NLopt 2.11.0")
  }
  if self.bounds is FiniteBox && !(problem.bounds is FiniteBounds) {
    return Incompatible("algorithm requires finite bounds")
  }
  if self.bounds is UnconstrainedOnly && !(problem.bounds is NoBounds) {
    return Incompatible("algorithm does not enforce bounds")
  }
  if problem.inequalities && self.constraints is NoNonlinearConstraints {
    return Incompatible("nonlinear inequalities are unsupported")
  }
  if problem.equalities &&
    (
      self.constraints is NoNonlinearConstraints ||
      self.constraints is Inequalities
    ) {
    return Incompatible("nonlinear equalities are unsupported")
  }
  if self.id == "NLOPT_GN_AGS" && problem.dimension > 10 {
    return Incompatible("NLopt AGS supports at most 10 dimensions")
  }
  if self.subsidiary {
    NeedsSubsidiary
  } else {
    Candidate
  }
}
