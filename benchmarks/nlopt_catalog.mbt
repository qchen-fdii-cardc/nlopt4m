///|
/// Derivative requirements of an NLopt algorithm or its subsidiary solver.
#derive(Debug, Eq, ToJson)
pub(all) enum NloptDerivative {
  ValueOnly
  Gradient
  Subsidiary
}

///|
/// Bound domains accepted by the reference algorithm.
/// `UnconstrainedOnly` means that the algorithm does not enforce bounds.
#derive(Debug, Eq, ToJson)
pub(all) enum NloptBounds {
  FiniteBox
  UnconstrainedOrBox
  UnconstrainedOnly
  Subsidiary
}

///|
/// Nonlinear constraint support. `SubsidiaryInequalities` means equalities
/// are penalized by AUGLAG_EQ while inequalities are passed to its subsolver.
#derive(Debug, Eq, ToJson)
pub(all) enum NloptConstraints {
  NoNonlinearConstraints
  Inequalities
  EqualitiesAndInequalities
  SubsidiaryInequalities
}

///|
/// Reference build dependency, not a runtime availability check.
#derive(Debug, Eq, ToJson)
pub(all) enum NloptBuildRequirement {
  Standard
  Cxx
  Luksan
  LegacyUnavailable
}

///|
/// Current relation to nlopt4m. Related methods are not NLopt equivalents.
#derive(Debug, Eq, ToJson)
pub(all) enum NloptAlignment {
  Missing
  Related
}

///|
/// An algorithm in the pinned NLopt 2.11.0 header. The catalog describes
/// nominal capabilities, not actual availability in a particular build.
#derive(Debug, Eq, ToJson)
pub(all) struct NloptAlgorithm {
  id : String
  derivative : NloptDerivative
  bounds : NloptBounds
  constraints : NloptConstraints
  subsidiary : Bool
  build : NloptBuildRequirement
  alignment : NloptAlignment
  related_solver : String?
}

///|
fn add_nlopt_family(
  catalog : Array[NloptAlgorithm],
  ids : ArrayView[String],
  derivative : NloptDerivative,
  bounds : NloptBounds,
  constraints : NloptConstraints,
  subsidiary : Bool,
  build : NloptBuildRequirement,
  related_solver : String?,
) -> Unit {
  for id in ids {
    catalog.push({
      id,
      derivative,
      bounds,
      constraints,
      subsidiary,
      build,
      alignment: if related_solver is Some(_) {
        Related
      } else {
        Missing
      },
      related_solver,
    })
  }
}

///|
/// Inventory of every algorithm identifier in the NLopt 2.11.0 header.
/// Each call returns a fresh array. `related_solver` identifies only an
/// independently implemented family, not behavioral parity.
///
/// ```mbt check
/// test {
///   let algorithms = @benchmarks.nlopt_catalog()
///   assert_eq(algorithms.length(), 44)
///   assert_true(algorithms.any(a => a.id == "NLOPT_LN_COBYLA"))
/// }
/// ```
pub fn nlopt_catalog() -> Array[NloptAlgorithm] {
  let algorithms : Array[NloptAlgorithm] = []
  add_nlopt_family(
    algorithms,
    ["NLOPT_GN_DIRECT"],
    ValueOnly,
    FiniteBox,
    NoNonlinearConstraints,
    false,
    Standard,
    Some("search.nlopt_gn_direct"),
  )
  add_nlopt_family(
    algorithms,
    ["NLOPT_GN_DIRECT_NOSCAL"],
    ValueOnly,
    FiniteBox,
    NoNonlinearConstraints,
    false,
    Standard,
    Some("search.nlopt_gn_direct_noscal"),
  )
  add_nlopt_family(
    algorithms,
    ["NLOPT_GN_DIRECT_L"],
    ValueOnly,
    FiniteBox,
    NoNonlinearConstraints,
    false,
    Standard,
    Some("search.nlopt_gn_direct_l"),
  )
  add_nlopt_family(
    algorithms,
    ["NLOPT_GN_DIRECT_L_NOSCAL"],
    ValueOnly,
    FiniteBox,
    NoNonlinearConstraints,
    false,
    Standard,
    Some("search.nlopt_gn_direct_l_noscal"),
  )
  add_nlopt_family(
    algorithms,
    ["NLOPT_GN_DIRECT_L_RAND"],
    ValueOnly,
    FiniteBox,
    NoNonlinearConstraints,
    false,
    Standard,
    Some("search.nlopt_gn_direct_l_rand"),
  )
  add_nlopt_family(
    algorithms,
    ["NLOPT_GN_DIRECT_L_RAND_NOSCAL"],
    ValueOnly,
    FiniteBox,
    NoNonlinearConstraints,
    false,
    Standard,
    Some("search.nlopt_gn_direct_l_rand_noscal"),
  )
  add_nlopt_family(
    algorithms,
    ["NLOPT_GN_CRS2_LM"],
    ValueOnly,
    FiniteBox,
    NoNonlinearConstraints,
    false,
    Standard,
    Some("search.nlopt_gn_crs2_lm"),
  )
  add_nlopt_family(
    algorithms,
    ["NLOPT_GN_ESCH"],
    ValueOnly,
    FiniteBox,
    NoNonlinearConstraints,
    false,
    Standard,
    Some("search.nlopt_gn_esch"),
  )
  add_nlopt_family(
    algorithms,
    ["NLOPT_GN_ORIG_DIRECT"],
    ValueOnly,
    FiniteBox,
    Inequalities,
    false,
    Standard,
    Some("search.nlopt_gn_orig_direct"),
  )
  add_nlopt_family(
    algorithms,
    ["NLOPT_GN_ORIG_DIRECT_L"],
    ValueOnly,
    FiniteBox,
    Inequalities,
    false,
    Standard,
    Some("search.nlopt_gn_orig_direct_l"),
  )
  add_nlopt_family(
    algorithms,
    ["NLOPT_GD_STOGO"],
    Gradient,
    FiniteBox,
    NoNonlinearConstraints,
    false,
    Cxx,
    Some("search.nlopt_gd_stogo"),
  )
  add_nlopt_family(
    algorithms,
    ["NLOPT_GD_STOGO_RAND"],
    Gradient,
    FiniteBox,
    NoNonlinearConstraints,
    false,
    Cxx,
    Some("search.nlopt_gd_stogo_rand"),
  )
  add_nlopt_family(
    algorithms,
    ["NLOPT_GN_AGS"],
    ValueOnly,
    FiniteBox,
    Inequalities,
    false,
    Cxx,
    Some("search.nlopt_gn_ags"),
  )
  add_nlopt_family(
    algorithms,
    ["NLOPT_GN_ISRES"],
    ValueOnly,
    FiniteBox,
    EqualitiesAndInequalities,
    false,
    Standard,
    Some("search.nlopt_gn_isres"),
  )
  add_nlopt_family(
    algorithms,
    ["NLOPT_GN_MLSL", "NLOPT_G_MLSL"],
    Subsidiary,
    FiniteBox,
    NoNonlinearConstraints,
    true,
    Standard,
    Some("search.nlopt_gn_mlsl"),
  )
  add_nlopt_family(
    algorithms,
    ["NLOPT_GN_MLSL_LDS", "NLOPT_G_MLSL_LDS"],
    Subsidiary,
    FiniteBox,
    NoNonlinearConstraints,
    true,
    Standard,
    Some("search.nlopt_gn_mlsl_lds"),
  )
  add_nlopt_family(
    algorithms,
    ["NLOPT_GD_MLSL"],
    Subsidiary,
    FiniteBox,
    NoNonlinearConstraints,
    true,
    Standard,
    Some("search.nlopt_gd_mlsl"),
  )
  add_nlopt_family(
    algorithms,
    ["NLOPT_GD_MLSL_LDS"],
    Subsidiary,
    FiniteBox,
    NoNonlinearConstraints,
    true,
    Standard,
    Some("search.nlopt_gd_mlsl_lds"),
  )
  // Deferred: the Luksan-backed identifiers below have no NLopt-equivalent
  // implementation here. Related solvers are comparison baselines only.
  // Luksan's LGPL terms and source notices must be addressed before a port;
  // NLOPT_LD_LBFGS_NOCEDAL is unavailable in the pinned reference build.
  add_nlopt_family(
    algorithms,
    ["NLOPT_LD_LBFGS"],
    Gradient,
    UnconstrainedOrBox,
    NoNonlinearConstraints,
    false,
    Luksan,
    Some("local.minimize/Lbfgs"),
  )
  add_nlopt_family(
    algorithms,
    ["NLOPT_LD_LBFGS_NOCEDAL"],
    Gradient,
    UnconstrainedOrBox,
    NoNonlinearConstraints,
    false,
    LegacyUnavailable,
    Some("local.minimize/Lbfgs"),
  )
  add_nlopt_family(
    algorithms,
    ["NLOPT_LD_VAR1", "NLOPT_LD_VAR2"],
    Gradient,
    UnconstrainedOrBox,
    NoNonlinearConstraints,
    false,
    Luksan,
    Some("local.minimize"),
  )
  add_nlopt_family(
    algorithms,
    [
      "NLOPT_LD_TNEWTON", "NLOPT_LD_TNEWTON_RESTART", "NLOPT_LD_TNEWTON_PRECOND",
      "NLOPT_LD_TNEWTON_PRECOND_RESTART",
    ],
    Gradient,
    UnconstrainedOrBox,
    NoNonlinearConstraints,
    false,
    Luksan,
    Some("local.newton_cg"),
  )
  add_nlopt_family(
    algorithms,
    ["NLOPT_LD_MMA"],
    Gradient,
    UnconstrainedOrBox,
    Inequalities,
    false,
    Standard,
    Some("constrained.nlopt_ld_mma"),
  )
  add_nlopt_family(
    algorithms,
    ["NLOPT_LD_CCSAQ"],
    Gradient,
    UnconstrainedOrBox,
    Inequalities,
    false,
    Standard,
    Some("constrained.nlopt_ld_ccsaq"),
  )
  add_nlopt_family(
    algorithms,
    ["NLOPT_LD_SLSQP"],
    Gradient,
    UnconstrainedOrBox,
    EqualitiesAndInequalities,
    false,
    Standard,
    Some("constrained.nlopt_ld_slsqp"),
  )
  add_nlopt_family(
    algorithms,
    ["NLOPT_LN_COBYLA"],
    ValueOnly,
    UnconstrainedOrBox,
    EqualitiesAndInequalities,
    false,
    Standard,
    Some("search.nlopt_ln_cobyla"),
  )
  add_nlopt_family(
    algorithms,
    ["NLOPT_LN_NEWUOA"],
    ValueOnly,
    UnconstrainedOnly,
    NoNonlinearConstraints,
    false,
    Standard,
    Some("search.nlopt_ln_newuoa"),
  )
  add_nlopt_family(
    algorithms,
    ["NLOPT_LN_PRAXIS"],
    ValueOnly,
    UnconstrainedOrBox,
    NoNonlinearConstraints,
    false,
    Standard,
    Some("search.nlopt_ln_praxis"),
  )
  add_nlopt_family(
    algorithms,
    ["NLOPT_LN_NEWUOA_BOUND"],
    ValueOnly,
    UnconstrainedOrBox,
    NoNonlinearConstraints,
    false,
    Standard,
    Some("search.nlopt_ln_newuoa_bound"),
  )
  add_nlopt_family(
    algorithms,
    ["NLOPT_LN_BOBYQA"],
    ValueOnly,
    UnconstrainedOrBox,
    NoNonlinearConstraints,
    false,
    Standard,
    Some("search.nlopt_ln_bobyqa"),
  )
  add_nlopt_family(
    algorithms,
    ["NLOPT_LN_SBPLX"],
    ValueOnly,
    UnconstrainedOrBox,
    NoNonlinearConstraints,
    false,
    Standard,
    Some("search.nlopt_ln_sbplx"),
  )
  add_nlopt_family(
    algorithms,
    ["NLOPT_LN_NELDERMEAD"],
    ValueOnly,
    UnconstrainedOrBox,
    NoNonlinearConstraints,
    false,
    Standard,
    Some("search.nlopt_ln_neldermead"),
  )
  add_nlopt_family(
    algorithms,
    ["NLOPT_LN_AUGLAG", "NLOPT_AUGLAG"],
    Subsidiary,
    Subsidiary,
    EqualitiesAndInequalities,
    true,
    Standard,
    Some("search.nlopt_auglag"),
  )
  add_nlopt_family(
    algorithms,
    ["NLOPT_LD_AUGLAG"],
    Subsidiary,
    Subsidiary,
    EqualitiesAndInequalities,
    true,
    Standard,
    Some("search.nlopt_ld_auglag"),
  )
  add_nlopt_family(
    algorithms,
    ["NLOPT_LN_AUGLAG_EQ", "NLOPT_AUGLAG_EQ"],
    Subsidiary,
    Subsidiary,
    SubsidiaryInequalities,
    true,
    Standard,
    Some("search.nlopt_auglag_eq"),
  )
  add_nlopt_family(
    algorithms,
    ["NLOPT_LD_AUGLAG_EQ"],
    Subsidiary,
    Subsidiary,
    SubsidiaryInequalities,
    true,
    Standard,
    Some("search.nlopt_ld_auglag_eq"),
  )
  algorithms
}
