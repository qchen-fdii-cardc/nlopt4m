///|
pub using @common {
  type OptimizeError,
  type Solution,
  type Termination,
  type Tolerance,
}

///|
pub using @scalar {
  minimize_scalar,
  type ScalarMethod,
  type ScalarSolution,
  type ScalarTermination,
}

///|
pub using @line_search {armijo, strong_wolfe, type ArmijoStep, type WolfeStep}

///|
pub using @search {
  ags,
  stogo,
  stogo_rand,
  praxis,
  praxis_bounded,
  direct,
  nlopt_gn_direct,
  nlopt_gn_direct_l,
  nlopt_gn_direct_l_rand,
  nlopt_gn_direct_noscal,
  nlopt_gn_direct_l_noscal,
  nlopt_gn_direct_l_rand_noscal,
  nlopt_gn_crs2_lm,
  nlopt_gn_esch,
  nlopt_gn_isres,
  nlopt_auglag,
  nlopt_ln_auglag,
  nlopt_ld_auglag,
  nlopt_auglag_eq,
  nlopt_ln_auglag_eq,
  nlopt_ld_auglag_eq,
  nlopt_gn_mlsl,
  nlopt_g_mlsl,
  nlopt_gd_mlsl,
  nlopt_gn_mlsl_lds,
  nlopt_g_mlsl_lds,
  nlopt_gd_mlsl_lds,
  type NloptCrsSolution,
  type NloptCrsTermination,
  type NloptEschSolution,
  type NloptEschTermination,
  type NloptIsresSolution,
  type NloptIsresTermination,
  type NloptMlslSolution,
  type NloptMlslLocal,
  type NloptMlslTermination,
  type NloptAuglagLocal,
  type NloptAuglagSolution,
  type NloptAuglagTermination,
  type NloptDirectSolution,
  type NloptDirectTermination,
  direct_constrained,
  direct_l_constrained,
  direct_l,
  direct_l_noscal,
  direct_l_rand,
  direct_l_rand_noscal,
  crs2_lm,
  mlsl_nelder_mead,
  mlsl_halton_nelder_mead,
  mlsl_projected_gradient,
  mlsl_halton_projected_gradient,
  subplex,
  isres,
  esch,
  cobyla,
  quadratic_search,
  unbounded_quadratic_search,
  type CobylaSolution,
  type AgsSolution,
  type DirectConstrainedSolution,
  type CobylaEvent,
  type ValueConstraints,
  type IsresSolution,
  type IsresEvent,
  direct_noscal,
  pattern_search,
  nelder_mead,
  nlopt_nelder_mead,
  nlopt_subplex,
  nlopt_ln_neldermead,
  nlopt_ln_sbplx,
  nlopt_ln_praxis,
  type NloptPraxisSolution,
  type NloptPraxisTermination,
  type NloptSimplexSolution,
  type NloptSimplexTermination,
  differential_evolution,
  particle_swarm,
  directional_difference,
  type SearchControl,
  type SearchEvent,
  type SearchSolution,
  type SearchTermination,
  type GlobalSolution,
  type EvaluatedPoint,
  type EvaluationContext,
  type EvaluationContextError,
}

///|
pub using @local {
  minimize,
  newton_cg,
  steihaug,
  trust_region,
  trust_region_cg,
  trust_region_subproblem,
  type Algorithm,
  type LineSearch,
  type LocalCheckpoint,
  type LocalSearchFailure,
  type NewtonCgSolution,
  type SteihaugStep,
  type SteihaugTermination,
  type TrustRegionCgSolution,
  type TrustRegionSolution,
  type TrustRegionStep,
}

///|
pub using @bounded {projected_gradient, projected_gradient_norm}

///|
pub using @least_squares {levenberg_marquardt}

///|
pub using @linear_algebra {solve_dense}

///|
pub using @constrained {
  augmented_lagrangian,
  ccsaq,
  mma,
  equality_newton,
  equality_constrained_quadratic,
  quadratic_minimize,
  sqp_with_restoration,
  type Constraints,
  type CcsaqSolution,
  type MmaSolution,
  type ConstrainedEvaluation,
  type ConstrainedSolution,
  type EqualityNewtonMethod,
  type QuadraticSolution,
  type RestorationEvent,
  type SqpSolution,
}
