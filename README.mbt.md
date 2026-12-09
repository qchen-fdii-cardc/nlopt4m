# nlopt4m

An early-stage, pure MoonBit nonlinear optimization library inspired by
[nlopt4r](https://github.com/qchen-fdii-cardc/nlopt4r). It is an independent
implementation, not a binding to NLopt.

The [nlopt4r book](https://www.windtunnel.cn/nlopt4r/) covers theory and
usage ([English edition](https://www.windtunnel.cn/nlopt4r/en/)).

The solver packages have no native optimizer dependency and support MoonBit's
Wasm, Wasm GC, JavaScript, and native targets. The file-summary command is
native-only.

The `qchen-fdii-cardc/nlopt4m/nlopt` package collects the NLopt-derived
solver entry points and their types in one namespace. It re-exports the
existing implementations from `search` and `constrained`, retaining those
paths and behavior; source files have not been moved. The package does not
include Luksan-dependent methods or certify full NLopt equivalence.

## Current functionality

| Family | Implemented methods |
| --- | --- |
| Unbounded local | Steepest descent, normalized gradient, Fletcher-Reeves, BFGS, L-BFGS, DFP, SR1, convex Broyden, Newton-CG, dense and matrix-free trust regions |
| Bounded | Projected gradient; value-only pattern search, Nelder-Mead, Subplex-style and quadratic-model search; COBYLA-style linear-model constrained search |
| Global search | Seeded differential evolution, particle swarm, CRS2-LM- and ESCH-style searches, constrained ISRES-style search and random/Halton MLSL with Nelder-Mead or projected gradient; scaled and unscaled DIRECT-style searches with deterministic or randomized local bias |
| Least squares | Levenberg-Marquardt with QR-based steps |
| Constrained | Convex quadratic programming, augmented Lagrangian, equality-constrained Newton/SQP, SQP with feasibility restoration, and MMA/CCSAQ-style conservative approximations |
| Scalar | Golden-section and safeguarded parabolic search |
| Building blocks | Armijo and strong-Wolfe line searches, Steihaug subproblem, checked dense solve, evaluation context, directional difference |

These are local or heuristic methods; they do not certify a global optimum.
Convergence, stagnation and budget limits have distinct termination reasons.

## Differences from nlopt4r and NLopt

The comparison below is based on the nlopt4r source at revision `e5a4de8`.
Matching method names do not guarantee identical iterations or results.

- **API and data types:** nlopt4r uses Rust traits such as `Evaluator`, option
  structs, `Bounds`, and nalgebra vectors and matrices. nlopt4m instead uses
  MoonBit callbacks, labeled options, and arrays; it is not source-compatible.
  Its shared linear-algebra routines are internal, with `solve_dense` exposed
  for checked square systems.
- **Callbacks and reporting:** gradient-based nlopt4m solvers generally request
  value and gradient together, including line-search trials. `EvaluationContext`
  separately supports value-only and optional-gradient calls. The result and
  work-count types differ from nlopt4r's `Solution` and `EvaluationCounts`.
- **Solver behavior:** nlopt4m's projected gradient rejects an infeasible
  initial point by default and uses the feasible-direction gradient norm.
  Set `project_initial=true` and `unit_step_mapping=true` for the
  corresponding nlopt4r behaviors. nlopt4m provides SQP with restoration,
  but not nlopt4r's separate `constrained::minimize(Method::Sqp)` entry point
  without restoration. It also has no `Constraints::from_nonpositive` helper;
  pass inequalities using `g(x) >= 0`.
- **Error recovery:** `minimize(..., recover_errors=true)` retains a completed
  local iterate after a successful initial evaluation, and `EvaluationContext`
  can retain a best point. Other solvers do not all return equivalent
  checkpoints. In particular,
  `sqp_with_restoration` returns successful restoration events on success,
  but does not expose nlopt4r's `SqpError` with failed restoration history and
  the last constrained multiplier state.
- **Benchmark tools:** the 35-problem catalog and eight benchmark algorithm
  choices are available, along with upstream-shaped record import and export.
  Six algorithms run by default; `external-pattern` and `direct` are opt-in. The
  CLI writes to standard output instead of nlopt4r's `--output` file option,
  and existing records are summarized by a separate native command. The
  integrated NLopt-linked benchmark executable and a CLI for replaying a saved
  record are not included; the standalone comparison prototype is described
  below. Portable environment fields may be marked unavailable.
- **NLopt:** this project does not expose the NLopt C API or implement its
  complete algorithm catalog. Separate NLopt-derived BOBYQA and MMA solvers
  cover selected configurations; their reference tests do not establish full
  equivalence. Independent DIRECT-style searches are not yet
  validated for NLopt equivalence. The original SQP and augmented-Lagrangian
  solvers should not be assumed to reproduce NLopt's corresponding implementations.
  A separate, restricted NLopt-derived AUGLAG implementation is available.

## Algorithm literature and implementation differences

The references below describe the corresponding mathematical methods or
closely related methods; they are not claims that nlopt4m reproduces a paper's
algorithm, convergence guarantees, or NLopt's implementation. The distinctions
summarize the current source, not a formal equivalence proof. In particular,
all `*-style` searches are independent variants.
For DIRECT, the potentially optimal rectangle inequalities and the
strictly positive slope requirement were checked against Section 2,
equations (3)-(5), of the open [DIRECTGO survey](https://arxiv.org/abs/2107.02205).
The existing nlopt4m DIRECT variants also accept zero slope; their behavior
is retained and differs from that definition on equal-valued rectangles.

| nlopt4m method | Relevant literature | Implementation-specific distinctions |
| --- | --- | --- |
| `minimize`: steepest descent, normalized gradient, Fletcher-Reeves, BFGS, L-BFGS, DFP, SR1, convex Broyden | [Nocedal and Wright](#ref-nw) | Uses analytic gradients and configurable Armijo or strong-Wolfe search. Normalization, update safeguards, skipped updates and restarts are implementation choices. |
| `armijo`, `strong_wolfe` | [Nocedal and Wright](#ref-nw) | Backtracking and safeguarded strong-Wolfe search have explicit evaluation limits; they are not necessarily identical to any particular textbook algorithm. |
| `newton_cg`, `trust_region`, `trust_region_subproblem` | [Nocedal and Wright](#ref-nw) | Newton-CG requires Hessian-vector products. The dense trust-region subproblem uses a symmetric eigensolve, including the hard case. |
| `steihaug`, `trust_region_cg` | [Steihaug](#ref-steihaug), [Nocedal and Wright](#ref-nw) | Truncated CG stops at negative curvature or the trust-region boundary; a zero gradient does not trigger a negative-curvature search. |
| `projected_gradient`, `projected_gradient_norm` | [Nocedal and Wright](#ref-nw) | Finite boxes only; the solver defaults to feasible-direction projection, with an optional unit-step gradient mapping. It is not L-BFGS-B. |
| `levenberg_marquardt` | [Marquardt](#ref-marquardt) | Uses scaled, damped QR steps and an adaptive acceptance test; it is not a transcription of the 1963 algorithm. |
| `minimize_scalar` (`GoldenSection`, `Parabolic`) | [Brent](#ref-brent) | The parabolic variant safeguards interpolation with golden steps; endpoints and evaluation budgets are handled explicitly. |
| `quadratic_minimize`, `equality_constrained_quadratic`, `equality_newton`, `sqp_with_restoration`, `augmented_lagrangian` | [Nocedal and Wright](#ref-nw) | These use the respective active-set, KKT, SQP or augmented-Lagrangian ideas with project-specific safeguards and stopping; the SQP method is not NLopt SLSQP. |
| `nlopt_ld_slsqp` | [Kraft](#ref-slsqp), [NLopt SLSQP source](https://github.com/stevengj/nlopt/blob/88c424d4f458412787df96fcc95218acbca224fd/src/algs/slsqp/slsqp.c) | Separate NLopt-derived constrained least-squares SQP with inexact line search and damped BFGS updates. Selected trajectories and stopping cases match pinned C; a full literature comparison and comprehensive equivalence tests remain outstanding. The combined callback always supplies derivatives and rejects nonfinite values; time limits, cancellation and weighted coordinate tolerances are unsupported. |
| `nlopt_auglag`, `nlopt_ln_auglag`, `nlopt_ld_auglag`, `nlopt_auglag_eq`, `nlopt_ln_auglag_eq`, `nlopt_ld_auglag_eq` | [Birgin and Martínez](#ref-auglag), [NLopt AUGLAG source](https://github.com/stevengj/nlopt/blob/88c424d4f458412787df96fcc95218acbca224fd/src/algs/auglag/auglag.c) | Separate NLopt-derived outer method with finite boxes, combined callbacks, a common constraint tolerance, and explicitly selected Nelder–Mead, Subplex or COBYLA local search. Selected trajectories and budget overshoot match the pinned reference. For `AUGLAG_EQ`, inequalities are passed to COBYLA but rejected by Nelder–Mead and Subplex. Outer feasibility and penalty exclude passed inequalities. Despite the `LD` names, these entry points use derivative-free local solvers and do not implement NLopt's gradient-based default. Full paper comparison remains outstanding. |
| `nlopt_auglag_slsqp` | [Birgin and Martínez](#ref-auglag), [NLopt AUGLAG source](https://github.com/stevengj/nlopt/blob/88c424d4f458412787df96fcc95218acbca224fd/src/algs/auglag/auglag.c) | Separate gradient-based path using the NLopt-derived SLSQP subsidiary solver; can pass inequalities directly for `AUGLAG_EQ`. Selected C budget, trajectory and impossible-constraint cases match. For `AUGLAG_EQ`, the reported outer penalty and feasibility exclude inequalities passed to SLSQP, as in NLopt; independently check those constraints. Combined callbacks always supply derivatives; nonfinite values, infinite boxes, time limits, cancellation and weighted tolerances are unsupported. Other gradient local solvers and NLopt's default remain missing; comprehensive equivalence and paper comparison are outstanding. |
| `ccsaq` | [Svanberg 2002](#ref-ccsa) | Convex separable quadratic models and conservative retries; uses its own bounded dual and penalty, requires finite boxes, and lacks NLopt's preconditioner. |
| `nlopt_ld_ccsaq` | [Svanberg 2002](#ref-ccsa), [NLopt CCSAQ source](https://github.com/stevengj/nlopt/blob/88c424d4f458412787df96fcc95218acbca224fd/src/algs/mma/ccsa_quadratic.c) | Separate non-preconditioned NLopt-derived quadratic model with default recursive MMA dual optimization. Selected constrained and unconstrained trajectories and stops match the pinned C reference; preconditioners, time limits, cancellation, weighted tolerances and optional CCSAQ parameters are not implemented. Full paper comparison remains outstanding. |
| `mma` | [Svanberg 1987](#ref-mma), [Svanberg 2002](#ref-ccsa) | Uses rational models and moving asymptotes, but different asymptote updates, dual solver and penalty; it is not NLopt MMA. |
| `nlopt_ld_mma` | [Svanberg 2002](#ref-ccsa), [NLopt MMA source](https://github.com/stevengj/nlopt/blob/88c424d4f458412787df96fcc95218acbca224fd/src/algs/mma/mma.c) | Separate NLopt-derived MMA with default recursive MMA dual optimization. Selected constrained and unconstrained trajectories and stops match the pinned C reference; time limits, cancellation, weighted tolerances and optional MMA parameters are not implemented. Nonfinite callbacks are rejected rather than treated as inactive constraints. A full paper comparison remains outstanding. |
| `direct`, `direct_noscal` | [Jones et al.](#ref-direct) | Potentially optimal rectangle subdivision, with the documented scaling, stopping and tie rules; original DIRECT inequality handling is absent. |
| `nlopt_gn_direct` | [Jones et al.](#ref-direct), [NLopt C DIRECT source](https://github.com/stevengj/nlopt/blob/88c424d4f458412787df96fcc95218acbca224fd/src/algs/cdirect/cdirect.c) | Separate scaled NLopt-derived rectangle and hull implementation. It retains NLopt's size rounding and subdivision rules, with function and coordinate tolerances checked against the pinned reference. Time limits and cancellation are not supported; it uses an array-based hull and deterministic coordinate ordering for equal subdivision scores. |
| `nlopt_gn_direct_l` | [Gablonsky and Kelley](#ref-direct-l), [NLopt C DIRECT source](https://github.com/stevengj/nlopt/blob/88c424d4f458412787df96fcc95218acbca224fd/src/algs/cdirect/cdirect.c) | Separate NLopt-derived locally biased diameter, subdivision and selection, with the same stopping and tie limitations as `nlopt_gn_direct`. |
| `nlopt_gn_direct_l_rand` | [Gablonsky and Kelley](#ref-direct-l), [NLopt C DIRECT source](https://github.com/stevengj/nlopt/blob/88c424d4f458412787df96fcc95218acbca224fd/src/algs/cdirect/cdirect.c), [MT19937 paper](https://doi.org/10.1145/272991.272995) | Separate seeded NLopt-derived randomized longest-side selection with a private MT19937 stream; NLopt instead uses thread-local global state. The same stopping and tie limitations apply. |
| `nlopt_gn_direct_noscal`, `nlopt_gn_direct_l_noscal`, `nlopt_gn_direct_l_rand_noscal` | [Jones et al.](#ref-direct), [Gablonsky and Kelley](#ref-direct-l), [NLopt 2.11.0 dispatch](https://github.com/stevengj/nlopt/blob/88c424d4f458412787df96fcc95218acbca224fd/src/api/optimize.c) | These independently implemented unscaled names reproduce the pinned dispatch, which uses deterministic DIRECT-L rules for all three variants. They inherit the stopping and tie limitations of the scaled ports. |
| `nlopt_gn_orig_direct`, `nlopt_gn_orig_direct_l` | [Jones et al.](#ref-direct), [Gablonsky and Kelley](#ref-direct-l), [NLopt original DIRECT source](https://github.com/stevengj/nlopt/tree/88c424d4f458412787df96fcc95218acbca224fd/src/algs/direct) | Separate original-DIRECT rectangle, level and selection implementation; selected unconstrained trajectories and target, volume and rectangle-measure stops match C. Nonlinear and hidden constraints, absolute step and function tolerances, time limits and cancellation remain unsupported. The budget can be exceeded by a complete subdivision round. Full paper and behavior comparisons remain outstanding. |
| `nlopt_gn_orig_direct_constrained`, `nlopt_gn_orig_direct_l_constrained` | [Jones et al.](#ref-direct), [Gablonsky and Kelley](#ref-direct-l), [NLopt original DIRECT source](https://github.com/stevengj/nlopt/tree/88c424d4f458412787df96fcc95218acbca224fd/src/algs/direct) | Separate original-DIRECT inequality and hidden-constraint path. Selected negative-objective, multiple-constraint, budget-extension and infeasible-point replacement cases match pinned C; comprehensive equivalence remains unverified. Inequalities use `g >= 0`, are evaluated sequentially after the objective and have no tolerance; non-finite constraint values are rejected. The evaluation budget can be extended until feasibility, while `max_iterations` limits rounds. Up to 32 free dimensions are supported. On an all-fixed box constraints are not evaluated and feasibility may be unknown; this implementation reports one objective evaluation rather than NLopt's zero. Function/absolute step tolerances, time limits and cancellation remain unsupported. |
| `direct_l`, `direct_l_noscal`, `direct_l_rand`, `direct_l_rand_noscal` | [Gablonsky and Kelley](#ref-direct-l) | Local bias and seeded random splitting are independent variants; random splitting and unscaled variants are not claimed to reproduce the paper or NLopt. |
| `direct_constrained`, `direct_l_constrained` | [Jones et al.](#ref-direct), [Gablonsky and Kelley](#ref-direct-l); see [NLopt's description of original DIRECT](https://nlopt.readthedocs.io/en/latest/NLopt_Algorithms/#direct-and-direct-l) for the infeasibility extension | Before feasibility, assigns equal scores; afterwards scores infeasible centers from nearby feasible centers or a fallback. The independent selection, initialization, tie handling and stopping rules differ from the original implementation. |
| `ags` | [Sergeyev and Markin](#ref-ags); [NLopt AGS source](https://github.com/stevengj/nlopt/tree/88c424d4f458412787df96fcc95218acbca224fd/src/algs/ags) | Uses the indexed constraint scheme, space-filling curve and interval characteristics. Sequential endpoint initialization, Hölder estimation, tolerance, budget and stopping differ from NLopt; there is no local refinement. The finite curve limits resolution and the method is not guaranteed to find a global optimum. |
| `nlopt_gn_ags` | [Sergeyev and Markin](#ref-ags); [NLopt AGS source](https://github.com/stevengj/nlopt/tree/88c424d4f458412787df96fcc95218acbca224fd/src/algs/ags) | Separate NLopt-derived AGS with default parameters and no local refinement. Selected budgets, trajectories, multiple constraints and fixed coordinates match pinned C; comprehensive equivalence and detailed paper comparison remain outstanding. Supports finite boxes, at most ten free coordinates and ten inequalities; time limits, cancellation and non-default parameters are unsupported. Constraints use `g >= 0` and are evaluated in order without tolerance, as in the pinned backend. The budget limits iterations rather than objective calls, initialization performs at least three trials, and the final trial is not considered for the returned best. In an all-fixed box NLopt evaluates only the objective, reports zero evaluations and skips constraints; check `feasibility_known` before interpreting `feasible`. |
| `stogo`, `stogo_rand` | [Madsen and Zertchaninov](#ref-stogo), [Zertchaninov and Madsen](#ref-stogo-report) | Uses the paper's box candidate/deferred sets, clustered stationary points, center/axis sampling and BFGS dogleg searches. Random starts supplement rather than replace deterministic starts. Projected domain bounds, numerical safeguards, maximum local iterations and stopping differ from NLopt. Lower bounds are estimates, not certificates. |
| `nlopt_gd_stogo`, `nlopt_gd_stogo_rand` | [Madsen and Zertchaninov](#ref-stogo), [Zertchaninov and Madsen](#ref-stogo-report), [NLopt StoGO source](https://github.com/stevengj/nlopt/tree/88c424d4f458412787df96fcc95218acbca224fd/src/algs/stogo) | Separate original-StoGO local and global search. Selected seeded traces, plateaus, boundary minima, multimodal cases, fixed coordinates and budgets match pinned C++; full equivalence and detailed paper comparison remain outstanding. Finite boxes and finite value/gradient callbacks are required; random state is private to each call. Function and step tolerances, time limits and cancellation are unsupported. An additional box limit and explicit numerical errors replace potentially unbounded work or upstream process termination. The all-fixed case reports zero evaluations but one combined value/gradient callback. |
| `pattern_search` | [Kolda et al.](#ref-direct-search) | Coordinate polling on a finite box; this is not a claim to implement all generalized pattern-search methods in the survey. |
| `nelder_mead` | [Nelder and Mead](#ref-nelder-mead) | Simplex operations are projected onto finite bounds, unlike the original unconstrained method; projection can collapse a simplex. |
| `nlopt_nelder_mead` | [Nelder and Mead](#ref-nelder-mead), [Richardson and Kuester](#ref-complex) | Adapted from NLopt's bounded simplex code, which cites Richardson and Kuester for bound pinning. Supports infinite bounds, fixed coordinates, function and weighted coordinate tolerances; time limits are not implemented. |
| `subplex` | [Rowan](#ref-subplex), [Nelder and Mead](#ref-nelder-mead), [Netlib Subplex distribution](https://netlib.org/opt/subplex.tgz) | The Netlib README identifies Subplex as subspace-searching simplex optimization; nlopt4m uses bounded Nelder-Mead and adaptively grouped subspaces, but changes the partition, step update and stopping. Rowan's full thesis was not accessible for a formula-by-formula comparison. |
| `nlopt_subplex` | [Rowan](#ref-subplex), [Nelder and Mead](#ref-nelder-mead), [Netlib Subplex distribution](https://netlib.org/opt/subplex.tgz) | Adapted from NLopt's implementation, with progress-based subspaces, simplex-diameter reduction, and function and weighted coordinate tolerances. Rowan's thesis is not available for a direct full-text comparison. Time limits are unsupported. |
| `quadratic_search`, `unbounded_quadratic_search` | [Powell's NEWUOA paper](#ref-newuoa) | Related quadratic-model methods only: nlopt4m rebuilds a full interpolation model; it does not implement NEWUOA's model updates or BOBYQA. |
| `nlopt_ln_newuoa`, `nlopt_ln_newuoa_bound` | [Powell's NEWUOA paper](#ref-newuoa), [NLopt NEWUOA source](https://github.com/stevengj/nlopt/blob/88c424d4f458412787df96fcc95218acbca224fd/src/algs/newuoa/newuoa.c) | Separate NLopt-derived interpolation and trust-region iteration; the bounded variant uses NLopt's MMA-based subproblems and step clipping, not Powell's unconstrained method unchanged. Selected quadratic traces and stops have been compared to pinned C; broader equivalence and detailed paper comparison remain outstanding. |
| `nlopt_ln_bobyqa` | [Powell's BOBYQA report](#ref-bobyqa), [NLopt BOBYQA source](https://github.com/stevengj/nlopt/blob/88c424d4f458412787df96fcc95218acbca224fd/src/algs/bobyqa/bobyqa.c) | Separate NLopt-derived interpolation, box trust-region, geometry and model-rescue implementation. Selected trajectories and stopping cases match pinned C; forced degenerate-model rescue cases were checked independently. The report describes these mechanisms, but a full formula-by-formula literature comparison and comprehensive equivalence testing remain outstanding. |
| `praxis`, `praxis_bounded` | [Brent](#ref-brent) | Independent principal-axis searches use safeguarded one-dimensional parabolic minimization, displacement directions, curvature-weighted eigendirections and quadratic extrapolation. They do not transcribe PRAXIS's line searches, SVD, random perturbation or curved line minimization; bounded search clips instead of NLopt's variable transform. |
| `nlopt_ln_praxis` | [Brent](#ref-brent), [NLopt PRAXIS source](https://github.com/stevengj/nlopt/blob/88c424d4f458412787df96fcc95218acbca224fd/src/algs/praxis/praxis.c) | Separate NLopt-derived principal-axis search with the default axis scaling and bound transforms. Selected bounded, partially fixed, unbounded and three-dimensional trajectories and stopping cases match the pinned C reference; these do not establish full equivalence or a full chapter-by-chapter comparison. Per-coordinate tolerances and weights, time limits and cancellation are not supported. |
| `cobyla` | [Powell 1994](#ref-cobyla) | Linear interpolation is related to COBYLA, but nlopt4m rebuilds its simplex and solves a regularized elastic quadratic subproblem instead. |
| `nlopt_ln_cobyla` | [Powell 1994](#ref-cobyla), [NLopt COBYLA source](https://github.com/stevengj/nlopt/blob/88c424d4f458412787df96fcc95218acbca224fd/src/algs/cobyla/cobyla.c) | Separate NLopt-derived linear interpolation and two-stage trust-region solver, including NLopt's bounds, adaptive radius and deterministic randomized simplex repair. Selected constrained and unconstrained trajectories and stopping conditions match the pinned C reference; these do not prove complete equivalence. |
| `differential_evolution` | [Storn and Price](#ref-de) | Synchronous DE/rand/1/bin with forced crossover and a project-specific finite-box repair rule. |
| `particle_swarm` | [Kennedy and Eberhart](#ref-pso) | Global-best swarm with inertia, velocity limiting and boundary clamping; these choices are not identical to the original 1995 presentation. |
| `crs2_lm` | [Kaelo and Ali](#ref-crs) | Related controlled random search with local mutation; its random stream, bound repair and stopping differ from NLopt. |
| `nlopt_gn_crs2_lm` | [Kaelo and Ali](#ref-crs), [NLopt CRS source](https://github.com/stevengj/nlopt/blob/88c424d4f458412787df96fcc95218acbca224fd/src/algs/crs/crs.c) | Separate NLopt-derived population, sampling, reflection and local mutation; seeded trial checkpoints, budget overshoot and function/coordinate tolerances match the pinned reference in tested cases. The private per-call random stream differs from NLopt's thread-local global stream; time limits remain unsupported. |
| `mlsl_nelder_mead`, `mlsl_projected_gradient` | [Rinnooy Kan and Timmer](#ref-mlsl) | Clustering-based multistart with fixed choices of local solver, not NLopt's configurable subsidiary solver. |
| `nlopt_gn_mlsl`, `nlopt_g_mlsl`, `nlopt_gd_mlsl` | [Rinnooy Kan and Timmer](#ref-mlsl), [Nelder and Mead](#ref-nelder-mead), [Rowan](#ref-subplex), [Powell 1994](#ref-cobyla), [NLopt MLSL source](https://github.com/stevengj/nlopt/blob/88c424d4f458412787df96fcc95218acbca224fd/src/algs/mlsl/mlsl.c) | Separate NLopt-derived random sampling, clustering and boundary screening; selected Nelder–Mead, Subplex and COBYLA trajectories match the pinned reference at tested checkpoints. Only these three derivative-free subsidiary solvers are supported by this entry point, including for the `GD` name; its gradient-based NLopt default is not implemented. |
| `nlopt_gn_mlsl_lds`, `nlopt_g_mlsl_lds`, `nlopt_gd_mlsl_lds` | [Rinnooy Kan and Timmer](#ref-mlsl), [Joe and Kuo](#ref-sobol), [NLopt Sobol source](https://github.com/stevengj/nlopt/blob/88c424d4f458412787df96fcc95218acbca224fd/src/util/sobolseq.c) | NLopt-derived Sobol sampling with its 1111-dimensional direction table and power-of-two skip, shared with the separate MLSL implementation. The `GD` entry is restricted to the same derivative-free local solvers. |
| `nlopt_mlsl_slsqp` | [Rinnooy Kan and Timmer](#ref-mlsl), [Joe and Kuo](#ref-sobol), [NLopt MLSL source](https://github.com/stevengj/nlopt/blob/88c424d4f458412787df96fcc95218acbca224fd/src/algs/mlsl/mlsl.c) | Random or Sobol NLopt-derived MLSL with SLSQP gradient local searches. Selected trajectories, budgets and local failure behavior match pinned C; a combined callback also supplies and validates gradients for sampling. This is not NLopt's default gradient local solver and does not establish full equivalence or a complete literature comparison. |
| `mlsl_halton_nelder_mead`, `mlsl_halton_projected_gradient` | [Rinnooy Kan and Timmer](#ref-mlsl), [Halton](#ref-halton) | Uses a Halton sequence, not NLopt's Sobol sequence. |
| `isres` | [Runarsson and Yao](#ref-isres) | Uses stochastic ranking, mutation and differential variation; selection, random stream and constraint handling are independent. |
| `nlopt_gn_isres` | [Runarsson and Yao](#ref-isres), [NLopt ISRES source](https://github.com/stevengj/nlopt/blob/88c424d4f458412787df96fcc95218acbca224fd/src/algs/isres/isres.c) | Separate NLopt-derived ranking, mutation, differential variation and best-point selection. Seeded constrained and unconstrained traces, fixed-coordinate elimination and tolerance stops have been checked against the pinned reference. It uses a combined callback with nlopt4m's `g(x) >= 0` convention and a private random stream. |
| `esch` | [da Silva Santos et al.](#ref-esch) | Uses related evolutionary recombination and Cauchy coordinate replacement; mutation and selection differ from NLopt ESCH. |
| `nlopt_gn_esch` | [da Silva Santos et al.](#ref-esch), [NLopt ESCH source](https://github.com/stevengj/nlopt/blob/88c424d4f458412787df96fcc95218acbca224fd/src/algs/esch/esch.c) | Separate NLopt-derived Cauchy sampling, fixed-count mutation, crossover and selection. Two seeded multi-generation traces and fixed-coordinate elimination have been checked against the pinned reference. Its random stream is per call; equal-fitness sorting may vary by platform. |
| `directional_difference`, `solve_dense` | [Nocedal and Wright](#ref-nw) | Central finite differences and a checked Householder-QR solve are numerical building blocks, not optimization algorithms in the NLopt catalog. `EvaluationContext` is accounting infrastructure rather than a literature algorithm. |

The AGS space-filling curve and interval selection are adapted from NLopt's
MIT-licensed AGS implementation by V. Sovrasov; its copyright and license
notice is retained in `search/ags_evolvent.mbt`. The AGS paper's bibliographic
metadata is verified, but a full-text comparison has not yet been completed.
The curve tests compare representative two- and three-dimensional coordinates
against the pinned NLopt source. A separate constrained smoke test checks that
both implementations find a feasible target while evaluating constraints in
order; different budgets and stopping rules prevent interpreting this as
algorithm parity or a performance comparison.
The StoGO dogleg and BFGS implementation is adapted from the MIT-licensed
NLopt StoGO source by S. Zertchaninov and K. Madsen; its notice is retained in
`search/stogo_local.mbt`. Its structure was checked against the preprint and
the accompanying technical report, not proved equivalent. Deterministic
StoGO in nlopt4m and both fixed-version NLopt variants reach the same
Rosenbrock target in smoke tests; these tests are not a benchmark.
Both nlopt4m principal-axis variants and fixed-version NLopt PRAXIS reach
the same rotated-quadratic target in bounded and unbounded smoke tests.
The unbounded nlopt4m variant and fixed NLopt PRAXIS also reach a
Rosenbrock target; nlopt4m has a separate ill-conditioned quadratic test.
The author's book page describes the principal-axis modification, but a
full chapter comparison against this independent method remains outstanding.

### References

- <a id="ref-nw"></a>J. Nocedal and S. J. Wright, *Numerical Optimization*, 2nd ed., Springer, 2006. ISBN 978-0-387-30303-1. [DOI](https://doi.org/10.1007/978-0-387-40065-5).
- <a id="ref-slsqp"></a>D. Kraft, “Algorithm 733: TOMP–Fortran modules for optimal control calculations,” *ACM Transactions on Mathematical Software* 20(3), 262–281, 1994. [DOI](https://doi.org/10.1145/192115.192124). The pinned NLopt source cites this and Kraft's 1988 SLSQP report; the paper has not yet been compared formula by formula.
- <a id="ref-auglag"></a>E. G. Birgin and J. M. Martínez, “Improving ultimate convergence of an augmented Lagrangian method,” 2008. [DOI](https://doi.org/10.1080/10556780701577730).
- <a id="ref-steihaug"></a>T. Steihaug, “The Conjugate Gradient Method and Trust Regions in Large Scale Optimization,” 1983. [DOI](https://doi.org/10.1137/0720042).
- <a id="ref-marquardt"></a>D. W. Marquardt, “An Algorithm for Least-Squares Estimation of Nonlinear Parameters,” 1963. [DOI](https://doi.org/10.1137/0111030).
- <a id="ref-brent"></a>R. P. Brent, *Algorithms for Minimization without Derivatives*, 1973; Dover reprint, 2013, ISBN 978-0-486-41998-5. [Author's publication page](https://maths-people.anu.edu.au/~brent/pub/pub011.html).
- <a id="ref-ccsa"></a>K. Svanberg, “A Class of Globally Convergent Optimization Methods Based on Conservative Convex Separable Approximations,” 2002. [DOI](https://doi.org/10.1137/S1052623499362822).
- <a id="ref-mma"></a>K. Svanberg, “The method of moving asymptotes—a new method for structural optimization,” 1987. [DOI](https://doi.org/10.1002/nme.1620240207).
- <a id="ref-direct"></a>D. R. Jones, C. D. Perttunen and B. E. Stuckman, “Lipschitzian optimization without the Lipschitz constant,” 1993. [DOI](https://doi.org/10.1007/BF00941892).
- <a id="ref-direct-l"></a>J. M. Gablonsky and C. T. Kelley, “A Locally-Biased form of the DIRECT Algorithm,” 2001. [DOI](https://doi.org/10.1023/A:1017930332101).
- <a id="ref-ags"></a>Y. D. Sergeyev and D. L. Markin, “An algorithm for solving global optimization problems with nonlinear constraints,” *Journal of Global Optimization* 7(4), 407–419, 1995. [DOI](https://doi.org/10.1007/BF01099650).
- <a id="ref-stogo"></a>K. Madsen and S. Zertchaninov, “Global Optimization using Branch-and-Bound,” unpublished preprint, 1998. [PDF in pinned NLopt source](https://github.com/stevengj/nlopt/blob/88c424d4f458412787df96fcc95218acbca224fd/src/algs/stogo/paper.pdf).
- <a id="ref-stogo-report"></a>S. Zertchaninov and K. Madsen, “A C++ Programme for Global Optimization,” IMM-REP-1998-04, Technical University of Denmark, 1998. [PDF in pinned NLopt source](https://github.com/stevengj/nlopt/blob/88c424d4f458412787df96fcc95218acbca224fd/src/algs/stogo/techreport.pdf).
- <a id="ref-direct-search"></a>T. G. Kolda, R. M. Lewis and V. Torczon, “Optimization by Direct Search: New Perspectives on Some Classical and Modern Methods,” 2003. [DOI](https://doi.org/10.1137/S003614450242889).
- <a id="ref-nelder-mead"></a>J. A. Nelder and R. Mead, “A Simplex Method for Function Minimization,” 1965. [DOI](https://doi.org/10.1093/comjnl/7.4.308).
- <a id="ref-complex"></a>J. A. Richardson and J. L. Kuester, “Algorithm 454: the complex method for constrained optimization,” 1973. [DOI](https://doi.org/10.1145/355609.362324).
- <a id="ref-subplex"></a>T. H. Rowan, *Functional Stability Analysis of Numerical Algorithms*, Ph.D. thesis, University of Texas at Austin, 1990. [OpenAlex bibliographic record](https://openalex.org/W56921542); [Netlib Subplex README](https://netlib.org/opt/subplex.tgz) identifies it as the Subplex reference.
- <a id="ref-newuoa"></a>M. J. D. Powell, “The NEWUOA software for unconstrained optimization without derivatives,” 2006. [DOI](https://doi.org/10.1007/0-387-30065-1_16).
- <a id="ref-bobyqa"></a>M. J. D. Powell, “The BOBYQA algorithm for bound constrained optimization without derivatives,” Report DAMTP 2009/NA06, University of Cambridge, 2009. [Report and bibliographic record](https://optimization-online.org/2010/05/2616/).
- <a id="ref-cobyla"></a>M. J. D. Powell, “A Direct Search Optimization Method That Models the Objective and Constraint Functions by Linear Interpolation,” 1994. [DOI](https://doi.org/10.1007/978-94-015-8330-5_4).
- <a id="ref-de"></a>R. Storn and K. Price, “Differential Evolution – A Simple and Efficient Heuristic for global Optimization over Continuous Spaces,” 1997. [DOI](https://doi.org/10.1023/A:1008202821328).
- <a id="ref-pso"></a>J. Kennedy and R. Eberhart, “Particle swarm optimization,” 1995. [DOI](https://doi.org/10.1109/ICNN.1995.488968).
- <a id="ref-crs"></a>P. Kaelo and M. M. Ali, “Some Variants of the Controlled Random Search Algorithm for Global Optimization,” 2006. [DOI](https://doi.org/10.1007/s10957-006-9101-0).
- <a id="ref-mlsl"></a>A. H. G. Rinnooy Kan and G. T. Timmer, “Stochastic global optimization methods part II: Multi level methods,” 1987. [DOI](https://doi.org/10.1007/BF02592071).
- <a id="ref-sobol"></a>S. Joe and F. Y. Kuo, “Remark on Algorithm 659,” 2003. [DOI](https://doi.org/10.1145/641876.641879).
- <a id="ref-halton"></a>J. H. Halton, “On the efficiency of certain quasi-random sequences of points in evaluating multi-dimensional integrals,” 1960. [DOI](https://doi.org/10.1007/BF01386213).
- <a id="ref-isres"></a>T. P. Runarsson and X. Yao, “Search Biases in Constrained Evolutionary Optimization,” 2005. [DOI](https://doi.org/10.1109/TSMCC.2004.841906).
- <a id="ref-esch"></a>C. H. da Silva Santos, M. S. Goncalves and H. E. Hernandez-Figueroa, “Designing Novel Photonic Devices by Bio-Inspired Computing,” 2010. [DOI](https://doi.org/10.1109/LPT.2010.2051222).

## Next stage: NLopt alignment and native benchmarks

The goal is to cover the full NLopt algorithm catalog in pure MoonBit and
compare nlopt4m's **native** backend with NLopt's C API. A similar name is
not proof of the same algorithm, behavior, or performance. The benchmark is
planned work, not an existing comparison or a promise of identical results.
The portable solver core must remain independent of NLopt and continue to
support all existing targets.

### Algorithm alignment

The starting point is the algorithms in the NLopt manual. For a complete,
versioned inventory, the table also includes the legacy and newer identifiers
in the [NLopt 2.11.0 header](https://github.com/stevengj/nlopt/blob/88c424d4f458412787df96fcc95218acbca224fd/src/api/nlopt.h)
and follows the [algorithm reference](https://nlopt.readthedocs.io/en/latest/NLopt_Algorithms/).
Prefixes below omit `NLOPT_`. **Related** means an independent method in the
same broad family; it does not mean NLopt compatibility. All other entries
are missing from nlopt4m.

Every listed identifier currently has a Related entry, but no entry is
certified equivalent to NLopt. In particular, related-family coverage does
not complete the original-algorithm implementation or parity work.

The NLopt-derived DIRECT functions now return `NloptDirectSolution` rather
than `SearchSolution`, so their distinct function- and parameter-tolerance
termination reasons are observable. The original DIRECT APIs are unchanged.
For the NLopt-derived functions, relative coordinate tolerance is measured
against each initial box width;
per-coordinate absolute tolerances cannot be combined with a nonzero common
absolute tolerance.

| NLopt identifiers | nlopt4m today | Work required |
| --- | --- | --- |
| `GN_DIRECT` | Related: `search.nlopt_gn_direct` | Independent NLopt-derived implementation, with trial sequences and function/coordinate stopping checked against the pinned reference. Time limits and cancellation remain unsupported; equal-score sorting and performance can differ. The existing `search.direct` remains unchanged. |
| `GN_DIRECT_NOSCAL` | Related: `search.nlopt_gn_direct_noscal` | Independent NLopt-derived unscaled core, including the pinned version's deterministic DIRECT-L dispatch; anisotropic trials and function/coordinate stopping checked against the reference. Time limits and cancellation remain unsupported. The existing `search.direct_noscal` remains unchanged. |
| `GN_DIRECT_L` | Related: `search.nlopt_gn_direct_l` | Independent NLopt-derived local-bias core, with trial sequences and function/coordinate stopping checked against the pinned reference. Time limits and cancellation remain unsupported; equal-score sorting and performance can differ. The existing `search.direct_l` remains unchanged. |
| `GN_DIRECT_L_NOSCAL` | Related: `search.nlopt_gn_direct_l_noscal` | Independent NLopt-derived unscaled local-bias core, sharing the checked unscaled dispatch. Time limits and cancellation remain unsupported. |
| `GN_DIRECT_L_RAND` | Related: `search.nlopt_gn_direct_l_rand` | Independent NLopt-derived randomized core, with two seeded trial sequences and function/coordinate stopping checked against the pinned reference. Its per-call RNG differs from NLopt's thread-local global stream; time limits and cancellation remain unsupported. The original `search.direct_l_rand` remains unchanged. |
| `GN_DIRECT_L_RAND_NOSCAL` | Related: `search.nlopt_gn_direct_l_rand_noscal` | The pinned NLopt 2.11.0 dispatch uses deterministic DIRECT-L rules despite this identifier. Anisotropic trials match the reference; time limits and cancellation remain unsupported. |
| `GN_ORIG_DIRECT`, `GN_ORIG_DIRECT_L` | Related: `search.nlopt_gn_orig_direct`, `search.nlopt_gn_orig_direct_l`, `search.nlopt_gn_orig_direct_constrained`, `search.nlopt_gn_orig_direct_l_constrained` | Separate NLopt-derived unconstrained and constrained entry points. Selected trajectories, constraints, budgets and stopping criteria match pinned C; complete equivalence is not established. The constrained entry points have the limitations described above. Absolute step and function tolerances, time limits and cancellation remain unsupported. The existing independent inequality-capable variants are unchanged. |
| `GD_STOGO`, `GD_STOGO_RAND` | Related: `search.nlopt_gd_stogo`, `search.nlopt_gd_stogo_rand` | Separate NLopt-derived local and global search with selected pinned-C++ trajectory and stop comparisons; full equivalence remains unverified. Limitations are described above. Existing independent StoGO variants are unchanged; the reference requires C++ support. |
| `GN_CRS2_LM` | Related: `search.nlopt_gn_crs2_lm` | Independent NLopt-derived core with seeded trial checkpoints, fixed coordinates, plateau, budget and tolerance behavior checked against the pinned reference. Cancellation and time limits remain unsupported; its random stream is per call. The original `search.crs2_lm` remains unchanged. |
| `GN_MLSL`, `G_MLSL` | Related: `search.nlopt_gn_mlsl`, `search.nlopt_g_mlsl` | Independent NLopt-derived random MLSL with shared budget and Nelder–Mead, Subplex or COBYLA subsidiary search, checked against seeded reference traces. Other local solvers, time limits and cancellation remain unsupported; random state is per call. The original `search.mlsl_nelder_mead` remains unchanged. |
| `GN_MLSL_LDS`, `G_MLSL_LDS` | Related: `search.nlopt_gn_mlsl_lds`, `search.nlopt_g_mlsl_lds` | Independent NLopt-derived Sobol MLSL with Nelder–Mead, Subplex or COBYLA local search; direction numbers, skip and trajectory checkpoints checked against the pinned reference. Other local solvers, time limits and cancellation remain unsupported. The original Halton MLSL methods remain unchanged. |
| `GD_MLSL`, `GD_MLSL_LDS` | Related: `search.nlopt_gd_mlsl`, `search.nlopt_gd_mlsl_lds`; gradient path: `search.nlopt_mlsl_slsqp` | Explicit derivative-free local search and a separate random or Sobol SLSQP gradient path are available. NLopt's gradient-based default and other subsidiary solvers remain missing. The existing independent projected-gradient variants remain unchanged. |
| `GN_ISRES` | Related: `search.nlopt_gn_isres` | Independent NLopt-derived core checked on seeded constrained and unconstrained trajectories, fixed coordinates and tolerance stops. Cancellation and time limits remain unsupported; random state is per call and callbacks are combined. The original `search.isres` remains unchanged. |
| `GN_ESCH` | Related: `search.nlopt_gn_esch` | Separate NLopt-derived core with seeded multi-generation trial checkpoints and fixed-coordinate behavior checked against the pinned reference. Equal-fitness sorting and per-call random state can differ; time limits and cancellation remain unsupported. The original `search.esch` remains unchanged. |
| `GN_AGS` | Related: `search.nlopt_gn_ags` | Separate NLopt-derived solver with selected pinned-C comparisons; the original `search.ags` remains unchanged. Full equivalence is not established, and the limitations above apply. The NLopt reference requires C++ support. |
| `LN_NELDERMEAD` | Related: `search.nlopt_ln_neldermead` (alias of `search.nlopt_nelder_mead`) | NLopt-derived simplex core; bounded, unbounded and plateau trial sequences, six tolerance stops and fixed-coordinate weights are checked against the pinned reference. Time limits remain unsupported; equivalence is not yet certified. The separate `search.nelder_mead` remains available. |
| `LN_SBPLX` | Related: `search.nlopt_ln_sbplx` (alias of `search.nlopt_subplex`) | NLopt-derived subspace and simplex core; 2D trial sequence, six tolerance stops, fixed-coordinate weights and 6D subspace transitions are checked against the pinned reference. Time limits remain unsupported and equal-progress tie sorting may differ. The independent `search.subplex` remains available. |
| `LN_PRAXIS` | Related: `search.nlopt_ln_praxis` | Separate NLopt-derived PRAXIS, checked against pinned C trajectories and selected stops. Its scalar initial step, common absolute tolerance, per-call seeded random stream and extra iteration limit are documented restrictions; time limits, cancellation and per-coordinate tolerances or weights are unsupported. The original independent methods remain unchanged. |
| `LN_COBYLA` | Related: `search.nlopt_ln_cobyla` | Separate NLopt-derived solver with selected constrained and unconstrained traces, unequal or negative steps, fixed and unbounded coordinates, and stopping conditions checked against the pinned C reference. It uses combined callbacks, an additional iteration limit and explicit finite-value checks; time limits, cancellation and weighted tolerances are unsupported. Full equivalence is not established. The existing independent method is unchanged. |
| `LN_NEWUOA` | `search.nlopt_ln_newuoa` | Separate NLopt-derived solver with selected C trajectory and stopping tests; the original `search.unbounded_quadratic_search` is unchanged. Time limits, cancellation and weighted tolerances are unsupported; full equivalence is not established. |
| `LN_NEWUOA_BOUND` | `search.nlopt_ln_newuoa_bound` | Separate NLopt-derived MMA-based bounded solver; the original `search.quadratic_search` is unchanged. Selected C trajectories and stops were compared, but full equivalence is not established. Like pinned C, clipped initialization can produce an out-of-bounds returned point whose value was evaluated at a clipped point. |
| `LN_BOBYQA` | Related: `search.nlopt_ln_bobyqa` | Separate NLopt-derived solver with model rescue, tested against selected C traces, stops, fixed dimensions, bounds and scaling. Time limits, cancellation and weighted tolerances are unsupported; full equivalence is not established. The original `search.quadratic_search` remains unchanged. |
| `LD_LBFGS`, `LD_LBFGS_NOCEDAL` | Related: `local.minimize` with `Lbfgs` | Luksan implementation deferred; the existing solver is not equivalent. The legacy Nocedal identifier is unavailable in the pinned reference build. |
| `LD_VAR1`, `LD_VAR2` | Related: local SR1/DFP/BFGS family | Luksan implementations deferred; existing updates are not equivalent by name. |
| `LD_TNEWTON`, `LD_TNEWTON_RESTART`, `LD_TNEWTON_PRECOND`, `LD_TNEWTON_PRECOND_RESTART` | Related: `local.newton_cg` | Luksan implementations deferred; the current method requires a Hessian-vector callback and is not equivalent. |
| `LD_MMA` | Related: `constrained.nlopt_ld_mma` | Separate default-parameter implementation; selected constrained and unconstrained paths match pinned C. Further edge cases and comprehensive benchmarks remain outstanding. |
| `LD_CCSAQ` | Related: `constrained.nlopt_ld_ccsaq` | Separate non-preconditioned default-parameter implementation; selected paths match pinned C. Further edge cases and comprehensive benchmarks remain outstanding. |
| `LD_SLSQP` | Related: `constrained.nlopt_ld_slsqp` | Separate NLopt-derived solver with selected constrained and unconstrained C comparisons. The original `constrained.sqp_with_restoration` remains unchanged. Full equivalence is not established; see its callback and stopping limitations above. |
| `LN_AUGLAG`, `AUGLAG` | Related: `search.nlopt_auglag`; gradient path: `search.nlopt_auglag_slsqp` | Separate NLopt-derived outer methods with Nelder–Mead, Subplex, COBYLA or SLSQP; selected reference trajectories and budget overshoot checked. Finite boxes and a common constraint tolerance only; other subsidiary solvers, time limits and cancellation remain unsupported. The original method is unchanged. |
| `LN_AUGLAG_EQ`, `AUGLAG_EQ` | Related: `search.nlopt_auglag_eq`; gradient path: `search.nlopt_auglag_slsqp` | COBYLA and SLSQP paths pass inequalities to their local solver; Nelder–Mead and Subplex reject them. Outer feasibility excludes passed inequalities. Selected pinned C cases match. |
| `LD_AUGLAG`, `LD_AUGLAG_EQ` | Related: `search.nlopt_ld_auglag`, `search.nlopt_ld_auglag_eq`; gradient path: `search.nlopt_auglag_slsqp` | Explicit derivative-free local search and a separate SLSQP gradient path are available. The gradient path can pass inequalities to SLSQP for `AUGLAG_EQ`; NLopt's gradient-based default and other subsidiary solvers remain missing. The original method is unchanged. |

Differential evolution, particle swarm, projected gradient, BFGS, trust
regions, least squares, and the other current nlopt4m methods remain useful
comparison baselines, but are not NLopt catalog entries merely because they
solve similar problems. Track all 44 identifiers above individually, including
legacy identifiers and variants. For each, record whether it is missing,
related, implemented, or verified against a particular reference build.
If an identifier is unavailable in that build, report why; do not silently
drop it or count a related solver as implemented.

### Deferred Luksan methods: sources and literature

The seven Luksan identifiers below are **not implemented** in nlopt4m. The
new `nlopt` package does not substitute the existing related solvers. Their
mapping follows the pinned [NLopt dispatch](https://github.com/stevengj/nlopt/blob/88c424d4f458412787df96fcc95218acbca224fd/src/api/optimize.c).
The author software and documentation are available at
[Lukšan's subroutines page](https://www.cs.cas.cz/~luksan/subroutines.html);
the [NLopt Luksan README](https://github.com/stevengj/nlopt/blob/88c424d4f458412787df96fcc95218acbca224fd/src/algs/luksan/README)
describes the C conversion and NLopt-specific changes.

| NLopt identifier | Pinned upstream routine and variant | Literature |
| --- | --- | --- |
| `LD_LBFGS` | PLIS, limited-memory BFGS | [Nocedal 1980](https://doi.org/10.1090/S0025-5718-1980-0572855-7); [Liu and Nocedal 1989](https://doi.org/10.1007/BF01589116) |
| `LD_VAR1` | PLIP, rank-one shifted limited-memory variable metric | [Vlček and Lukšan 2006](https://doi.org/10.1016/j.cam.2005.02.010) |
| `LD_VAR2` | PLIP, rank-two shifted limited-memory variable metric | [Vlček and Lukšan 2006](https://doi.org/10.1016/j.cam.2005.02.010) |
| `LD_TNEWTON` | PNET, without preconditioning or restarting | [Dembo and Steihaug 1983](https://doi.org/10.1007/BF02592055) |
| `LD_TNEWTON_RESTART` | PNET, with restarting | [Dembo and Steihaug 1983](https://doi.org/10.1007/BF02592055) |
| `LD_TNEWTON_PRECOND` | PNET, with limited-memory BFGS preconditioning | [Dembo and Steihaug 1983](https://doi.org/10.1007/BF02592055) |
| `LD_TNEWTON_PRECOND_RESTART` | PNET, with preconditioning and restarting | [Dembo and Steihaug 1983](https://doi.org/10.1007/BF02592055) |

Lukšan, Matonoha and Vlček's 2007 technical report,
[*New Subroutines for Large-Scale Optimization*, V-999](https://hdl.handle.net/11104/0148166),
documents the associated software family. These papers describe the methods
and their background; they do not prove that the NLopt modifications or any
future MoonBit implementation match every detail of a paper.

- Jorge Nocedal, “Updating quasi-Newton matrices with limited storage,”
  *Mathematics of Computation* 35, 773–782 (1980).
  [DOI: 10.1090/S0025-5718-1980-0572855-7](https://doi.org/10.1090/S0025-5718-1980-0572855-7).
- Dong C. Liu and Jorge Nocedal, “On the limited memory BFGS method for large
  scale optimization,” *Mathematical Programming* 45, 503–528 (1989).
  [DOI: 10.1007/BF01589116](https://doi.org/10.1007/BF01589116).
- Jan Vlček and Ladislav Lukšan, “Shifted limited-memory variable metric
  methods for large-scale unconstrained optimization,” *Journal of
  Computational and Applied Mathematics* 186, 365–390 (2006).
  [DOI: 10.1016/j.cam.2005.02.010](https://doi.org/10.1016/j.cam.2005.02.010).
- Ron S. Dembo and Trond Steihaug, “Truncated-Newton algorithms for
  large-scale unconstrained optimization,” *Mathematical Programming* 26,
  190–212 (1983). [DOI: 10.1007/BF02592055](https://doi.org/10.1007/BF02592055).

The separate legacy identifier `LD_LBFGS_NOCEDAL` is not a Luksan routine or
an alias for PLIS: the pinned NLopt build reports it unavailable and returns
`NLOPT_INVALID_ARGS`. The other 36 header identifiers have NLopt-derived
entry points in the `nlopt` facade, subject to the restrictions in the table
above; that count is not a claim of full behavioral equivalence, all solver
combinations, or full NLopt API coverage.

The relevant NLopt sources carry [LGPL and attribution requirements](https://github.com/stevengj/nlopt/blob/88c424d4f458412787df96fcc95218acbca224fd/src/algs/luksan/COPYRIGHT);
that notice excludes certain subroutines from redistribution. No Luksan
source is included in this Apache-2.0 module.

The benchmark package exposes `nlopt_catalog()` as an initial, structured
inventory of those 44 identifiers, including nominal derivative, bounds,
constraint and reference-build requirements and related nlopt4m solvers.
These entries describe the pinned upstream catalog, not the availability of
an installed NLopt library. Comprehensive runtime capability detection and the
remaining per-algorithm controls and stopping criteria are still planned.
To print the inventory as JSONL, run
`moon run benchmarks/cmd --target native --release -- --nlopt-catalog`.
`NloptAlgorithm::assess` can screen obvious problem-class incompatibilities;
its `Candidate` result is not a guarantee of build availability or applicability,
and subsidiary algorithms must be checked separately.

The unscaled DIRECT regression probes use the asymmetric box
`[-9,9] x [-1,1]`: both `search.direct_noscal` and the pinned NLopt 2.11.0
`GN_DIRECT_NOSCAL` first sample along the longer physical side and continue
along it, while the scaled solver also samples the other side. This narrow
geometry check is not a full trace or convergence comparison.
The locally biased searches use the longest side as the selection size and
select at most one minimum-value rectangle per size, as described in the
[DIRECTGO survey](https://arxiv.org/abs/2107.02205) for Gablonsky and Kelley's
DIRECT-l. Ties use insertion order rather than claiming NLopt's tie behavior.
The reference probe checks the initial unscaled geometry of
`GN_DIRECT_L_NOSCAL` and a three-dimensional non-cubic split of `GN_DIRECT_L`;
selection and convergence remain to be compared more broadly.
The original `search.direct_l_rand` chooses one side uniformly among those
within 5% of the longest side, using its own per-call random stream. A
reference probe checks that scaled `GN_DIRECT_L_RAND` chooses different axes
over multiple seeds; matching seeds do not make the original search's random
stream or trajectories match NLopt. The separate `search.nlopt_gn_direct_l_rand`
uses the NLopt MT19937 stream, and two seeded trajectories have been checked
against the pinned reference.
On the pinned 2.11.0 build, a near-equal-width box and seed 19 produce the
same first five evaluations for all three `GN_DIRECT*_NOSCAL` variants.
This limited observation should not be generalized to all runs; in particular
nlopt4m's randomized unscaled solver divides one near-longest side at a time.
`search.crs2_lm` uses a seeded population, simplex reflection, and a local
mutation after failed reflections. A reference probe checks the supplied
initial point, minimum population size, and one-evaluation budget for pinned
`GN_CRS2_LM`; the random streams and complete trajectories differ.
The separate `search.nlopt_gn_crs2_lm` reproduces the pinned generator and
selection rules: two seeds, plateau ties, fixed-coordinate elimination, and
function and weighted-coordinate tolerance stops are checked against NLopt-C.
Its evaluation limit can be exceeded, as in the
reference, and this narrow evidence does not establish full equivalence.
`search.mlsl_nelder_mead` adds random MLSL with a bounded Nelder-Mead
subsidiary solver and a shared evaluation budget. It uses exact unit-ball
volume in the clustering radius, does not exclude candidates near box
boundaries, and only treats a stagnated local search as a refined point for
clustering. `search.mlsl_halton_nelder_mead` reuses this search with an
unscrambled Halton sequence rather than NLopt's Sobol sequence. The gradient
counterparts use projected gradient and request value and gradient even
during sampling. Arbitrary subsidiary solvers and Sobol sampling are not yet
available in those original methods. The separate `search.nlopt_gn_mlsl`
and its `search.nlopt_g_mlsl` alias use NLopt's private seeded random stream,
Stirling-based clustering radius, boundary screening and default local-step
heuristic with a choice of NLopt-derived Nelder–Mead, Subplex or COBYLA. Their shared
evaluation budget and seeded traces are checked against NLopt-C. An explicit
nonzero local step tolerance is required; additional subsidiary solvers,
time limits and cancellation remain future work. The separate
`search.nlopt_gn_mlsl_lds` and `search.nlopt_g_mlsl_lds` use NLopt's Sobol
direction table, support 1–1111 dimensions, and skip the largest power of two
below `10 * dimension + population` before sampling. The pinned Sobol table,
skip and selected local-solver trajectories are checked against NLopt-C. A private
seeded random stream is only used if the 32-bit Sobol sequence is exhausted.
`search.nlopt_mlsl_slsqp` adds a gradient-based SLSQP subsidiary for both
sampling variants. The pinned `mlsl_slsqp_test.c` checks selected points,
budget limits and propagation of a local roundoff failure. On a local failure,
NLopt returns the best point from the start of that sampling round, not a later
sample. The combined MoonBit callback always supplies gradients.
COBYLA local roundoff or iteration-limit failures raise a numerical error.
The `benchmarks/reference_probe/mlsl_cobyla_test.c` fixture checks selected
random and Sobol trajectories against the pinned NLopt build:

```sh
cc -std=c11 -O2 -Wall -Wextra -Werror -IPATH_TO_NLOPT/src/api \
  benchmarks/reference_probe/mlsl_cobyla_test.c \
  -LPATH_TO_NLOPT_BUILD -Wl,-rpath,PATH_TO_NLOPT_BUILD \
  -lnlopt -lm -o mlsl-cobyla-test
./mlsl-cobyla-test
```

For the AUGLAG/COBYLA fixture, use the same command with
`auglag_cobyla_test.c` in place of `mlsl_cobyla_test.c`. It checks selected
constrained and unconstrained trajectories and budget overshoot. Local
COBYLA roundoff or iteration-limit failures raise a numerical error.
Use `auglag_eq_cobyla_test.c` to check selected `AUGLAG_EQ` cases with
inequalities passed to COBYLA; independently check those inequalities in
the returned point because the outer feasibility flag does not include them.

To regenerate the direction table from the pinned NLopt checkout:

```sh
moon run --target native benchmarks/reference_probe/generate_sobol_table.mbtx PATH_TO_NLOPT/src/util/soboldata.h internal/rng/nlopt_sobol_data.mbt
moon fmt
```

As in the pinned implementation, partially fixed coordinates still consume
random draws in the random variant and give a zero clustering radius in both;
integer division in its Stirling approximation also yields a zero radius in
one dimension. Fully fixed boxes are still evaluated until a stopping
condition, matching the pinned MLSL implementation.
These checks do not establish full equivalence.

The internal PRAXIS MINFIT, axis-update and quadratic-extrapolation fixtures
can be checked directly against the pinned NLopt source and its build (replace
both paths, and substitute `praxis_axes_test.c` or `praxis_quad_test.c`):

```sh
cc -std=c11 -O2 -Wall -Wextra -Werror \
  -IPATH_TO_NLOPT/src/algs/praxis -IPATH_TO_NLOPT/src/util \
  -IPATH_TO_NLOPT/src/api -IPATH_TO_NLOPT_BUILD \
  benchmarks/reference_probe/praxis_minfit_test.c \
  -LPATH_TO_NLOPT_BUILD -Wl,-rpath,PATH_TO_NLOPT_BUILD \
  -lnlopt -lm -o praxis-minfit-test
./praxis-minfit-test
```

For complete-solver traces, compile the pinned reference similarly, using
`praxis_trace3_test.c` for the three-dimensional case:

```sh
cc -std=c11 -O2 -Wall -Wextra -Werror -IPATH_TO_NLOPT/src/api \
  benchmarks/reference_probe/praxis_trace_test.c \
  -LPATH_TO_NLOPT_BUILD -Wl,-rpath,PATH_TO_NLOPT_BUILD \
  -lnlopt -lm -o praxis-trace-test
./praxis-trace-test
```

These fixtures check only the listed problem configurations.

The COBYLA reference fixtures also use the pinned source:

```sh
cc -std=c11 -O2 -Wall -Wextra -Werror \
  -IPATH_TO_NLOPT/src/algs/cobyla -IPATH_TO_NLOPT/src/util \
  -IPATH_TO_NLOPT/src/api -IPATH_TO_NLOPT_BUILD \
  benchmarks/reference_probe/cobyla_initial_test.c \
  -LPATH_TO_NLOPT_BUILD -Wl,-rpath,PATH_TO_NLOPT_BUILD \
  -lnlopt -lm -o cobyla-initial-test
./cobyla-initial-test
cc -std=c11 -O2 -Wall -Wextra -Werror \
  -IPATH_TO_NLOPT/src/algs/cobyla -IPATH_TO_NLOPT/src/util \
  -IPATH_TO_NLOPT/src/api -IPATH_TO_NLOPT_BUILD \
  benchmarks/reference_probe/cobyla_trstlp_test.c \
  -LPATH_TO_NLOPT_BUILD -Wl,-rpath,PATH_TO_NLOPT_BUILD \
  -lnlopt -lm -o cobyla-trstlp-test
./cobyla-trstlp-test
cc -std=c11 -O2 -Wall -Wextra -Werror -IPATH_TO_NLOPT/src/api \
  benchmarks/reference_probe/cobyla_trace_test.c \
  -LPATH_TO_NLOPT_BUILD -Wl,-rpath,PATH_TO_NLOPT_BUILD \
  -lnlopt -lm -o cobyla-trace-test
./cobyla-trace-test
cc -std=c11 -O2 -Wall -Wextra -Werror -IPATH_TO_NLOPT/src/api \
  benchmarks/reference_probe/cobyla_stops_test.c \
  -LPATH_TO_NLOPT_BUILD -Wl,-rpath,PATH_TO_NLOPT_BUILD \
  -lnlopt -lm -o cobyla-stops-test
./cobyla-stops-test
cc -std=c11 -O2 -Wall -Wextra -Werror -IPATH_TO_NLOPT/src/api \
  benchmarks/reference_probe/cobyla_edges_test.c \
  -LPATH_TO_NLOPT_BUILD -Wl,-rpath,PATH_TO_NLOPT_BUILD \
  -lnlopt -lm -o cobyla-edges-test
./cobyla-edges-test
```

The trust-region fixtures cover selected feasible, infeasible and degenerate
linear models, not the complete optimizer. The MoonBit helper rejects nonfinite
inputs and reports a non-full step for a zero gradient with an empty active
set instead of relying on the reference's out-of-bounds workspace access.
The end-to-end fixtures check selected bounded and unbounded runs, including
an equality and an inequality, different step signs and sizes, fixed axes,
evaluation budgets, target, function and coordinate tolerances. The callback
and constraint conventions and unsupported features of the MoonBit entry
point are documented on `search.nlopt_ln_cobyla`; these fixtures do not prove
complete equivalence or cover every numerical edge case.

The in-progress MMA dual-model fixture exercises the pinned C implementation
directly, including fixed coordinates and inactive NaN constraints:

```sh
cc -std=c11 -O2 -Wall -Wextra -Werror \
  -IPATH_TO_NLOPT/src/algs/mma -IPATH_TO_NLOPT/src/util \
  -IPATH_TO_NLOPT/src/api -IPATH_TO_NLOPT_BUILD \
  benchmarks/reference_probe/mma_dual_test.c \
  -LPATH_TO_NLOPT_BUILD -Wl,-rpath,PATH_TO_NLOPT_BUILD \
  -lnlopt -lm -o mma-dual-test
./mma-dual-test
```

The `mma_unconstrained_test.c`, `mma_recursive_test.c`,
`mma_constrained_test.c` and `mma_nan_test.c` fixtures additionally check
selected unconstrained and constrained trajectories, stops, and the internal
inactive-NaN behavior. Compile them with the same command, substituting the
fixture filename. The public MoonBit API intentionally rejects NaN callbacks;
these fixtures do not establish complete equivalence.

The `ccsaq_dual_test.c` and `ccsaq_solver_test.c` fixtures use the same compile
command to check the non-preconditioned quadratic dual model and selected
solver trajectories against the pinned source.

The in-progress `bobyqa_adjust_test.c`, `bobyqa_update_test.c`,
`bobyqa_prelim_test.c`, `bobyqa_trsbox_test.c` and `bobyqa_altmov_test.c`
fixtures check initial-point adjustment, the interpolation model, selected
trust-region subproblems and alternative geometry moves directly; compile them
with the same command after replacing the MMA include path with
`PATH_TO_NLOPT/src/algs/bobyqa` and the fixture filename.
`bobyqa_scaling_test.c` checks the pinned rescaling utilities and the
BOBYQA radius calculation with reversed and unequal coordinate steps.
The internal iteration is checked by `bobyqa_solver_trace.c`, using the same
compile command, and MoonBit tests for selected quadratic and nonquadratic
trajectories, stopping conditions, and a box-boundary optimum.
`bobyqa_public_test.c` uses the ordinary public-API probe compile command and
checks the public solver's selected stops, fixed and unbounded coordinates,
three-dimensional case, rescaling and tolerances. Near an exact minimum,
floating-point differences can alter the evaluation at which a strict
improvement triggers a function-tolerance stop.
The rescue setup (origin shift and provisional interpolation geometry) and
original-point reinstatement are tested separately, including nonzero
implicit curvature, an active bound, and duplicate interpolation points.
`bobyqa_rescue_selection_test.c` and `bobyqa_rescue_complete_test.c` use the
ordinary BOBYQA fixture compile command. The latter forces degenerate inputs
directly into rescue, not a naturally occurring solver rescue event.
To reproduce the setup comparisons, generate a different instrumented copy and
compile the fixture with optimization disabled (the injected early return can
otherwise provoke upstream uninitialized-variable warnings):

```sh
moon run benchmarks/reference_probe/instrument_bobyqa_rescue.mbtx --target native -- \
  PATH_TO_NLOPT/src/algs/bobyqa/bobyqa.c \
  TEMP_DIRECTORY/bobyqa-rescue-instrumented.c
cc -std=c11 -O0 -Wall -Wextra -Werror \
  -ITEMP_DIRECTORY -IPATH_TO_NLOPT/src/algs/bobyqa \
  -IPATH_TO_NLOPT/src/util -IPATH_TO_NLOPT/src/api -IPATH_TO_NLOPT_BUILD \
  benchmarks/reference_probe/bobyqa_rescue_setup_test.c \
  -LPATH_TO_NLOPT_BUILD -Wl,-rpath,PATH_TO_NLOPT_BUILD \
  -lnlopt -lm -o bobyqa-rescue-setup-test
./bobyqa-rescue-setup-test
```

To check the Lagrange weights, both point-selection stages, quadratic-model
updates, origin shift and least-norm safeguard, instrument a separate copy of
the pinned C source and compile the trace fixture against it (never overwrite
the upstream source). The fixture also forces one model gradient and counter to
exercise the otherwise rare safeguard replacement branch:

```sh
moon run benchmarks/reference_probe/instrument_bobyqa.mbtx --target native -- \
  PATH_TO_NLOPT/src/algs/bobyqa/bobyqa.c \
  TEMP_DIRECTORY/bobyqa-instrumented.c
cc -std=c11 -O2 -Wall -Wextra -Werror \
  -ITEMP_DIRECTORY -IPATH_TO_NLOPT/src/algs/bobyqa \
  -IPATH_TO_NLOPT/src/util -IPATH_TO_NLOPT/src/api -IPATH_TO_NLOPT_BUILD \
  benchmarks/reference_probe/bobyqa_lagrange_trace.c \
  -LPATH_TO_NLOPT_BUILD -Wl,-rpath,PATH_TO_NLOPT_BUILD \
  -lnlopt -lm -o bobyqa-lagrange-trace
./bobyqa-lagrange-trace
```

The in-progress `newuoa_models_test.c`, `newuoa_update_test.c`,
`newuoa_trust_region_test.c`, `newuoa_bounded_trust_test.c`, and
`newuoa_geometry_test.c`, and `newuoa_bounded_geometry_test.c` check the
pinned quadratic, Lagrange and spherical-constraint callbacks, selected
interpolation-update sign branches,
bounded and unbounded trust-region and geometry steps. Use
the ordinary BOBYQA fixture command with
`PATH_TO_NLOPT/src/algs/newuoa` as the algorithm include path.
For the geometry fixtures, add `-fno-inline` to avoid unrelated compiler
maybe-uninitialized warnings in the upstream complete solver.
The `newuoa_denominator_test.c` fixture uses the same command with `-O0`
and checks artificial denominator-repair states, including two sign
partitions, a parallel initial direction and bounded clipping. Like the
pinned implementation, bounded repair clips the returned step after computing
the other outputs, which still describe the unclipped step.
The MoonBit components report singular denominators or nonfinite arithmetic
as errors instead of propagating nonfinite values. The public NEWUOA solvers
connect these components and expose only a subset of NLopt's stopping options.
The initialization fixture additionally instruments a separate source copy
to capture the state immediately before the main loop:

```sh
moon run --target native benchmarks/reference_probe/instrument_newuoa_initial.mbtx \
  PATH_TO_NLOPT/src/algs/newuoa/newuoa.c PATH_TO_SCRATCH/newuoa-instrumented.c
cc -std=c11 -O2 -fno-inline -Wall -Wextra -Werror \
  -IPATH_TO_SCRATCH -IPATH_TO_NLOPT/src/algs/newuoa \
  -IPATH_TO_NLOPT/src/util -IPATH_TO_NLOPT/src/api -IPATH_TO_NLOPT_BUILD \
  benchmarks/reference_probe/newuoa_initial_test.c \
  -LPATH_TO_NLOPT_BUILD -Wl,-rpath,PATH_TO_NLOPT_BUILD \
  -lnlopt -lm -o newuoa-initial-test
./newuoa-initial-test
```

The instrumentation refuses to overwrite an existing output. The bounded
initialization clips evaluated points to the box, while retaining the
unclipped interpolation displacements, as in the pinned implementation.
`newuoa_initial_stop_test.c` uses the ordinary NEWUOA fixture command with
`-O0` to check evaluation limits and strict stop-value comparisons, including
bounded objective samples. The internal initialization result records the
best evaluated point separately on an early stop; a partial model is not a
valid starting model for the main iteration.
For the in-progress `newuoa_lagrange_values_test.c`, use
`instrument_newuoa_lagrange.mbtx` in the same way, name the output
`newuoa-lagrange-instrumented.c`, and compile with `-O0` instead of `-O2`.
It checks the update vector and coefficient in one natural solver state and
artificial sign-partition and nonzero-BMAT states, including the geometry-step
case where the stored squared radius differs from the step's squared length.
The similarly instrumented `newuoa_model_update_test.c` uses
`instrument_newuoa_model_update.mbtx` and output name
`newuoa-model-update-instrumented.c` to check model replacement in one natural
state and one artificial state with a nonzero implicit Hessian coefficient.
`newuoa_shift_test.c` uses `instrument_newuoa_shift.mbtx` and output name
`newuoa-shift-instrumented.c` to compare artificial base-shift states with
two sign partitions; the MoonBit test also checks quadratic-model invariance.
`newuoa_least_norm_test.c` uses `instrument_newuoa_least_norm.mbtx` and output
name `newuoa-least-norm-instrumented.c`, compiled with `-O0`, to check the
three-test least-Frobenius-norm model reset with two sign partitions. These
are artificial states, not complete solver trajectories.
`newuoa_solver_test.c` uses the ordinary NEWUOA fixture command with `-O0`
to check 15-point bounded and unbounded quadratic trajectories, convergence,
and objective and function-tolerance stops. The MoonBit bounded trajectory is
compared with a `1e-3` coordinate tolerance due to accumulated MMA numerical
differences; these limited cases do not establish full equivalence.
`newuoa_public_test.c` uses the ordinary public-API fixture command and checks
unequal steps, a fixed axis, selected stops, and the pinned bounded solver's
out-of-bounds returned point after clipped initialization.
The in-progress `slsqp_householder_test.c` uses the ordinary fixture command
with `PATH_TO_NLOPT/src/algs/slsqp` as the algorithm include path and `-O0`.
It checks selected Householder construction, application, strided and aliased
cases. `slsqp_nnls_test.c` uses the same command to compare selected NNLS
solutions, transformed states, rank-deficient and underdetermined systems,
and active-set deletion. `slsqp_ldp_test.c` checks selected feasible,
incompatible and empty-constraint least-distance problems.
`slsqp_lsi_test.c` checks selected constrained and unconstrained
least-squares solutions, rank deficiency and incompatible constraints.
`slsqp_hfti_test.c` checks selected full-rank, rank-deficient,
underdetermined and threshold-dependent least-squares problems.
`slsqp_lsei_test.c` checks selected equality and inequality combinations,
multipliers and failure modes. In the fixed C routine when equalities fix all
variables, the norm is left untouched and inequalities are not checked;
the internal MoonBit result represents the missing norm explicitly.
`slsqp_lsq_test.c` checks selected LDL-based quadratic subproblems, bounds,
incompatible inequalities and the artificial restoration coordinate.
`slsqp_ldl_test.c` checks selected positive and negative rank-one updates.
`slsqp_bfgs_test.c` checks LDL operations for selected ordinary and
Powell-damped BFGS updates, including a non-diagonal three-dimensional factor.
`slsqp_core_test.c` checks selected reverse-communication traces, an iteration
limit and the pinned routine's relaxed convergence after an infeasible
restoration. `slsqp_public_test.c` uses the public pinned C library to check
selected evaluation budgets, best infeasible and feasible points, mixed
constraints and stopping conditions against the MoonBit driver and public
API tests. The core uses inexact line search only. These fixtures do not
establish full equivalence or guarantee feasibility.
`auglag_slsqp_test.c` uses the pinned public C library to check selected
gradient AUGLAG and AUGLAG_EQ budgets, SLSQP steps and an impossible
inequality. These are limited correctness comparisons, not proof of parity.
`ags_nlopt_test.c` uses the pinned public C library to check selected AGS
budgets, sequential constraints, target stopping and fixed-coordinate cases
against the MoonBit tests. These fixtures do not establish full equivalence.
`orig_direct_nlopt_test.c` records pinned C outcomes and initial trials for
both original DIRECT variants on one constrained and one unconstrained case.
The two unconstrained ports have also been checked against selected budgets,
plateaus and fixed-coordinate cases; `orig_direct_3d_test.c` covers one 3D
quadratic. At a budget of 20, the selected 2D runs use 23 or 29 objective
evaluations. `orig_direct_stops_test.c` covers selected target, relative
volume and rectangle-measure stops and their priority over the budget.
The constrained cases remain reference baselines only.
The upstream original DIRECT implementation is MIT-licensed; its notice is
retained in `THIRD_PARTY_NOTICES`. The internal `nlopt_orig_direct` package
includes initial rectangle generation, division and candidate selection,
with selected component-level C checks in
`orig_direct_init_test.c`, `orig_direct_rectangles_test.c` and
`orig_direct_choose_test.c`. Nonlinear constraints remain unimplemented.

`search.subplex` orders free coordinates by normalized progress and performs
bounded Nelder-Mead searches in adaptive subspaces, sharing the objective
budget and cancellation across searches. It uses a single normalized step
and its own step-update and local stopping rules, unlike NLopt's Sbplx.
A pinned-reference probe checks the initial point and a one-evaluation
budget only; trajectory and convergence equivalence are not established.
`search.isres` combines stochastic ranking with self-adaptive log-normal
mutation and differential variation. It accepts value-only equalities and
inequalities, uses a shared constraint tolerance and reports the best feasible
point (or the least-violating point). Its random stream, normalized mutation
scales, survivor selection and constraint handling differ from NLopt. The
pinned reference probe checks only the initial point, both constraint callback
types and the one-evaluation limit, not full ISRES equivalence.
The separate `search.nlopt_gn_isres` reproduces the pinned stochastic ranking,
Gaussian mutation, differential variation and best-point rule. Constrained
and unconstrained trial checkpoints and per-constraint, function and weighted
coordinate tolerances have been checked against NLopt-C. It reports the
reference-selected point even when infeasible.
`search.esch` combines single-point recombination, Cauchy-distributed
coordinate replacement and elitist parent selection. It uses independent
per-coordinate mutation and a truncated Cauchy distribution centered in the
box, rather than NLopt's exact sampling and fixed mutation count. The pinned
reference probe checks only the initial point and one-evaluation limit.
The separate `search.nlopt_gn_esch` uses NLopt's Cauchy rejection sampling,
fixed-count mutation, and MT19937 stream; two multi-generation seeded traces,
fixed-coordinate elimination, and initial stopping are checked against the
pinned C reference. NLopt ESCH does not use function or coordinate tolerances.
`search.cobyla` constructs coordinate-simplex linear models of the objective
and constraints, then solves a regularized elastic subproblem within normalized
box-shaped trust bounds. It accepts both equality and inequality constraints,
normalizes model constraint rows, and returns the best feasible evaluated
point, or the least-violating point if none is feasible. It rebuilds its
simplex each iteration and uses a quadratic subproblem, not NLopt's COBYLA
implementation; it is not verified equivalent. The pinned probe checks the
initial point, both constraint callback types and a one-evaluation limit.
`search.quadratic_search` independently interpolates a full quadratic model
from axial and mixed-coordinate evaluations and uses a dense spherical
trust-region solve followed by box clipping. Unlike BOBYQA and NEWUOA, it
rebuilds the model rather than updating a smaller interpolation set, and
does not solve the box-constrained subproblem directly. It can require many
more evaluations and is not verified equivalent. The pinned probe checks the
initial point and a one-evaluation limit for `LN_NEWUOA_BOUND` only.
`search.unbounded_quadratic_search` uses the same
full-model strategy without bounds and measures its step sizes in absolute
units. A separate pinned `LN_NEWUOA` probe checks only the initial point and
one-evaluation limit in the absence of bounds.
`constrained.ccsaq` constructs convex separable quadratic models for a
gradient objective and nonlinear inequalities, solves a bounded dual with
an L1 infeasibility penalty, and retries when a trial violates model
conservativeness. It requires finite box bounds, does not support equalities
or preconditioning, and uses independent dual and stopping rules. The
pinned `LD_CCSAQ` probe checks only the initial point, gradient callbacks,
inequality callback and one-evaluation budget for that independent method.
Separately, `constrained.nlopt_ld_ccsaq` ports NLopt's default non-preconditioned
quadratic model and recursive MMA dual iterations. It accepts infinite bounds
and inequalities but rejects equality and nonfinite callback values.
`constrained.mma` uses rational convex separable models with adaptive moving
asymptotes and shares the bounded-dual, constraint and error semantics of the
quadratic variant. Its asymptote update, penalty and dual solver differ from
NLopt's. The pinned `LD_MMA` probe checks only the initial point, gradient
callbacks, inequality callback and one-evaluation budget for that independent
method. Separately, `constrained.nlopt_ld_mma` ports NLopt's default rational
model and recursive MMA dual iterations. It accepts infinite bounds and
inequalities, rejects equality and nonfinite callback values, and returns
NLopt's selected point even when it is infeasible. Selected reference
comparisons are described above; full equivalence is not claimed.

An optional standalone C smoke probe can inspect an installed NLopt build
without adding it to the MoonBit solver dependencies:

```sh
cc -std=c11 -O2 -Wall -Wextra benchmarks/reference_probe/probe.c -lnlopt -lm -o nlopt-probe
./nlopt-probe nlopt-probe.jsonl
./nlopt-probe nlopt-probe-matrix.jsonl --matrix
```

The output file must not already exist. Each row records the runtime NLopt
version and the raw setup or optimization result for a two-dimensional
bounded sphere, using COBYLA as the subsidiary optimizer when needed. A
positive or negative result is evidence for that one configuration only, not
a complete capability or performance test. Library diagnostics may appear on
standard output; the JSONL records are written separately to the requested
file. Record the header, library build options and compiler separately. The
installed reference must be the pinned version for baseline comparisons.
The optional matrix mode runs each identifier on the bounded, unbounded and
partially bounded Sphere, and on bounded Sphere with either or both of
`x[0] - 0.5 <= 0` and `x[1] - 0.25 = 0` (tolerance `1e-8`). In partially
bounded records `null` bounds denote negative or positive infinity. An
additional `active_box` case minimizes `(x[0]-4)^2 + x[1]^2` within
`[-2,2]^2`; its constrained minimum is 4 at `[2,0]`.
The `active_constraints` case minimizes Sphere in that box with
`1 - x[0] <= 0` and `x[1] - 0.25 = 0`, whose minimum is 1.0625 at
`[1,0.25]`. Its inequality gradient is `[-1,0]` in the NLopt convention;
the corresponding nlopt4m constraint is `x[0] - 1 >= 0` with gradient
`[1,0]`. This case also records first objective evaluation at a feasible
point with value at most `1.062501`, the best feasible point, and the best
feasible point within 100 objective evaluations. Scoring uses `1e-8` for
both constraint and bound violations; an evaluation after the requested
budget remains in the raw hit field but is not a budget success.
Rows identify the case, the failing setup step or optimization phase, raw
status, final point, each constraint residual, objective and constraint
callback/gradient counts, and the number of objective calls outside the
specified bounds. No observed out-of-bounds calls in a smoke run does not
prove that bounds are enforced for all problems. A positive status does not
establish feasibility, accuracy, general support for constraints or parity;
inspect the final residual and problem class. The matrix uses the same fixed
COBYLA subsidiary and time limit, so other local choices and expensive
algorithms require separate investigation.
To join the full eight-case output with the nominal catalog, run:

```sh
moon run benchmarks/capability_compare --target native --release -- nlopt-probe-matrix.jsonl
```

Each JSONL row retains the raw probe and separately reports the catalog
assessment and observed status. The command rejects duplicate, incomplete,
unexpected-version or differently configured matrices, and also accepts
complete older six- and seven-case output; it cannot authenticate the input or prove
algorithm availability or solution feasibility.

Progress: the probe was run against NLopt 2.11.0 at commit `88c424d`, built
with GCC 13.3, C++ and Luksan enabled. Its 44 identifiers matched the MoonBit
inventory; 43 returned positive codes on this smoke case and the legacy
`LD_LBFGS_NOCEDAL` returned `NLOPT_INVALID_ARGS`. These are smoke results, not
algorithm parity or benchmark results.
`benchmarks/reference_probe/luksan_nlopt_test.c` records a further bounded,
anisotropic quadratic for the seven Luksan identifiers at four evaluation
budgets. In this fixed build, some truncated-Newton runs exceed the requested
budget and can even return success after doing so; the legacy Nocedal
identifier returns `NLOPT_INVALID_ARGS` without evaluating the objective.
These observations are reference fixtures, not implementations or evidence
of general equivalence. The Luksan sources have LGPL-2.1-or-later terms and
additional notices, while some listed subroutines are not redistributable;
they have not been incorporated into this Apache-2.0 module.

Run the Luksan fixture against that pinned build with:

```sh
cc -std=c11 -O2 -Wall -Wextra -Werror -IPATH_TO_NLOPT/src/api \
  benchmarks/reference_probe/luksan_nlopt_test.c \
  -LPATH_TO_NLOPT_BUILD -Wl,-rpath,PATH_TO_NLOPT_BUILD \
  -lnlopt -lm -o luksan-nlopt-test
./luksan-nlopt-test
```

The seven-case matrix on that build produced 44 rows per case: bounded,
unbounded, partially bounded, inequality, equality and both constraints had
respectively 43, 23, 23, 14, 9 and 9 positive optimization statuses; the
active-bound case had 41. On that case `LN_NEWUOA` returned a positive status
but evaluated outside the box twice and finished near `[4,0]`, illustrating
why its nominal unbounded classification is not contradicted by a positive
status. These counts describe the probe configurations, not validated
solutions or a complete capability matrix.
On the new active-constraint case, 9 of 44 algorithms returned positive
optimization statuses. COBYLA and SLSQP both reached the known solution
in the fixed-build smoke run but returned the evaluation-limit status; the
MoonBit SQP test solves the same constraints without box enforcement.
These smoke results do not establish parity.

For an initial constrained family comparison, rebuild the probe and generate a
**new** matrix, then run:

```sh
./nlopt-probe nlopt-scored-matrix.jsonl --matrix
(set -C; moon run benchmarks/constrained_compare --target native --release -- nlopt-scored-matrix.jsonl > constrained-pair.jsonl)
```

The comparator selects and validates the pinned `LD_SLSQP` active-constraint
record, runs nlopt4m `sqp_with_restoration` from the same `[1,1]`, and emits
the raw reference record and local outcome. Both score the same feasible target
and 100-objective-call budget. NLopt uses native bounds; MoonBit expresses
them as four additional inequalities. NLopt counts objective and constraint
callbacks separately, while MoonBit uses combined callbacks and separately
reports synthetic subproblem evaluations. NLopt has a two-second limit and
its `stopval=1e-6` is below the feasible optimum; MoonBit uses KKT tolerances.
The comparator does not measure or compare time, and emits a record before
reporting solver failures. Old unscored probe records cannot be compared.
For the fixed-build smoke case both first reached the feasible target at
objective evaluation 2; SLSQP then hit its evaluation limit while MoonBit
stopped at its KKT tolerance. One deterministic case is not algorithm parity.

To compare the separate NLopt-derived SLSQP implementation on the same case:

```sh
moon run benchmarks/constrained_compare --target native --release -- nlopt-scored-matrix.jsonl --nlopt-slsqp
```

In the pinned smoke run, both reached the feasible target at evaluation 2
and stopped at the 100-evaluation limit with the same reported point and
value. The MoonBit combined callback supplies gradients every time, whereas
the C reference requested them on 19 calls. The reference has a two-second
time limit and MoonBit does not. This is one correctness comparison, not a
performance benchmark or proof of general equivalence.

The same scored matrix can compare the independently implemented
`search.cobyla` family with pinned `LN_COBYLA`:

```sh
moon run benchmarks/constrained_compare --target native --release -- nlopt-scored-matrix.jsonl --cobyla
```

In the pinned smoke run, NLopt first reached the feasible target at evaluation
4 and used all 100 objective calls; nlopt4m first reached it at evaluation 7
and reported `Stagnated` after 55 calls. The nlopt4m best point was within the
specified `1e-8` feasibility tolerance, so its objective can be slightly below
the exact constrained optimum. These are one-case observations, not evidence
of algorithm equivalence or a timing benchmark. NLopt retains its two-second
limit and stop value; nlopt4m uses its own step-stagnation criterion.

For the separate NLopt-derived solver, use:

```sh
moon run benchmarks/constrained_compare --target native --release -- nlopt-scored-matrix.jsonl --nlopt-cobyla
```

In the pinned smoke run, both reached the feasible target at evaluation 4,
used 100 evaluations, and returned `[1, 0.25]` with objective `1.0625`.
The comparison uses the reference's default initial steps `[1, 1]`; its
two-second limit is not supported on the MoonBit side. This one-case result is
not a performance benchmark or a proof of equivalence.

Use `--isres` instead of `--cobyla` to compare the stochastic-ranking family.
In the pinned run, neither implementation found a point feasible to `1e-8`
within 100 evaluations, and neither met the target. The output preserves null
feasible scores rather than treating an infeasible objective as a success.
The nlopt4m record also reports its best violation beyond tolerance. Equal
seed values do not imply matching random streams; this single run is not a
statistical comparison.

Use `--nlopt-isres` to compare the separately implemented NLopt-derived ISRES
with the same pinned `NLOPT_GN_ISRES` record:

```sh
moon run benchmarks/constrained_compare --target native --release -- nlopt-scored-matrix.jsonl --nlopt-isres
```

In the pinned smoke case, both used 100 objective evaluations, selected
approximately `[1.0431401945, 0.2451087903]` with objective `1.1482197844`,
and found no feasible point at `1e-8`. The nlopt4m record reports the selected
point's raw squared penalty, not the original variant's violation beyond
tolerance. The C run has a two-second limit; the MoonBit run does not. This
one-case correctness comparison neither certifies parity nor measures timing.

For the NLopt-derived AUGLAG comparison, generate a separate reference record
with matching Nelder–Mead settings rather than the matrix's COBYLA subsidiary:

```sh
./nlopt-probe nlopt-auglag.jsonl --auglag
moon run benchmarks/constrained_compare --target native --release -- nlopt-auglag.jsonl --nlopt-auglag
```

Both use relative local coordinate tolerance `0.05` and a 100-call budget; the
C subsidiary additionally has a 100-call local limit. In the pinned smoke
case both performed 101 calls, reported approximately
`[1.00156498, 0.20926762]` and objective `1.04692534`, and did not hit the
feasible target. Both observed a best feasible point `[1.5, 0.25]` with value
`2.3125` within budget; the reported optimizer point is infeasible at `1e-8`.
The C reference retains its two-second time limit; MoonBit has none. This is
one correctness comparison, not a timing benchmark or proof of parity.

Upstream's [COPYING file at the pinned commit](https://github.com/stevengj/nlopt/blob/88c424d4f458412787df96fcc95218acbca224fd/COPYING)
states that its default combined build with Luksan is governed by LGPL
version 2.1 or later; builds without Luksan have different terms. This
reference is an external, separately built dependency, not vendored here.

### Staged implementation and acceptance gates

1. **Freeze the baseline and comparison contract.** Pin the NLopt release,
   commit, build options, compiler, and license details for each result;
   detect actual algorithm availability in that build. NLopt's optional C++
   algorithms and Luksan-dependent algorithms require particular build
   configurations. Define an algorithm/capability registry covering finite
   and infinite bounds, gradients, nonlinear equalities and inequalities,
   local optimizers, initial steps, population, seeds, and supported stopping
   criteria. Preserve native NLopt status codes alongside nlopt4m termination
   reasons. **Gate:** every identifier has an explicit status and supported
   problem classes; unavailable and unsupported combinations are reported.
2. **Maintain the comparison harness without delaying missing algorithms.** Extend the
   existing `benchmarks/` catalog and runner with a versioned experiment
   manifest and separate nlopt4m-native and NLopt-C adapters. Keep the C
   dependency optional and isolated from the solver packages. Use one shared
   problem definition where feasible; if the C adapter needs separate
   implementations, test objective values, gradients, constraints, and
   transformations against the MoonBit oracle at recorded points before
   timing. Provide a smoke comparison for L-BFGS and Nelder-Mead on their
   common supported domains, explicitly labeled as family comparisons.
   **Gate:** repeatable paired records, oracle agreement, failure propagation,
   and tests for missing NLopt and unavailable algorithms. The current
   baseline is sufficient to begin implementing missing methods; expand the
   harness as needed for each method rather than waiting for the full matrix.
3. **Implement shared semantics and high-priority methods.** Add evaluation
   accounting, optional gradients, bounds and constraint plumbing, stop
   criteria, initial steps, and local-solver composition as needed without
   changing existing APIs unintentionally. Translate NLopt's `c(x) <= 0`
   convention to nlopt4m's `g(x) >= 0`, including Jacobian signs. Implement
   COBYLA, BOBYQA, DIRECT/DIRECT-L and MMA, and compare the existing SQP and
   augmented-Lagrangian methods with SLSQP and AUGLAG. **Gate:** each method
   has deterministic correctness and failure tests, budget and stopping
   tests, and a native comparison over its supported problem classes.
4. **Complete the catalog in families.** Add the remaining DIRECT variants,
   NEWUOA, Subplex and PRAXIS; then CCSAQ, variable-metric and truncated
   Newton variants; then ISRES, ESCH, MLSL, StoGO and AGS. Resolve
   legacy variants and original DIRECT separately. For stochastic and
   low-discrepancy variants, test reproducibility and population behavior,
   without assuming matching seed values imply matching random streams.
   **Gate:** every identifier is implemented and tested, or explicitly
   blocked with its reason and a tracked resolution; full coverage is not
   claimed while any are blocked.
5. **Publish the comparison and maintain it.** Run the full applicable
   algorithm/problem matrix and retain raw records, manifests, summaries,
   exclusions, hardware and software metadata. Re-run the inventory and
   regression suite when the pinned NLopt version or build options change.
   A C-compatible public interface is a separate decision, not a prerequisite
   for benchmarking. Review per-algorithm upstream licenses and attribution
   before reusing or translating source; the comparison dependency's license
   and distribution obligations must also be assessed.

### Benchmark protocol

- **Cases:** start with the existing 35-problem catalog and smoke suite;
  add constrained problems with known feasible optima, active bounds,
  equality and inequality constraints, ill conditioning, and failures.
  Include smooth, nonsmooth, multimodal, noisy, small and larger dimensions.
  Test each algorithm only on supported cases and publish the complete
  capability/exclusion matrix. The present runner checks feasibility for
  `SimplexQp` and `DiskLinear` but its seven selections do not pass nonlinear
  constraints to their solvers; that is not yet a constrained-solver benchmark.
- **Identical inputs:** record actual initial points, bounds, constraint
  tolerances, dimensions, objective and derivative modes, instance
  transformations, parameters, and seeds. Use paired instances and starts
  where applicable; record algorithm-specific initialization where not.
  Verify transformed reference points remain feasible and their reference
  values valid before using them as targets.
- **Comparable stopping:** use a known or independently validated reference
  value and multiple fixed target gaps, with feasibility required for a hit.
  Measure work to the same target rather than assuming equal `ftol`/`xtol`
  implies equal accuracy. Record objective, gradient, and constraint calls,
  finite-difference probes, wall time, final value, violation, and raw stop
  reason separately. NLopt's `maxeval` can overshoot; record actual work and
  use a documented common-budget comparison rather than silently clipping it.
  Account for setup, target checking, and independent validation consistently.
- **Measurements:** run optimized native builds of both implementations on
  the same machine, with recorded compiler/toolchain versions and flags.
  Warm up, repeat, interleave solver order, and report variability. Separate
  end-to-end solver time from objective/callback and instrumentation cost;
  include both inexpensive and costlier objectives. Do not mix results from
  different build configurations or environments.
- **Statistics and output:** retain per-run JSONL/CSV and configuration
  identity, then report success/feasibility rates, objective gaps and
  violations at budget, first-hit evaluations and time, and target curves.
  Compute expected running time as total hit cost plus unsuccessful-run
  cost divided by the number of hits; report it as unavailable when there are
  no hits, and show errors and early termination separately. Include paired
  comparisons and uncertainty across seeds/instances, not just best runs.
  Noise-free target scoring and noisy recommendation scoring must remain
  separate; never let a noisy solver see a hidden true target.

The existing runner already provides seeded instances, target histories,
monotonic timing, noise, and grouped ERT summaries, but its record schema is
partial and its local gradient solvers do not enforce the benchmark box.
Extend it rather than treating its current outputs as a finished NLopt-C
benchmark. Preserve existing record compatibility or version any new schema.


## Quick start

```mbt check
///|
test {
  let result = @nlopt4m.minimize(
    x => {
      let a = x[0] - 3.0
      let b = x[1] + 2.0
      (0.5 * (a * a + b * b), [a, b])
    },
    [0.0, 0.0],
    algorithm=Bfgs,
  )
  assert_true(result.termination is GradientTolerance)
  assert_true((result.x[0] - 3.0).abs() < 1.0e-6)
  assert_true((result.x[1] + 2.0).abs() < 1.0e-6)
}
```

The callback supplies both value and analytic gradient, including for
line-search trials. Steepest descent is the default. Callback errors normally
propagate; `minimize(..., recover_errors=true)` can retain the last completed
local iterate after a failure. Budget and iteration stops are not convergence.
Dense quasi-Newton methods use quadratic space; L-BFGS uses linear space per
stored update.

The projected-gradient solver defaults to a feasible-direction gradient norm.
`unit_step_mapping=true` and `project_initial=true` select the corresponding
upstream behaviors. Equality-constrained Newton methods require a Lagrangian
Hessian and reject inequalities. Population search supports observers and
cancellation; `EvaluationContext` exposes checked evaluations and best-point
recovery for custom algorithms. Optional step and value stagnation tests do
not certify convergence.

## Source layout and imports

MoonBit compiles each directory with a `moon.pkg` as a package; the root
package re-exports the solver functions and types for the quick-start API.
Tests for each family live alongside its implementation.

| Directory | Contents |
| --- | --- |
| `local/` | Gradient, quasi-Newton, Newton-CG and trust-region solvers |
| `bounded/` | Projected gradient |
| `search/` | Value-only local searches, population searches and evaluation context |
| `constrained/` | Quadratic and nonlinear constrained solvers |
| `least_squares/`, `scalar/` | Residual-based and one-dimensional solvers |
| `line_search/`, `linear_algebra/` | Reusable line searches and dense solve |
| `common/`, `internal/` | Shared public types and internal numerical helpers |
| `benchmarks/`, `tests/api/` | Benchmark catalog/commands and facade integration tests |

Callers may import the root package or a family package such as
`qchen-fdii-cardc/nlopt4m/local`. Re-exported enum variants work when their
type is inferred or qualified, for example
`@nlopt4m.Algorithm::Lbfgs(10)`. After the package split, package-qualified
variant shortcuts such as `@nlopt4m.Lbfgs(10)` and
`@nlopt4m.NewtonLagrange` are not available; use the type-qualified form.

## Benchmarks

Run `moon bench --target native --release` for the current sphere
microbenchmarks. A preliminary seeded benchmark runner with a 35-problem
catalog and a six-problem smoke suite is available
with `moon run benchmarks/cmd --target native --release`; it emits JSONL and
`-- --summary` emits grouped evaluation and elapsed-time ERT instead. Use `-- --catalog`
to run all 35 problems, optionally combined with `--summary`. By default each problem uses six algorithms and three seeds; selectors can
change both. Add `--shift` and/or `--rotate` to create
recorded affine instances using a fixed instance seed independent of solver
seeds. Instance, noise, and benchmark global-solver streams follow the Rust
benchmark's ChaCha8 protocol. Recorded transformation coefficients remain
authoritative for exact replay. Timings use a monotonic clock. Add for example
`--noise gaussian --noise-level 0.01 --noise-seed 17` for independent
observation noise; `uniform` and `laplace` are also supported. Target hits use noise-free values,
and noisy recommendations are scored separately outside the solver budget.
Select individual experiments with, for example,
`--problem sphere --algorithms lbfgs,de --seeds 0..3 --dimension 4
--budget-per-dimension 1000`. The `smooth` and `global` suites are also
available via `--suite`.
The optional `external-pattern` benchmark exercises `EvaluationContext` with
a deterministic midpoint start; select it with `--algorithms external-pattern`.
Use `--csv` to emit CSV rows with an embedded JSON record instead of JSONL.
The embedded record remains nlopt4m's partial schema, not nlopt4r's schema.
`--upstream-records` emits the nlopt4r record shape in
JSONL, or in CSV when combined with `--csv`. Environment fields that cannot
be collected portably are marked unavailable; `rustc` is marked not applicable.
Combined with `--summary`, it emits upstream-shaped summaries as JSONL.
Summaries keep different derivative modes and initialization streams separate;
`summarize_grouped` also groups mixed run sets in first-seen order.
The benchmark package can read and validate upstream JSONL or CSV with
`read_upstream_jsonl` or `read_upstream_csv`, and group imported records by
environment with `summarize_imported`.
Imported counts must fit `Int32`, and dimensions are limited to 128.
To summarize an existing file on the native target, run
`moon run benchmarks/summarize --target native -- records.jsonl` (or `.csv`).
Use `--reference-start` to match the initial-point stream of nlopt4r's
native NLopt comparison harness instead of its regular benchmark runner.
The upstream record schema cannot record this choice, so keep those runs
separate from ordinary benchmark records when summarizing them in nlopt4r.
`benchmark_start` returns the exact seeded start for local benchmark runs so
an external reference adapter can use the same point. Population algorithms
and `external-pattern` use separate initialization. The opt-in `direct`
benchmark starts at the box center and records `box-center`; changing only
the seed does not give independent DIRECT runs on an untransformed,
noise-free problem.
Export starts as JSONL, for example:
`moon run benchmarks/cmd --target native --release -- --starts --problem sphere --dimension 2 --seeds 0..3 --reference-start`.
Solver failures are included in run records and cause a nonzero exit after all
selected runs finish. This runner does not bundle native NLopt.

An experimental standalone NLopt-C adapter supports Sphere, Rosenbrock,
Rastrigin and Booth with
`LD_LBFGS`, `LD_VAR1`, `LD_VAR2`, `LN_NELDERMEAD` and `GN_DIRECT`. For Sphere, the exported reference start for seed 0 is
`[2.0907541542656185,-0.3407827771038985]`:

```sh
cc -std=c11 -O2 -Wall -Wextra -Werror benchmarks/reference_probe/sphere_bench.c -lnlopt -lm -o sphere-bench
./sphere-bench sphere-lbfgs.jsonl LD_LBFGS 0 reference-chacha8 2 1000 2.0907541542656185 -0.3407827771038985
./sphere-bench sphere-nelder.jsonl LN_NELDERMEAD 0 reference-chacha8 2 1000 2.0907541542656185 -0.3407827771038985
(set -C; moon run benchmarks/cmd --target native --release -- --sphere-records --problem sphere --algorithms lbfgs,nelder-mead --seeds 0..1 --dimension 2 --budget-per-dimension 1000 --reference-start > sphere-local.jsonl)
moon run benchmarks/sphere_compare --target native --release -- sphere-local.jsonl sphere-lbfgs.jsonl sphere-nelder.jsonl
```

The adapter takes a new output file, algorithm, seed, initialization label,
dimension, per-dimension budget, and exactly that many coordinates. The seed
and label identify the provided start; the adapter does not generate or verify
seeded starts. For `GN_DIRECT`, use `box-center` and zero coordinates: the
adapter verifies this center and supplies the finite scoring box as solver
bounds. Its seed is a record identifier, not a random start. Sphere and Rastrigin have
their optimum at this center, so they are not meaningful convergence tests
for this algorithm. It records the actual coordinates, library version, budget, raw NLopt
result, call counts, first feasible target hit, best feasible point and timing.
Version 3 also records the first hits for objective values `1e-2`, `1e-4`
and `1e-6` without stopping at the looser targets.
It also reports whether the hit occurred within the requested budget and the
best feasible point observed within that budget; these remain distinct from
the raw hit and final result when NLopt overshoots. `within_budget_seconds`
is measured at the budget-th callback, or at solver termination if it stops
earlier; raw total time is retained separately.
L-BFGS and the variable-metric comparisons are unbounded, like the current
MoonBit gradient runners; Nelder-Mead uses
`[-5,5]` bounds and an initial step of 1. Both use target `1e-6`, but other
solver stopping rules and implementation details differ. NLopt can exceed
its evaluation limit. The two adapters currently have different bookkeeping,
so their timings are exploratory, not a controlled performance comparison.
Use the pinned NLopt build, record build and machine metadata separately, and
do not treat this limited prototype as the planned full comparison harness.
The C and MoonBit tests independently check Sphere objective and gradient
at `[1,2]` and `[5,-5]`, Rosenbrock at `[1,2,3]` and `[-3,3]`, and
Rastrigin at `[0.25,0.5]`, and Booth at `[0,0]` and `[2,-1]`;
the C test also checks box-boundary scoring:

```sh
cc -std=c11 -O2 -Wall -Wextra -Werror benchmarks/reference_probe/sphere_bench_test.c -lnlopt -lm -o sphere-bench-test
./sphere-bench-test
moon test benchmarks --target native --deny-warn
```

`--sphere-records` emits versioned MoonBit JSONL records with the actual
initial point and the complete original run record. It requires `--problem
sphere` and only `bfgs`, `lbfgs`, `nelder-mead` and/or `direct`; it rejects transforms, noise,
summary and other incompatible options. Record the target and build metadata
separately, and compare the emitted coordinates with the C adapter input.
The comparator accepts one MoonBit JSONL file and one or more NLopt JSONL
files, matches records independently of ordering, validates the regenerated
start, seed, settings, target and budget accounting, and emits paired JSONL
with both raw records and evaluation costs. It rejects missing or duplicate
pairs, malformed records and mixed NLopt runtime versions. NLopt hits after
the requested budget do not count as within-budget hits.
Paired schema version 2 includes per-target raw first-hit evaluations and
times, within-budget hit flags and costs. Reference schema version 2 records
remain supported but only supply the `1e-6` target; missing looser targets
are not treated as misses.

For Rosenbrock, append `--rosenbrock` to the adapter command and use
`--comparison-records --problem rosenbrock` for MoonBit records. Rosenbrock
requires dimension at least 2 and uses the scoring box `[-3,3]`.
Nelder-Mead uses the same box and a step of `0.1 * 6`; the gradient methods
remain unbounded and are scored only inside the box. The comparator and
summaries distinguish problems, including when input files are combined.
Similarly, `--rastrigin` and `--comparison-records --problem rastrigin`
select the multimodal Rastrigin problem (dimension at least 1), with scoring
box `[-5.12,5.12]` and Nelder-Mead step `0.1 * 10.24`. A local solver may
terminate at a nonglobal minimum; such runs count as misses, not errors.
Booth uses `--booth` and `--problem booth`, requires dimension 2, and uses
the box `[-10,10]` with a Nelder-Mead step of 2. Unlike Sphere and Rastrigin,
its minimizer `[1,3]` is not at the box center, making it a useful DIRECT
comparison.

The MoonBit BFGS baseline can also be compared separately with NLopt's two
variable-metric variants on the same exported start:

```sh
./sphere-bench sphere-var1.jsonl LD_VAR1 0 reference-chacha8 2 1000 2.0907541542656185 -0.3407827771038985
./sphere-bench sphere-var2.jsonl LD_VAR2 0 reference-chacha8 2 1000 2.0907541542656185 -0.3407827771038985
(set -C; moon run benchmarks/cmd --target native --release -- --sphere-records --problem sphere --algorithms bfgs --seeds 0..1 --dimension 2 --budget-per-dimension 1000 --reference-start > sphere-bfgs.jsonl)
moon run benchmarks/sphere_compare --target native --release -- --targets-summary sphere-bfgs.jsonl sphere-var1.jsonl
moon run benchmarks/sphere_compare --target native --release -- --targets-summary sphere-bfgs.jsonl sphere-var2.jsonl
```

These are family comparisons (`bfgs-var1` and `bfgs-var2`), not claims that
the update or line search is equivalent. Compare each variant separately:
the pairing key intentionally rejects multiple reference records for one
local run.

For an automated multi-seed smoke run from the repository root, first compile
`sphere-bench` against the pinned NLopt build, then run:

```sh
moon run --target native benchmarks/run_sphere.mbtx ./sphere-bench /tmp/nlopt4m-sphere-run 0 2 2 1000 "NLopt commit and build options; compiler and flags" 1 2
```

The arguments are the adapter, a **new** output directory, first UInt64 seed,
seed count, dimension, per-dimension budget, a user-supplied reference build
description (including its license and build options), and optional warmup
and repeat counts (default 0 and 1). The optional final family argument
`bfgs-var1` or `bfgs-var2` selects the corresponding BFGS family comparison
instead of the default L-BFGS and Nelder-Mead pair; `direct` selects the
DIRECT-style comparison. Supply both warmup and
repeat counts when selecting a family:

```sh
moon run --target native benchmarks/run_sphere.mbtx ./sphere-bench /tmp/nlopt4m-var1-run 0 2 2 1000 "NLopt commit, license, build options, compiler and flags" 1 2 bfgs-var1
```

An optional problem argument after the family selects Rosenbrock, Rastrigin
or Booth
(the default is Sphere):

```sh
moon run --target native benchmarks/run_sphere.mbtx ./sphere-bench /tmp/nlopt4m-rosen-run 0 2 2 1000 "NLopt commit, license, build options, compiler and flags" 1 2 default rosenbrock
```

For DIRECT use `count=1`: the two solvers are deterministic and the seed
does not vary their start or objective. Separate repetitions measure timing,
not independent optimization trials. For example:

```sh
moon run --target native benchmarks/run_sphere.mbtx ./sphere-bench /tmp/nlopt4m-direct-run 0 1 2 100 "NLopt commit, license, build options, compiler and flags" 1 2 direct rosenbrock
```

For an off-center DIRECT comparison, replace the final arguments with
`0 1 2 300 "NLopt commit, license, build options, compiler and flags" 1 2 direct booth`
and use a new output directory. In one pinned-build Booth smoke run, nlopt4m
and NLopt reached `1e-6` after 509 and 481 evaluations respectively.
This single deterministic case does not establish parity or performance.

In one smoke run of this two-dimensional Rosenbrock setup, the 200-evaluation
budget produced best values 0.0733 for nlopt4m and 0.01235 for NLopt 2.11.0;
neither reached `1e-6`. This is a single exploratory comparison, not evidence
of algorithmic equivalence or a statistical performance ranking.

Each warmup uses the first seed for the selected comparisons and is excluded from
summaries; each repeat has separate raw records and summaries so repeated
measurements are not mistaken for independent seeds. With a single repeat,
the measured files are stored directly in the output directory.
The script verifies runtime version 2.11.0, alternates
implementation order, retains individual records and diagnostics, writes a
manifest with toolchain, revision, dirty status and machine information, then
validates and writes paired JSONL. It refuses to overwrite an existing
directory and leaves partial records available if a command fails. The build
description is not independently verified. Each run starts a fresh process,
so warmups do not warm solver state; instrumentation overhead is not matched.
Explicit solver failures are retained and counted while other pairs continue;
the script exits nonzero after writing results if any solver failed. Missing
adapters, malformed records and other execution failures stop the run.
The accompanying `summary.jsonl` in each repeat groups pairs by algorithm and configuration,
reports paired hit outcomes and errors, and computes ERT as total hit-or-miss
cost divided by the number of hits. ERT is null when no run hits; target hits
and errors are counted separately. Its time figures remain exploratory.
With version 3 reference records, `targets-summary.jsonl` additionally groups
those same statistics by all three targets. It can also be generated directly:

```sh
moon run benchmarks/sphere_compare --target native --release -- --targets-summary sphere-local.jsonl sphere-lbfgs.jsonl sphere-nelder.jsonl
```

This mode rejects legacy reference records rather than inventing missing
target outcomes; `--summary` continues to summarize only `1e-6`.
The additional `summary-intervals.jsonl` and, with version 3 reference
records, `targets-summary-intervals.jsonl` use summary schema 2 to report
95% Wilson intervals for each implementation's hit rate and the paired hit
rate difference (local-only minus reference-only, divided by runs). The
corresponding direct modes are `--summary-intervals` and
`--targets-summary-intervals`; the existing summary modes remain schema 1.
These binomial intervals assume independent, representative seed outcomes;
consecutive deterministic seeds do not establish that assumption. They do
not quantify paired-difference or timing uncertainty, and errors remain
separately counted as well as being non-hits.

Prototype check: with the pinned NLopt 2.11.0 build described above, the
two-dimensional Sphere example above reached the target in 3 evaluations for
L-BFGS and 54 for Nelder-Mead; the corresponding MoonBit runs also first hit
at 3 and 54. An L-BFGS run with start `[2,1]` and budget 2 reached the target
only on evaluation 3, and is therefore not a within-budget hit. These are
single smoke runs, not evidence of general equivalence or comparative speed.

## Development and release

To browse the local API documentation, run `moon doc --serve` and open
`http://127.0.0.1:3000/index.html#/qchen-fdii-cardc/nlopt4m/members`.

Run `moon fmt`, `moon check --target all --deny-warn`, and
`moon test --target all --deny-warn`. `moon test --target all --release`
also checks optimized builds. The package can be validated with
`moon publish --dry-run`; actual publication is a separate action.

## License

Apache-2.0; see [LICENSE](LICENSE). NLopt-derived code and MT19937 also have
third-party notices in [THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES); include
the applicable notices with binary distributions.