# nlopt4m

An early-stage, pure MoonBit nonlinear optimization library, inspired by
[nlopt4r](https://github.com/qchen-fdii-cardc/nlopt4r). It is not a binding
to NLopt and does not yet provide nlopt4r or NLopt solver/API parity.

Currently it provides local, unconstrained gradient and quasi-Newton methods
with Armijo backtracking or opt-in strong-Wolfe search and an analytic gradient, bounded derivative-free
coordinate pattern search and Nelder-Mead, bounded projected gradient, seeded
differential evolution and particle swarm, adaptive QR Levenberg-Marquardt,
convex quadratic programming with linear constraints, nonlinear augmented
Lagrangian and SQP with feasibility restoration, and scalar golden-section
and safeguarded parabolic search. It has no native dependencies.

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

The gradient-based callback computes both value and gradient for every
evaluation, including line-search trials. Pattern search takes a value-only
callback. Callback errors propagate to the caller.
Evaluation and iteration limits return a non-converged termination reason;
invalid inputs, invalid callback results and failed line searches raise errors.
No local solver guarantees a global optimum.
Steepest descent is the default. Normalized gradient, Fletcher-Reeves,
BFGS, limited-memory BFGS, DFP, SR1 and convex Broyden updates are also
available. Dense quasi-Newton methods require quadratic space; L-BFGS uses
linear space per stored update. Both safeguard unreliable updates/directions.
`minimize` can attach its last completed iterate to errors with
`recover_errors=true`; callback errors otherwise propagate unchanged.
Standalone `armijo` and `strong_wolfe` helpers accept trial callbacks and
report the number of trial evaluations.
Local minimization, projected gradient, Newton-CG, trust-region,
Levenberg-Marquardt and nonlinear constrained solvers support opt-in mixed
absolute/relative step and objective stagnation tolerances; these stops do not
certify convergence.
Matrix-free truncated Newton-CG and trust-region CG also accept Hessian-vector
products; `steihaug` exposes the matrix-free quadratic subproblem. A dense
spectral trust-region solver and its quadratic subproblem
support indefinite Hessians, including the hard case.
Equality-constrained Newton-Lagrange and stabilized Lagrangian SQP are
available through `equality_newton`; they use a supplied exact Lagrangian
Hessian and reject inequality constraints.
`projected_gradient_norm` computes the unit-step gradient mapping; the
projected-gradient solver defaults to the feasible-direction gradient norm,
which can differ near a bound. Its `unit_step_mapping=true` and
`project_initial=true` options select the corresponding upstream behaviors.
Population solvers optionally report successful evaluations to an observer
that can cancel a run. `EvaluationContext` also provides checked value and
optional-gradient evaluations, observation, and best-point recovery for custom
solvers. `directional_difference` uses that context for budgeted central
differences; `solve_dense` provides a checked square linear solve.

## Development and release

Run `moon check --target all`, `moon test --target all`, and `moon fmt`.
Run `moon bench --target native --release` for the current sphere
microbenchmarks. A preliminary seeded benchmark runner with the 35-problem
catalog and a six-problem smoke suite is available
with `moon run benchmarks/cmd --target native --release`; it emits JSONL and
`-- --summary` emits grouped evaluation and elapsed-time ERT instead. Use `-- --catalog`
to run all 35 problems, optionally combined with `--summary`. Each problem
uses six algorithms and three seeds. Add `--shift` and/or `--rotate` to create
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
Solver failures are included in run records and cause a nonzero exit after all
selected runs finish.
Before publishing, confirm the module namespace in `moon.mod` belongs to your
Mooncakes account, authenticate with `moon login`, and run
`moon publish --dry-run`. Publishing is a separate, deliberate action.

## License

Apache-2.0; see [LICENSE](LICENSE).