# nlopt4m

An early-stage, pure MoonBit nonlinear optimization library inspired by
[nlopt4r](https://github.com/qchen-fdii-cardc/nlopt4r). It is an independent
implementation, not a binding to NLopt.

The [nlopt4r book](https://www.windtunnel.cn/nlopt4r/) covers theory and
usage ([English edition](https://www.windtunnel.cn/nlopt4r/en/)).

The solver packages have no native optimizer dependency and support MoonBit's
Wasm, Wasm GC, JavaScript, and native targets. The file-summary command is
native-only.

## Current functionality

| Family | Implemented methods |
| --- | --- |
| Unbounded local | Steepest descent, normalized gradient, Fletcher-Reeves, BFGS, L-BFGS, DFP, SR1, convex Broyden, Newton-CG, dense and matrix-free trust regions |
| Bounded | Projected gradient; value-only pattern search and Nelder-Mead |
| Global search | Seeded differential evolution and particle swarm |
| Least squares | Levenberg-Marquardt with QR-based steps |
| Constrained | Convex quadratic programming, augmented Lagrangian, equality-constrained Newton/SQP, and SQP with feasibility restoration |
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
- **Benchmark tools:** the 35-problem catalog and all seven benchmark algorithm
  choices are available, along with upstream-shaped record import and export.
  Six algorithms run by default; `external-pattern` is opt-in. The
  CLI writes to standard output instead of nlopt4r's `--output` file option,
  and existing records are summarized by a separate native command. The
  native NLopt comparison executable and a CLI for replaying a saved record
  are not included. Portable environment fields may be marked unavailable.
- **NLopt:** this project does not expose the NLopt C API or implement its
  complete algorithm catalog. For example, COBYLA, BOBYQA, DIRECT, and MMA
  are not implemented. The available SQP and augmented-Lagrangian solvers
  should not be assumed to reproduce NLopt's corresponding implementations.

## Next stage

The planned next stage is to broaden NLopt algorithm coverage while keeping
the solver core pure MoonBit:

- Add COBYLA for derivative-free constrained optimization and BOBYQA for
  derivative-free, box-constrained local optimization.
- Add DIRECT for bounded global optimization and MMA for gradient-based
  optimization with nonlinear inequalities.
- Compare the existing SQP and augmented-Lagrangian methods with NLopt's
  counterparts, document behavioral differences, and improve compatibility
  where appropriate.
- Add tests and benchmark comparisons for the new methods, including
  constraints, stopping conditions, and evaluation budgets.
- Evaluate an optional NLopt C-compatible interface separately; it must not
  require a native NLopt optimizer dependency in the solver core.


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
Solver failures are included in run records and cause a nonzero exit after all
selected runs finish. This runner does not bundle native NLopt.

## Development and release

To browse the local API documentation, run `moon doc --serve` and open
`http://127.0.0.1:3000/index.html#/qchen-fdii-cardc/nlopt4m/members`.

Run `moon fmt`, `moon check --target all --deny-warn`, and
`moon test --target all --deny-warn`. `moon test --target all --release`
also checks optimized builds. The package can be validated with
`moon publish --dry-run`; actual publication is a separate action.

## License

Apache-2.0; see [LICENSE](LICENSE).