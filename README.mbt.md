# nlopt4m

An early-stage, pure MoonBit nonlinear optimization library, inspired by
[nlopt4r](https://github.com/qchen-fdii-cardc/nlopt4r). It is not a binding
to NLopt and does not yet provide nlopt4r or NLopt solver/API parity.

Currently it provides local, unconstrained gradient and quasi-Newton methods
with Armijo backtracking and an analytic gradient, bounded derivative-free
coordinate pattern search and Nelder-Mead, bounded projected gradient, seeded
differential evolution and particle swarm, and scalar golden-section search.
It has no native dependencies.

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

## Development and release

Run `moon check --target all`, `moon test --target all`, and `moon fmt`.
Run `moon bench --target native --release` for the current sphere
microbenchmarks. These are not yet equivalent to nlopt4r's seeded benchmark
catalog, target-hit histories, or ERT reports.
Before publishing, confirm the module namespace in `moon.mod` belongs to your
Mooncakes account, authenticate with `moon login`, and run
`moon publish --dry-run`. Publishing is a separate, deliberate action.

## License

Apache-2.0; see [LICENSE](LICENSE).