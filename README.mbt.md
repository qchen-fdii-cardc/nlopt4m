# nlopt4m

An early-stage, pure MoonBit nonlinear optimization library, inspired by
[nlopt4r](https://github.com/qchen-fdii-cardc/nlopt4r). It is not a binding
to NLopt and does not yet provide nlopt4r or NLopt solver/API parity.

Currently it provides local, unconstrained steepest descent with Armijo
backtracking and an analytic gradient. It has no native dependencies.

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
  )
  assert_true(result.termination is GradientTolerance)
  assert_true((result.x[0] - 3.0).abs() < 1.0e-6)
  assert_true((result.x[1] + 2.0).abs() < 1.0e-6)
}
```

The callback computes both value and gradient for every evaluation, including
line-search trials. It may raise errors, which propagate to the caller.
Evaluation and iteration limits return a non-converged termination reason;
invalid inputs, invalid callback results and failed line searches raise errors.
No local solver guarantees a global optimum.

## Development and release

Run `moon check --target all`, `moon test --target all`, and `moon fmt`.
Before publishing, confirm the module namespace in `moon.mod` belongs to your
Mooncakes account, authenticate with `moon login`, and run
`moon publish --dry-run`. Publishing is a separate, deliberate action.

## License

Apache-2.0; see [LICENSE](LICENSE).