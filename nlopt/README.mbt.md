# NLopt-derived solver entry points

This package collects the existing NLopt-derived entry points and their public
types. It is a facade: the solver implementations remain in `search` and
`constrained`, and their existing paths and behavior are unchanged. It does
not expose an NLopt C API or guarantee complete NLopt equivalence.

```mbt check
///|
test {
  let result = @nlopt.nlopt_ln_cobyla(
    x => { value: x[0] * x[0], equalities: [], inequalities: [x[0] - 0.5], },
    [0.8],
    [-1.0],
    [1.0],
    [0.5],
    equality_count=0,
    inequality_count=1,
    step_tolerance={ absolute: 1.0e-6, relative: 0.0, },
  )
  assert_true(result.feasible)
  assert_true((result.x[0] - 0.5).abs() < 1.0e-4)
}
```

Inequalities use the nlopt4m convention `g(x) >= 0`. Supported options and
known limitations are documented on the individual functions and in the
module README. Luksan-dependent algorithms are not implemented in this
package; related methods are not exposed as substitutes.
