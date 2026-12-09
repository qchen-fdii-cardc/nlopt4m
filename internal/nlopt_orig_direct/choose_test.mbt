///|
test "original DIRECT chooses potentially optimal level heads" {
  let candidates : Array[@nlopt_orig_direct.Candidate] = [
    { id: 1, level: 0, size: 1.0, value: 0.4, flag: 0, },
    { id: 2, level: 1, size: 0.5, value: 0.15, flag: 0, },
    { id: 3, level: 2, size: 0.25, value: 0.1, flag: 0, },
  ]
  assert_eq(
    @nlopt_orig_direct.choose(candidates, 0.1, 0.0, 0.0, no_feasible=false).map(c => {
        c.id
      },
    ),
    [1, 2, 3],
  )
  candidates[1] = { ..candidates[1], value: 0.5, }
  assert_eq(
    @nlopt_orig_direct.choose(candidates, 0.1, 0.0, 0.0, no_feasible=false).map(c => {
        c.id
      },
    ),
    [1, 3],
  )
  assert_eq(
    @nlopt_orig_direct.choose(
      candidates,
      1.0 / 0.0,
      0.0,
      0.0,
      no_feasible=true,
      unscored={ id: 4, level: 1, size: 0.5, value: 0.0, flag: 2, },
    ).map(c => c.id),
    [1],
  )
}

///|
test "original DIRECT appends equal level heads after selected levels" {
  let a : @nlopt_orig_direct.Candidate = {
    id: 1,
    level: 0,
    size: 1.0,
    value: 0.4,
    flag: 0,
  }
  let b : @nlopt_orig_direct.Candidate = {
    id: 2,
    level: 1,
    size: 0.5,
    value: 0.15,
    flag: 0,
  }
  let c : @nlopt_orig_direct.Candidate = {
    id: 3,
    level: 2,
    size: 0.25,
    value: 0.1,
    flag: 0,
  }
  let tie : @nlopt_orig_direct.Candidate = { ..b, id: 4, }
  let later : @nlopt_orig_direct.Candidate = { ..b, id: 5, value: 0.2, }
  let selected = @nlopt_orig_direct.append_ties(
    [a, b, c],
    [[a], [b, tie, later], [c]],
    16,
  )
  assert_eq(selected.map(c => c.id), [1, 2, 3, 4])
  let with_unscored = @nlopt_orig_direct.choose(
    [a, b, c],
    0.1,
    0.0,
    0.0,
    no_feasible=false,
    unscored=later,
  )
  let expanded = @nlopt_orig_direct.append_ties(
    with_unscored,
    [[a], [b, tie, later], [c]],
    16,
  )
  assert_eq(expanded.map(c => c.id), [1, 2, 3, 5, 4, 4])
  try
    @nlopt_orig_direct.append_ties([a, b, c], [[a], [b, tie, later], [c]], 3)
  catch {
    @common.OptimizeError::NumericalFailure(_) => ()
    err => fail("unexpected error: \{Repr(err)}")
  } noraise {
    _ => fail("expected selection capacity failure")
  }
}
