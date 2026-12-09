///|
test "original DIRECT validates stopping options for fixed boxes" {
  try
    @nlopt4m.nlopt_gn_orig_direct(
      x => x[0],
      [1.0],
      [1.0],
      relative_step_tolerance=-1.0,
    )
  catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    err => fail("unexpected error: \{err}")
  } noraise {
    _ => fail("expected invalid step tolerance")
  }
  try
    @nlopt4m.nlopt_gn_orig_direct_l(
      x => x[0],
      [1.0],
      [1.0],
      target_value=1.0 / 0.0,
    )
  catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    err => fail("unexpected error: \{err}")
  } noraise {
    _ => fail("expected invalid target")
  }
}
