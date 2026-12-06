///|
test "NLopt problem screening excludes unsupported combinations" {
  let algorithms = @benchmarks.nlopt_catalog()
  let problem = @benchmarks.NloptProblemClass::{
    dimension: 2,
    bounds: FiniteBounds,
    inequalities: false,
    equalities: false,
  }
  for algorithm in algorithms {
    match algorithm.id {
      "NLOPT_GN_DIRECT" => {
        assert_true(algorithm.assess(problem) is Candidate)
        assert_true(
          algorithm.assess({ ..problem, bounds: NoBounds, }) is Incompatible(_),
        )
        assert_true(
          algorithm.assess({ ..problem, inequalities: true, })
          is Incompatible(_),
        )
      }
      "NLOPT_LN_NEWUOA" => {
        assert_true(algorithm.assess(problem) is Incompatible(_))
        assert_true(
          algorithm.assess({ ..problem, bounds: NoBounds, }) is Candidate,
        )
      }
      "NLOPT_LD_MMA" => {
        assert_true(
          algorithm.assess({ ..problem, inequalities: true, }) is Candidate,
        )
        assert_true(
          algorithm.assess({ ..problem, equalities: true, }) is Incompatible(_),
        )
      }
      "NLOPT_AUGLAG_EQ" =>
        assert_true(
          algorithm.assess({ ..problem, inequalities: true, equalities: true, })
          is NeedsSubsidiary,
        )
      "NLOPT_GN_AGS" =>
        assert_true(
          algorithm.assess({ ..problem, dimension: 11, }) is Incompatible(_),
        )
      "NLOPT_LD_LBFGS_NOCEDAL" =>
        assert_true(algorithm.assess(problem) is Incompatible(_))
      _ => ()
    }
    assert_true(
      algorithm.assess({ ..problem, dimension: 0, }) is Incompatible(_),
    )
  }
}
