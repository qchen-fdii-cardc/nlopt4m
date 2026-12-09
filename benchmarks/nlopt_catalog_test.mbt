///|
test "NLopt catalog exposes distinct identifiers and honest alignment" {
  let catalog = @benchmarks.nlopt_catalog()
  assert_eq(catalog.length(), 44)
  let seen : Map[String, Bool] = Map([])
  for algorithm in catalog {
    assert_false(seen.contains(algorithm.id))
    seen[algorithm.id] = true
    assert_true(algorithm.id.has_prefix("NLOPT_"))
    match (algorithm.alignment, algorithm.related_solver) {
      (Related, Some(_)) | (Missing, None) => ()
      _ => fail("inconsistent alignment for \{algorithm.id}")
    }
  }
  assert_true(seen.contains("NLOPT_GN_DIRECT_L_RAND_NOSCAL"))
  assert_true(seen.contains("NLOPT_LD_LBFGS_NOCEDAL"))
  assert_true(seen.contains("NLOPT_G_MLSL_LDS"))
  assert_true(seen.contains("NLOPT_AUGLAG_EQ"))
  let copy = @benchmarks.nlopt_catalog()
  catalog.clear()
  assert_eq(copy.length(), 44)
}

///|
test "NLopt catalog distinguishes constraints and build requirements" {
  let catalog = @benchmarks.nlopt_catalog()
  for algorithm in catalog {
    match algorithm.id {
      "NLOPT_GN_DIRECT" => {
        assert_true(algorithm.alignment is Related)
        assert_true(algorithm.related_solver is Some("search.nlopt_gn_direct"))
      }
      "NLOPT_GN_DIRECT_NOSCAL" => {
        assert_true(algorithm.alignment is Related)
        assert_true(
          algorithm.related_solver is Some("search.nlopt_gn_direct_noscal"),
        )
      }
      "NLOPT_GN_DIRECT_L" => {
        assert_true(algorithm.alignment is Related)
        assert_true(
          algorithm.related_solver is Some("search.nlopt_gn_direct_l"),
        )
      }
      "NLOPT_GN_DIRECT_L_NOSCAL" => {
        assert_true(algorithm.alignment is Related)
        assert_true(
          algorithm.related_solver is Some("search.nlopt_gn_direct_l_noscal"),
        )
      }
      "NLOPT_GN_DIRECT_L_RAND" => {
        assert_true(algorithm.alignment is Related)
        assert_true(
          algorithm.related_solver is Some("search.nlopt_gn_direct_l_rand"),
        )
      }
      "NLOPT_GN_DIRECT_L_RAND_NOSCAL" => {
        assert_true(algorithm.alignment is Related)
        assert_true(
          algorithm.related_solver
          is Some("search.nlopt_gn_direct_l_rand_noscal"),
        )
      }
      "NLOPT_GN_CRS2_LM" => {
        assert_true(algorithm.alignment is Related)
        assert_true(algorithm.related_solver is Some("search.nlopt_gn_crs2_lm"))
      }
      "NLOPT_GN_ESCH" => {
        assert_true(algorithm.alignment is Related)
        assert_true(algorithm.related_solver is Some("search.nlopt_gn_esch"))
      }
      "NLOPT_GN_MLSL" | "NLOPT_G_MLSL" => {
        assert_true(algorithm.alignment is Related)
        assert_true(algorithm.related_solver is Some("search.nlopt_gn_mlsl"))
        assert_true(algorithm.subsidiary)
      }
      "NLOPT_GN_MLSL_LDS" | "NLOPT_G_MLSL_LDS" => {
        assert_true(algorithm.alignment is Related)
        assert_true(
          algorithm.related_solver is Some("search.nlopt_gn_mlsl_lds"),
        )
        assert_true(algorithm.subsidiary)
      }
      "NLOPT_GD_MLSL" => {
        assert_true(algorithm.alignment is Related)
        assert_true(algorithm.related_solver is Some("search.nlopt_gd_mlsl"))
      }
      "NLOPT_GD_MLSL_LDS" => {
        assert_true(algorithm.alignment is Related)
        assert_true(
          algorithm.related_solver is Some("search.nlopt_gd_mlsl_lds"),
        )
      }
      "NLOPT_LN_COBYLA" => {
        assert_true(algorithm.constraints is EqualitiesAndInequalities)
        assert_true(algorithm.derivative is ValueOnly)
        assert_true(algorithm.alignment is Related)
        assert_true(algorithm.related_solver is Some("search.nlopt_ln_cobyla"))
      }
      "NLOPT_GN_ORIG_DIRECT" => {
        assert_true(algorithm.constraints is Inequalities)
        assert_true(algorithm.alignment is Related)
        assert_true(
          algorithm.related_solver is Some("search.nlopt_gn_orig_direct"),
        )
      }
      "NLOPT_GN_ORIG_DIRECT_L" => {
        assert_true(algorithm.constraints is Inequalities)
        assert_true(algorithm.alignment is Related)
        assert_true(
          algorithm.related_solver is Some("search.nlopt_gn_orig_direct_l"),
        )
      }
      "NLOPT_GN_ISRES" => {
        assert_true(algorithm.alignment is Related)
        assert_true(algorithm.related_solver is Some("search.nlopt_gn_isres"))
        assert_true(algorithm.constraints is EqualitiesAndInequalities)
      }
      "NLOPT_LD_MMA" => {
        assert_true(algorithm.constraints is Inequalities)
        assert_true(algorithm.derivative is Gradient)
        assert_true(algorithm.alignment is Related)
        assert_true(
          algorithm.related_solver is Some("constrained.nlopt_ld_mma"),
        )
      }
      "NLOPT_LD_CCSAQ" => {
        assert_true(algorithm.alignment is Related)
        assert_true(
          algorithm.related_solver is Some("constrained.nlopt_ld_ccsaq"),
        )
        assert_true(algorithm.constraints is Inequalities)
      }
      "NLOPT_LD_SLSQP" => {
        assert_true(algorithm.alignment is Related)
        assert_true(
          algorithm.related_solver is Some("constrained.nlopt_ld_slsqp"),
        )
        assert_true(algorithm.constraints is EqualitiesAndInequalities)
      }
      "NLOPT_AUGLAG_EQ" | "NLOPT_LN_AUGLAG_EQ" => {
        assert_true(algorithm.constraints is SubsidiaryInequalities)
        assert_true(algorithm.subsidiary)
        assert_true(algorithm.related_solver is Some("search.nlopt_auglag_eq"))
      }
      "NLOPT_AUGLAG" | "NLOPT_LN_AUGLAG" => {
        assert_true(algorithm.constraints is EqualitiesAndInequalities)
        assert_true(algorithm.related_solver is Some("search.nlopt_auglag"))
        assert_true(algorithm.subsidiary)
      }
      "NLOPT_LD_AUGLAG" => {
        assert_true(algorithm.constraints is EqualitiesAndInequalities)
        assert_true(algorithm.related_solver is Some("search.nlopt_ld_auglag"))
      }
      "NLOPT_LD_AUGLAG_EQ" => {
        assert_true(algorithm.constraints is SubsidiaryInequalities)
        assert_true(
          algorithm.related_solver is Some("search.nlopt_ld_auglag_eq"),
        )
      }
      "NLOPT_LN_NEWUOA" => {
        assert_true(algorithm.bounds is UnconstrainedOnly)
        assert_true(algorithm.alignment is Related)
        assert_true(algorithm.related_solver is Some("search.nlopt_ln_newuoa"))
      }
      "NLOPT_LN_NEWUOA_BOUND" => {
        assert_true(algorithm.alignment is Related)
        assert_true(
          algorithm.related_solver is Some("search.nlopt_ln_newuoa_bound"),
        )
      }
      "NLOPT_LN_BOBYQA" => {
        assert_true(algorithm.alignment is Related)
        assert_true(algorithm.related_solver is Some("search.nlopt_ln_bobyqa"))
      }
      "NLOPT_LN_SBPLX" => {
        assert_true(algorithm.alignment is Related)
        assert_true(algorithm.related_solver is Some("search.nlopt_ln_sbplx"))
      }
      "NLOPT_LN_NELDERMEAD" => {
        assert_true(algorithm.alignment is Related)
        assert_true(
          algorithm.related_solver is Some("search.nlopt_ln_neldermead"),
        )
      }
      "NLOPT_LN_PRAXIS" => {
        assert_true(algorithm.alignment is Related)
        assert_true(algorithm.related_solver is Some("search.nlopt_ln_praxis"))
      }
      "NLOPT_GN_AGS" => {
        assert_true(algorithm.build is Cxx)
        assert_true(algorithm.constraints is Inequalities)
        assert_true(algorithm.alignment is Related)
        assert_true(algorithm.related_solver is Some("search.nlopt_gn_ags"))
      }
      "NLOPT_GD_STOGO" => {
        assert_true(algorithm.build is Cxx)
        assert_true(algorithm.derivative is Gradient)
        assert_true(algorithm.alignment is Related)
        assert_true(algorithm.related_solver is Some("search.nlopt_gd_stogo"))
      }
      "NLOPT_GD_STOGO_RAND" => {
        assert_true(algorithm.build is Cxx)
        assert_true(algorithm.derivative is Gradient)
        assert_true(algorithm.alignment is Related)
        assert_true(
          algorithm.related_solver is Some("search.nlopt_gd_stogo_rand"),
        )
      }
      "NLOPT_LD_LBFGS" => assert_true(algorithm.build is Luksan)
      "NLOPT_LD_LBFGS_NOCEDAL" =>
        assert_true(algorithm.build is LegacyUnavailable)
      _ => ()
    }
  }
}
