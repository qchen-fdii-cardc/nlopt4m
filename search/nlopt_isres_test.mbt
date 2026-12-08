///|
test "NLopt ISRES matches constrained seeded multi-generation trials" {
  let seeds : Array[UInt64] = [42UL, 19UL]
  let traces : Array[Array[Array[Double]]] = [
    [
      [0.8, 1.8],
      [0.46398788362281018, 1.1973169683940732],
      [-0.68796271911512696, 0.31198904067240529],
      [-0.88383277566360108, 1.7323522915498704],
      [0.20223002348641761, 1.416145155592091],
      [-0.95883101140839511, 1.9398197043239886],
      [0.66488528160084348, 0.42467822135655231],
      [-0.63635006558579876, 0.36680901970686763],
      [-0.39151551408092455, 1.0495128632644757],
      [-0.13610996271576847, 0.58245828039608383],
      [0.22370578944475894, 0.27898772130408367],
      [-0.41571070292956369, 0.7327236865873834],
      [0.98558844331706674, 0.23866663494750628],
      [-0.0076806851787529773, 0.59060419806957842],
      [0.061443957823843598, 0.85171834945812763],
      [0.74920718044323709, 0.45662019238306928],
      [0.30839405450775248, 0.2840769419674784],
      [0.031154621620544762, 0.27810599353754295],
    ],
    [
      [0.8, 1.8],
      [-0.50612405366734592, 0.27626337495263908],
      [-0.33710687345813706, 0.16599913001378575],
      [0.34395416256093325, 1.6131875963233151],
      [0.965483829088428, 1.2713214695937052],
      [-0.56815348790563935, 1.0980548641685592],
      [0.091119916018452152, 0.46815214629400326],
      [-0.77254831398584112, 0.99931853409790938],
      [-0.69578315515642397, 1.0653721611145393],
      [-0.22598646310690196, 1.3766547668443287],
      [-0.25414568718321418, 1.8923200899267851],
      [0.55471583621341392, 1.2160686061349089],
      [-0.086361180373279806, 0.90343881702223805],
      [-0.4203020940763077, 0.45453362197144442],
      [0.96809642560194065, 1.4862412538338261],
      [-0.73636256022908919, 1.4593521840675669],
      [0.27302526772598146, 0.54155785773884624],
      [0.70648300308117906, 1.4126845177806677],
    ],
  ]
  for index in 0..<2 {
    let calls = Ref(0)
    let result = @nlopt4m.nlopt_gn_isres(
      x => {
        let i = calls.val
        calls.val += 1
        let slot = if i < 12 {
          Some(i)
        } else {
          match i {
            14 => Some(12)
            19 => Some(13)
            27 => Some(14)
            28 => Some(15)
            33 => Some(16)
            41 => Some(17)
            _ => None
          }
        }
        if slot is Some(j) {
          for k in 0..<2 {
            assert_true((x[k] - traces[index][j][k]).abs() < 1.0e-12)
          }
        }
        let a = x[0] - 0.2
        let b = x[1] - 0.7
        {
          value: a * a + 3.0 * b * b,
          equalities: [x[0] - x[1] - 0.1],
          inequalities: [0.8 - x[0] - x[1]],
        }
      },
      [0.8, 1.8],
      [-1.0, 0.0],
      [1.0, 2.0],
      seed=seeds[index],
      population_size=14,
      constraint_tolerance=0.05,
      max_evaluations=42,
    )
    assert_true(result.termination is EvaluationLimit)
    assert_eq(calls.val, 42)
    assert_eq(result.evaluations, 42)
    let expected = if index == 0 {
      0.53072524166200252
    } else {
      0.080644427059362284
    }
    assert_true((result.value - expected).abs() < 1.0e-12)
    assert_false(result.feasible)
  }
}

///|
test "NLopt ISRES matches the all-feasible objective sorting branch" {
  let expected : Array[Array[Double]] = [
    [0.8, 1.8],
    [0.46398788362281018, 1.1973169683940732],
    [-0.68796271911512696, 0.31198904067240529],
    [-0.88383277566360108, 1.7323522915498704],
    [0.20223002348641761, 1.416145155592091],
    [-0.95883101140839511, 1.9398197043239886],
    [0.66488528160084348, 0.42467822135655231],
    [-0.73311031665610171, 1.0165284740712086],
    [0.24202503132276859, 0.68052418279930837],
    [-0.55884089822256322, 0.77748687164663699],
    [0.66202478402608222, 1.0089805112356931],
    [0.64574249700355302, 0.49661375361160642],
  ]
  let calls = Ref(0)
  let result = @nlopt4m.nlopt_gn_isres(
    x => {
      let i = calls.val
      calls.val += 1
      let slot = if i < 8 {
        Some(i)
      } else {
        match i {
          12 => Some(8)
          14 => Some(9)
          20 => Some(10)
          24 => Some(11)
          _ => None
        }
      }
      if slot is Some(j) {
        for k in 0..<2 {
          assert_true((x[k] - expected[j][k]).abs() < 1.0e-12)
        }
      }
      let a = x[0] - 0.2
      let b = x[1] - 0.7
      { value: a * a + 3.0 * b * b, equalities: [], inequalities: [], }
    },
    [0.8, 1.8],
    [-1.0, 0.0],
    [1.0, 2.0],
    seed=42UL,
    population_size=7,
    max_evaluations=25,
  )
  assert_true(result.termination is EvaluationLimit)
  assert_true(result.feasible)
  assert_eq(result.evaluations, 25)
  assert_true((result.value - 0.0029040256245839425).abs() < 1.0e-12)
}

///|
test "NLopt ISRES handles fixed coordinates and feasibility tolerance" {
  let fixed = @nlopt4m.nlopt_gn_isres(
    x => {
      assert_eq(x[1], 3.0)
      let a = x[0] - 0.2
      let b = x[2] - 0.7
      {
        value: a * a + 3.0 * b * b,
        equalities: [x[0] - x[2] - 0.1],
        inequalities: [0.8 - x[0] - x[2]],
      }
    },
    [0.8, 3.0, 1.8],
    [-1.0, 3.0, 0.0],
    [1.0, 3.0, 2.0],
    seed=42UL,
    population_size=14,
    constraint_tolerance=0.05,
    max_evaluations=42,
  )
  assert_true(fixed.termination is EvaluationLimit)
  assert_eq(fixed.evaluations, 42)
  assert_true((fixed.value - 0.53072524166200252).abs() < 1.0e-12)
  let result = @nlopt4m.nlopt_gn_isres(
    _ => { value: 0.0, equalities: [0.03], inequalities: [-0.02], },
    [0.0],
    [-1.0],
    [1.0],
    seed=42UL,
    constraint_tolerance=0.05,
    max_evaluations=1,
    target_value=1.0,
  )
  assert_true(result.termination is StopValue)
  assert_true(result.feasible)
  assert_eq(result.penalty, 0.0)
  assert_eq(result.evaluations, 1)
}

///|
test "NLopt ISRES rejects changed constraint shapes and invalid tolerances" {
  let calls = Ref(0)
  try
    @nlopt4m.nlopt_gn_isres(
      _ => {
        calls.val += 1
        { value: 0.0, equalities: [], inequalities: [], }
      },
      [0.0],
      [-1.0],
      [1.0],
      seed=42UL,
      constraint_tolerance=-0.1,
    )
  catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected invalid constraint tolerance")
  }
  assert_eq(calls.val, 0)
  try
    @nlopt4m.nlopt_gn_isres(
      _ => {
        calls.val += 1
        {
          value: 0.0,
          equalities: if calls.val == 1 {
            []
          } else {
            [0.0]
          },
          inequalities: [],
        }
      },
      [0.0],
      [-1.0],
      [1.0],
      seed=42UL,
    )
  catch {
    @nlopt4m.OptimizeError::InvalidEvaluation(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected changed constraint count")
  }
}
