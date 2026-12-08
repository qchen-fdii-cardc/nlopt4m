///|
test "NLopt CRS2-LM matches seeded reference trials and evaluation overshoot" {
  let traces : Array[Array[Array[Double]]] = [
    [
      [0.8, 1.8],
      [-0.25091976230527502, 1.9014286128198323],
      [0.46398788362281018, 1.1973169683940732],
      [-0.68796271911512696, 0.31198904067240529],
      [-0.88383277566360108, 1.7323522915498704],
      [0.20223002348641761, 1.416145155592091],
      [-0.95883101140839511, 1.9398197043239886],
      [1.0, 1.581171812801982],
      [1.0, 1.0958883555742407],
      [1.0, 1.9812162832959086],
      [0.232460120021865, 0.96902264491337775],
      [-0.91949048271607214, 0.083694717191709844],
      [0.22095666489845367, 1.0482345636579606],
      [0.34305956503419649, 0.79226178051268659],
      [0.18253036019015487, 0.63717990392007073],
      [0.0012537100747109509, 0.55725558349683835],
    ],
    [
      [0.8, 1.8],
      [-0.80493279650109684, 1.5224994333497126],
      [-0.50612405366734592, 0.27626337495263908],
      [-0.33710687345813706, 0.16599913001378575],
      [0.34395416256093325, 1.6131875963233151],
      [0.965483829088428, 1.2713214695937052],
      [-0.56815348790563935, 1.0980548641685592],
      [1.0, 0.44952998037778502],
      [0.7689533855524977, 1.3815857145325585],
      [1.0, 0.33926573543893168],
      [1.0, 0.0],
      [1.0, 0.87485728682442299],
      [-0.45607846808106345, 0.15515973066882061],
      [-0.29722452551170475, 0.72121422032706572],
      [1.0, 0.59034981004727982],
    ],
  ]
  let seeds : Array[UInt64] = [42UL, 19UL]
  for index in 0..<2 {
    let calls = Ref(0)
    let result = @nlopt4m.nlopt_gn_crs2_lm(
      x => {
        let i = calls.val
        calls.val += 1
        let slot = if i < 12 {
          Some(i)
        } else {
          match i {
            19 => Some(12)
            29 => Some(13)
            39 => Some(14)
            41 => Some(15)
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
        a * a + 3.0 * b * b
      },
      [0.8, 1.8],
      [-1.0, 0.0],
      [1.0, 2.0],
      seed=seeds[index],
      population_size=7,
      max_evaluations=40,
    )
    assert_true(result.termination is EvaluationLimit)
    assert_eq(calls.val, if index == 0 { 42 } else { 40 })
    assert_eq(result.evaluations, calls.val)
    let expected = if index == 0 {
      0.012144281729560343
    } else {
      0.032661810770891316
    }
    assert_true((result.value - expected).abs() < 1.0e-12)
  }
}

///|
test "NLopt CRS2-LM preserves plateau best and removes fixed coordinates" {
  let plateau = @nlopt4m.nlopt_gn_crs2_lm(
    x => if x[0] < 0.0 { 0.0 } else { 1.0 },
    [0.8],
    [-1.0],
    [1.0],
    seed=42UL,
    population_size=4,
    max_evaluations=100,
  )
  assert_true(plateau.termination is EvaluationLimit)
  assert_eq(plateau.evaluations, 100)
  assert_true((plateau.x[0] - -0.25091976230527502).abs() < 1.0e-12)
  let fixed = @nlopt4m.nlopt_gn_crs2_lm(
    x => {
      assert_eq(x[1], 3.0)
      let a = x[0] - 0.2
      let b = x[2] - 0.7
      a * a + 3.0 * b * b
    },
    [0.8, 3.0, 1.8],
    [-1.0, 3.0, 0.0],
    [1.0, 3.0, 2.0],
    seed=42UL,
    population_size=7,
    max_evaluations=40,
  )
  assert_true(fixed.termination is EvaluationLimit)
  assert_eq(fixed.evaluations, 42)
  assert_true((fixed.value - 0.012144281729560343).abs() < 1.0e-12)
}

///|
test "NLopt CRS2-LM checks limits and population before objective calls" {
  let calls = Ref(0)
  try
    @nlopt4m.nlopt_gn_crs2_lm(
      _ => {
        calls.val += 1
        0.0
      },
      [0.0, 0.0],
      [-1.0, -1.0],
      [1.0, 1.0],
      seed=42UL,
      population_size=2,
    )
  catch {
    @nlopt4m.OptimizeError::InvalidInput(_) => ()
    error => fail("unexpected error: \{error}")
  } noraise {
    _ => fail("expected invalid population")
  }
  assert_eq(calls.val, 0)
  let limited = @nlopt4m.nlopt_gn_crs2_lm(
    _ => 1.0,
    [0.0],
    [-1.0],
    [1.0],
    seed=42UL,
    max_evaluations=1,
  )
  assert_true(limited.termination is EvaluationLimit)
  assert_eq(limited.evaluations, 1)
  let fixed = @nlopt4m.nlopt_gn_crs2_lm(
    x => x[0],
    [2.0],
    [2.0],
    [2.0],
    seed=42UL,
  )
  assert_true(fixed.termination is FixedDomain)
  assert_eq(fixed.evaluations, 1)
}

///|
test "NLopt CRS2-LM uses the low seed bits independently per call" {
  let traces : Array[Array[Array[Double]]] = []
  for seed in [42UL, 4294967338UL, 42UL] {
    let points : Array[Array[Double]] = []
    ignore(
      @nlopt4m.nlopt_gn_crs2_lm(
        x => {
          points.push(x.to_owned())
          x[0] * x[0]
        },
        [0.8],
        [-1.0],
        [1.0],
        seed~,
        population_size=4,
        max_evaluations=20,
      ),
    )
    traces.push(points)
  }
  assert_eq(traces[0], traces[1])
  assert_eq(traces[0], traces[2])
}
