///|
fn check_rescue_selection(
  singular : Bool,
  expected_ids : Array[@nlopt_bobyqa.RescuePoint],
  expected_distances : Array[Double],
  expected_bmat : Array[Array[Double]],
  expected_zmat : Array[Array[Double]],
) -> Unit raise {
  let first = if singular { 0.0 } else { -0.5 }
  let model : @nlopt_bobyqa.QuadraticModel = {
    interpolation: {
      points: [
        [0.0, first, 0.0, 0.5, 0.0, -0.5],
        [0.0, 0.0, 0.5, 0.0, -0.5, 0.5],
      ],
      point: [-0.5, 0.5],
      bmat: [Array::make(8, 0.0), Array::make(8, 0.0)],
      zmat: [Array::make(6, 0.0), Array::make(6, 0.0), Array::make(6, 0.0)],
      best: 5,
    },
    values: [0.41, 0.36, 0.11, 0.96, 1.71, -0.19],
    gradient: [0.1, -0.1],
    hessian: [2.0, 1.0, 4.0],
    implicit_hessian: [0.2, -0.1, 0.3, 0.0, -0.4, 0.05],
  }
  let setup = @nlopt_bobyqa.rescue_setup(
    model,
    [0.0, 0.0],
    [-2.0, -2.0],
    [2.0, 2.0],
    0.3,
  )
  let result = @nlopt_bobyqa.rescue_reinstate(setup)
  assert_eq(result.identifiers, expected_ids)
  assert_eq(result.distances, expected_distances)
  for j in 0..<2 {
    for k in 0..<8 {
      assert_true(
        (result.model.interpolation.bmat[j][k] - expected_bmat[j][k]).abs() <
        1.0e-10,
      )
    }
  }
  for j in 0..<3 {
    for k in 0..<6 {
      assert_true(
        (result.model.interpolation.zmat[j][k] - expected_zmat[j][k]).abs() <
        1.0e-10,
      )
    }
  }
}

///|
test "BOBYQA rescue point selection matches pinned C" {
  check_rescue_selection(
    false,
    [Original, Original, Original, Original, Original, Original],
    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    [
      [2.0, -1.0, 2.0, -1.0, 0.0, -2.0, 0.0, 0.0],
      [-2.0, -2.0, 1.0, 0.0, 1.0, 2.0, 0.0, 0.0],
    ],
    [
      [
        -5.6568542494923397, 0.0, 2.8284271247461774, 0.0, 2.8284271247461863, 0.0,
      ],
      [
        5.9033205788902201, -3.0807954271083329, -0.25827027532644076, -2.8225251517818903,
        0.0, 0.25827027532644564,
      ],
      [
        -3.6264040236646373, 3.8090286867268852, 3.9916533497891313, -0.18262466306224709,
        0.0, -3.9916533497891327,
      ],
    ],
  )
  check_rescue_selection(
    true,
    [Original, Second(1), Original, Original, Original, Original],
    [0.0, -3.0, 0.0, 0.0, 0.0, 0.0],
    [
      [2.4, -1.6666666666666683, 1.8, -1.0, -0.2, -1.3333333333333308, 0.0, 0.0],
      [-1.2, -3.333333333333333, 0.6, 0.0, 0.6, 3.3333333333333344, 0.0, 0.0],
    ],
    [
      [
        -8.1247417541377089, 2.6726124191242562, 4.0623708770688545, 0.53452248382485412,
        2.9933259094191511, -2.1380899352994067,
      ],
      [
        -6.2458917698550751, 5.9862764138037932, 0.93763992670947971, 2.6541259215727973,
        0.0, -3.3321504922310021,
      ],
      [
        2.1017629333081591, -4.8670632029331564, -3.7387129102116292, 0.81847498845173428,
        0.0, 5.685538191384893,
      ],
    ],
  )
}
