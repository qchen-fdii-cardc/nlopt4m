///|
test "ChaCha8 seed zero matches rand_chacha across block boundaries" {
  let expected : Array[UInt64] = [
    13080132717333068652UL, 8594738769458413623UL, 12896916468484187878UL,
    1109962093070354556UL, 16216730426637698681UL, 10137062675859812541UL,
    15292064470292927036UL, 17255573299003615418UL, 14827154245325219424UL,
    2846171648635379208UL, 16246264667462945860UL, 14214208091261382505UL,
    9667108689677074595UL, 6470857422218897632UL, 14103331943422025506UL,
    11854816476310457415UL, 3498097498115789808UL, 7947235694374224222UL,
    11110078703818668722UL, 16384314116487591449UL,
  ]
  let rng = @rng.rust_chacha8(0UL)
  for value in expected {
    assert_eq(rng.uint64(), value)
  }
}

  ///|
  test "ChaCha8 maximum seed matches rand_chacha" {
    let rng = @rng.rust_chacha8(0xffffffffffffffffUL)
    let expected : Array[UInt64] = [
      12619125218144107694UL, 7899558952931569112UL, 7024312652144319452UL,
      7984919490939168151UL,
    ]
    for value in expected {
      assert_eq(rng.uint64(), value)
    }
  }

  ///|
  test "benchmark instance and noise match upstream reference" {
    let instance = transformation(
      Sphere,
      17UL,
      dimension=2,
      shift=true,
      rotate=true,
    ).unwrap()
    assert_true((instance.shift[0] - 1.5895855886362469).abs() < 1.0e-14)
    assert_true((instance.shift[1] - 2.7366719991519872).abs() < 1.0e-14)
    assert_true((instance.rotation[0][0] + 0.9891715074936189).abs() < 1.0e-14)
    assert_true((instance.rotation[0][1] + 0.1467641944167639).abs() < 1.0e-14)
    assert_eq(
      instance_rng(3UL ^ instance_identity(Sphere, 2) ^ 0xe7037ed1a0b428dbUL)
        .uint64(),
      12784255015488648728UL,
    )
    let options : NoiseOptions = {
      distribution: Uniform,
      standard_deviation: 0.1,
      seed: 3UL,
    }
    let sampler : NoiseSampler = {
      options,
      random: instance_rng(12784255015488648728UL),
      draws: 0,
    }
    for _ in 0..<3 {
      ignore(sampler.sample())
    }
    assert_true((sampler.sample() + 0.12707479748172096).abs() < 1.0e-14)
  }
