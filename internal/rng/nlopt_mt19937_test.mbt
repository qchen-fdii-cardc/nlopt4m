///|
test "NLopt MT19937 matches pinned seeds across the twist boundary" {
  let seeds : Array[UInt64] = [5489UL, 42UL]
  let expected : Array[Array[Int32]] = [
    [
      1351727965, 581869302, 1742863087, 1438850938, 545404204, 79864660, 1872842240,
      2031410265, 610818241, 639913577, 614957733, 1289910010, 2030369078,
    ],
    [
      1608637542, 1273642420, 1935803229, 787846414, 996406379, 336967606, 1077437785,
      108880612, 791707097, 1987059829, 347346749, 1443023639, 1839596670,
    ],
  ]
  for seed_index in 0..<seeds.length() {
    let generator = @rng.nlopt_mt19937(seeds[seed_index])
    let mut matched = 0
    for i in 0..<630 {
      let value = generator.int(limit=2147483647)
      if i < 5 || i >= 622 {
        assert_eq(value, expected[seed_index][matched])
        matched += 1
      }
    }
    assert_eq(matched, expected[seed_index].length())
  }
}
