///|
test "NLopt PRAXIS matches pinned C three-dimensional trajectory" {
  let points : Array[Array[Double]] = []
  let result = @search.nlopt_ln_praxis(
    x => {
      points.push(x.to_owned())
      let a = x[0] + x[1] - 1.0
      let b = x[0] - x[1] - 2.0
      let c = x[2] - 0.3
      a * a + 10.0 * b * b + 0.5 * c * c
    },
    [1.0, 1.0, 1.0],
    [-@double.infinity, -@double.infinity, -@double.infinity],
    [@double.infinity, @double.infinity, @double.infinity],
    initial_step=1.0,
    seed=42UL,
    max_evaluations=80,
  )
  let expected = [
    [1.0, 1.0, 1.0],
    [1.0002114319833457, 1.0, 1.0],
    [1.0004228639666917, 1.0, 1.0],
    [2.0, 1.0, 1.0],
    [2.0, 1.0002990099783671, 1.0],
    [2.0, 0.99970099002163293, 1.0],
    [2.0, 0.0, 1.0],
    [2.0, 0.0, 1.0002729575167846],
    [2.0, 0.0, 0.99972704248321531],
    [2.0, 0.0, 0.30000000208612865],
    [2.0001774702040729, 0.0, 0.30000000208612865],
    [1.9090909090907304, 0.0, 0.30000000208612865],
    [1.8181818181814609, -1.0, -0.39999999582774248],
    [1.9257300595083122, 0.18303065459303935, 0.42812145991943074],
    [1.9090909090907304, 0.0, 0.30024970274127238],
    [1.9090909090907304, 0.0, 0.29999999999977517],
    [1.8896367589254854, -0.045071441244532072, 0.29684689469211073],
    [1.8896367589254854, -0.045071441244532072, 0.29708655154546931],
    [1.8896367589254854, -0.045071441244532072, 0.29999997465614403],
    [1.889826333195108, -0.045071441244532072, 0.29999997465614403],
  ]
  assert_eq(result.termination, EvaluationLimit)
  assert_eq(result.evaluations, 80)
  for i in 0..<expected.length() {
    for j in 0..<3 {
      if (points[i][j] - expected[i][j]).abs() > 1.0e-10 {
        fail(
          "trial \{i + 1}, coordinate \{j}: \{points[i][j]}, expected \{expected[i][j]}",
        )
      }
    }
  }
  assert_true((result.x[0] - 1.5).abs() < 1.0e-10)
  assert_true((result.x[1] + 0.5).abs() < 1.0e-10)
  assert_true((result.x[2] - 0.3).abs() < 1.0e-10)
  assert_true(result.value < 1.0e-20)
}
