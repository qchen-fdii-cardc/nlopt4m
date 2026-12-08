///|
test "NLopt PRAXIS principal axes match pinned C updates" {
  let cases : Array[
    (
      Array[Array[Double]],
      Array[Double],
      Array[Array[Double]],
      Array[Double],
      Bool,
    ),
  ] = [
    (
      [[1.0, 0.2], [0.3, 1.0]],
      [2.0, 7.0],
      [
        [0.40937307903037551, -0.91236707643644721],
        [-0.91236707643644721, -0.40937307903037551],
      ],
      [9.2821791331697003, 1.7069562221947188],
      false,
    ),
    (
      [[1.0, 0.4, -0.3], [0.2, 1.0, 0.1], [-0.1, 0.2, 1.0]],
      [0.0001, 1.0, 100000000.0],
      [
        [-0.14567535180832988, 0.16252315386278648, -0.97589185688477409],
        [0.2497291773413268, -0.94843100875390363, -0.19522796833055883],
        [-0.95729516339525278, -0.27214857356331362, 0.097576247353082513],
      ],
      [126639207.39639178, 1.1368904706755276, 9.5235189133627385e-05],
      true,
    ),
  ]
  for case in cases {
    let (directions, values, expected_directions, expected_values, ill) = case
    let result = @nlopt_praxis.update_axes(directions, values)
    assert_eq(result.ill_conditioned, ill)
    assert_true(
      (result.minimum_curvature / expected_values[values.length() - 1] - 1.0).abs() <
      1.0e-12,
    )
    for i in 0..<values.length() {
      assert_true((values[i] / expected_values[i] - 1.0).abs() < 1.0e-12)
      for j in 0..<values.length() {
        assert_true(
          (directions[i][j] - expected_directions[i][j]).abs() < 1.0e-12,
        )
      }
    }
  }
}
