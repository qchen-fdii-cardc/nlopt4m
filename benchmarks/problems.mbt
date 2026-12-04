///|
/// Benchmark problems from nlopt4r's catalog.
#derive(Debug, Eq, ToJson)
pub(all) enum Problem {
  Sphere
  Ellipsoid
  Rosenbrock
  Zakharov
  DixonPrice
  Quartic
  DifferentPowers
  CoshBowl
  LogCosh
  Trid
  Booth
  Matyas
  Beale
  Himmelblau
  ThreeHumpCamel
  PowellSingular
  Rastrigin
  Ackley
  Griewank
  Levy
  Easom
  Qing
  Brown
  Alpine
  Schwefel222
  LinearFit
  ExponentialFit
  LogisticFit
  GaussianFit
  RidgeRegression
  PoissonLikelihood
  SpringChain
  CoupledQp
  SimplexQp
  DiskLinear
}

///|
/// All 35 problems in the upstream benchmark catalog.
pub fn catalog() -> Array[Problem] {
  [
    Sphere,
    Ellipsoid,
    Rosenbrock,
    Zakharov,
    DixonPrice,
    Quartic,
    DifferentPowers,
    CoshBowl,
    LogCosh,
    Trid,
    Booth,
    Matyas,
    Beale,
    Himmelblau,
    ThreeHumpCamel,
    PowellSingular,
    Rastrigin,
    Ackley,
    Griewank,
    Levy,
    Easom,
    Qing,
    Brown,
    Alpine,
    Schwefel222,
    LinearFit,
    ExponentialFit,
    LogisticFit,
    GaussianFit,
    RidgeRegression,
    PoissonLikelihood,
    SpringChain,
    CoupledQp,
    SimplexQp,
    DiskLinear,
  ]
}

///|
fn reference_value(problem : Problem, n : Int32) -> Double {
  match problem {
    Trid => -n.to_double() * (n * n + 3 * n - 4).to_double() / 6.0
    Easom => -1.0
    DiskLinear => -2.0.sqrt()
    _ => 0.0
  }
}

///|
fn reference_point(problem : Problem, n : Int32) -> Array[Double] {
  match problem {
    Rosenbrock | Levy => Array::make(n, 1.0)
    DixonPrice =>
      [
        for i in 1..<=n => {
          @math.pow(2.0, -(1.0 - @math.pow(2.0, (1 - i).to_double())))
        }
      ]
    Trid => [ for i in 1..<=n => (i * (n + 1 - i)).to_double() ]
    Booth => [1.0, 3.0]
    Beale => [3.0, 0.5]
    Himmelblau => [3.0, 2.0]
    Easom => [@math.PI, @math.PI]
    Qing => [ for i in 1..<=n => i.to_double().sqrt() ]
    LinearFit => [1.0, 2.0]
    ExponentialFit => [1.0, 0.5]
    LogisticFit => [0.5, 1.0]
    GaussianFit => [1.0, 1.5]
    SimplexQp => Array::make(n, 1.0 / n.to_double())
    DiskLinear => [1.0 / 2.0.sqrt(), 1.0 / 2.0.sqrt()]
    _ => Array::make(n, 0.0)
  }
}

///|
fn feasible(problem : Problem, x : ArrayView[Double]) -> Bool {
  match problem {
    SimplexQp => (x.fold(init=0.0, (sum, v) => sum + v) - 1.0).abs() <= 1.0e-8
    DiskLinear => x.fold(init=0.0, (sum, v) => sum + v * v) <= 1.0 + 1.0e-8
    _ => true
  }
}

///|
fn problem_parameters(
  problem : Problem,
  requested : Int32,
) -> (Int32, Double, Double) raise BenchmarkError {
  let (dimension, minimum, lower, upper) = match problem {
    Sphere => (requested, 1, -5.0, 5.0)
    Ellipsoid => (requested, 2, -5.0, 5.0)
    Rosenbrock => (requested, 2, -3.0, 3.0)
    Zakharov => (requested, 1, -5.0, 5.0)
    DixonPrice => (requested, 2, -3.0, 3.0)
    Quartic => (requested, 1, -3.0, 3.0)
    DifferentPowers => (requested, 1, -2.0, 2.0)
    CoshBowl | LogCosh => (requested, 1, -3.0, 3.0)
    Trid => (requested, 2, -10000.0, 10000.0)
    Booth => (2, 2, -10.0, 10.0)
    Matyas => (2, 2, -10.0, 10.0)
    Beale => (2, 2, -4.5, 4.5)
    Himmelblau => (2, 2, -6.0, 6.0)
    ThreeHumpCamel => (2, 2, -5.0, 5.0)
    PowellSingular => (4, 4, -4.0, 5.0)
    Rastrigin => (requested, 1, -5.12, 5.12)
    Ackley => (requested, 1, -5.0, 5.0)
    Griewank => (requested, 1, -100.0, 100.0)
    Levy => (requested, 2, -10.0, 10.0)
    Easom => (2, 2, -10.0, 10.0)
    Qing => (requested, 1, -12.0, 12.0)
    Brown => (requested, 2, -2.0, 2.0)
    Alpine | Schwefel222 => (requested, 1, -10.0, 10.0)
    LinearFit => (2, 2, -5.0, 5.0)
    ExponentialFit => (2, 2, -2.0, 2.0)
    LogisticFit => (2, 2, -3.0, 3.0)
    GaussianFit => (2, 2, 0.1, 3.0)
    RidgeRegression | SpringChain => (requested, 2, -3.0, 3.0)
    PoissonLikelihood => (requested, 1, -3.0, 3.0)
    CoupledQp => (requested, 2, -3.0, 3.0)
    SimplexQp => (requested, 2, 0.0, 1.0)
    DiskLinear => (2, 2, -1.0, 1.0)
  }
  if dimension < minimum || dimension > 128 {
    raise BenchmarkError::InvalidInput(
      "benchmark dimension is outside its domain",
    )
  }
  (dimension, lower, upper)
}

///|
fn objective(
  problem : Problem,
  x : ArrayView[Double],
) -> (Double, Array[Double]) {
  let n = x.length()
  let gradient = Array::make(n, 0.0)
  let mut value = 0.0
  match problem {
    Sphere =>
      for i in 0..<n {
        value += x[i] * x[i]
        gradient[i] = 2.0 * x[i]
      }
    Rosenbrock =>
      for i in 0..<(n - 1) {
        let a = x[i] - 1.0
        let b = x[i + 1] - x[i] * x[i]
        value += a * a + 100.0 * b * b
        gradient[i] += 2.0 * a - 400.0 * x[i] * b
        gradient[i + 1] += 200.0 * b
      }
    Booth => {
      let a = x[0] + 2.0 * x[1] - 7.0
      let b = 2.0 * x[0] + x[1] - 5.0
      value = a * a + b * b
      gradient[0] = 2.0 * a + 4.0 * b
      gradient[1] = 4.0 * a + 2.0 * b
    }
    Rastrigin =>
      for i in 0..<n {
        let angle = 2.0 * @math.PI * x[i]
        value += x[i] * x[i] + 10.0 * (1.0 - @math.cos(angle))
        gradient[i] = 2.0 * x[i] + 20.0 * @math.PI * @math.sin(angle)
      }
    LinearFit =>
      for i in 0..<5 {
        let t = i.to_double() / 4.0
        let residual = x[0] + x[1] * t - (1.0 + 2.0 * t)
        value += residual * residual
        gradient[0] += 2.0 * residual
        gradient[1] += 2.0 * residual * t
      }
    CoupledQp => {
      for i in 0..<n {
        value += x[i] * x[i]
        gradient[i] += 2.0 * x[i]
      }
      for i in 0..<(n - 1) {
        let term = x[i] + x[i + 1]
        value += term * term
        gradient[i] += 2.0 * term
        gradient[i + 1] += 2.0 * term
      }
    }
    _ => return differentiated_objective(problem, x)
  }
  (value, gradient)
}

///|
fn objective_value(problem : Problem, x : ArrayView[Double]) -> Double {
  match problem {
    Sphere | Rosenbrock | Booth | Rastrigin | LinearFit | CoupledQp =>
      objective(problem, x).0
    _ => {
      let variables = x.map(value => constant(value))
      catalog_formula(problem, variables[:]).value
    }
  }
}
