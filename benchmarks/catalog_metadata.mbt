///|
/// Canonical benchmark catalog identifier.
pub fn Problem::id(self : Problem) -> String {
  match self {
    Sphere => "sphere"
    Ellipsoid => "ellipsoid"
    Rosenbrock => "rosenbrock"
    Zakharov => "zakharov"
    DixonPrice => "dixon-price"
    Quartic => "quartic"
    DifferentPowers => "different-powers"
    CoshBowl => "cosh-bowl"
    LogCosh => "logcosh"
    Trid => "trid"
    Booth => "booth"
    Matyas => "matyas"
    Beale => "beale"
    Himmelblau => "himmelblau"
    ThreeHumpCamel => "three-hump-camel"
    PowellSingular => "powell-singular"
    Rastrigin => "rastrigin"
    Ackley => "ackley"
    Griewank => "griewank"
    Levy => "levy"
    Easom => "easom"
    Qing => "qing"
    Brown => "brown"
    Alpine => "alpine"
    Schwefel222 => "schwefel-222"
    LinearFit => "linear-fit"
    ExponentialFit => "exponential-fit"
    LogisticFit => "logistic-fit"
    GaussianFit => "gaussian-fit"
    RidgeRegression => "ridge-regression"
    PoissonLikelihood => "poisson-likelihood"
    SpringChain => "spring-chain"
    CoupledQp => "coupled-qp"
    SimplexQp => "simplex-qp"
    DiskLinear => "disk-linear"
  }
}

///|
/// The upstream benchmark catalog group.
#derive(Debug, Eq, ToJson)
pub(all) enum ProblemGroup {
  Smooth
  Global
  LeastSquares
  Application
  Qp
  Constrained
}

///|
pub fn Problem::group(self : Problem) -> ProblemGroup {
  match self {
    Himmelblau
    | Rastrigin
    | Ackley
    | Griewank
    | Levy
    | Easom
    | Qing
    | Alpine
    | Schwefel222 => Global
    Beale
    | PowellSingular
    | LinearFit
    | ExponentialFit
    | LogisticFit
    | GaussianFit => LeastSquares
    RidgeRegression | PoissonLikelihood | SpringChain => Application
    CoupledQp => Qp
    SimplexQp | DiskLinear => Constrained
    _ => Smooth
  }
}

///|
/// Canonical benchmark solver identifier.
pub fn BenchmarkAlgorithm::id(self : BenchmarkAlgorithm) -> String {
  match self {
    Bfgs => "bfgs"
    Lbfgs => "lbfgs"
    DifferentialEvolution => "de"
    ParticleSwarm => "pso"
    PatternSearch => "pattern-search"
    NelderMead => "nelder-mead"
    ExternalPattern => "external-pattern"
    Direct => "direct"
  }
}
