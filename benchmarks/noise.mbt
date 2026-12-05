///|
/// Unit-variance, mean-zero additive observation-noise distributions.
#derive(Debug, Eq, ToJson)
pub(all) enum NoiseDistribution {
  Gaussian
  Uniform
  Laplace
}

///|
/// Noise standard deviation is measured in objective-value units. The seed
/// is independent of the transformation and solver random streams.
#derive(Debug, Eq, ToJson)
pub(all) struct NoiseOptions {
  distribution : NoiseDistribution
  standard_deviation : Double
  seed : UInt64
}

///|
/// An observed value and its corresponding latent, noise-free value.
#derive(Debug, ToJson)
pub(all) struct ScoredPoint {
  x : Array[Double]
  observed_value : Double
  true_value : Double
  feasible : Bool
}

///|
/// The best feasible observation made during a noisy run.
#derive(Debug, ToJson)
pub(all) struct ObservedPoint {
  evaluation : Int32
  point : ScoredPoint
}

///|
priv struct NoiseSampler {
  options : NoiseOptions
  random : @rng.RustChaCha8
  mut draws : Int32
}

///|
fn NoiseSampler::sample(
  self : NoiseSampler,
) -> Double raise @nlopt4m.OptimizeError {
  self.draws += 1
  let u = 1.0 - self.random.double()
  let standardized = match self.options.distribution {
    Gaussian =>
      (-2.0 * @math.ln(u)).sqrt() *
      @math.cos(2.0 * @math.PI * self.random.double())
    Uniform => 3.0.sqrt() * (2.0 * u - 1.0)
    Laplace => {
      let v = 1.0 - self.random.double()
      (@math.ln(u) - @math.ln(v)) / 2.0.sqrt()
    }
  }
  let perturbation = self.options.standard_deviation * standardized
  if !perturbation.is_finite() {
    raise @nlopt4m.OptimizeError::NumericalFailure("benchmark noise overflow")
  }
  perturbation
}
