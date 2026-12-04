///|
/// Formula definitions adapted from nlopt4r's Apache-2.0 benchmark catalog.
fn catalog_formula(problem : Problem, x : ArrayView[Dual]) -> Dual {
  let n = x.length()
  let a = x[0]
  let mut result = constant(0.0)
  match problem {
    Ellipsoid =>
      for i in 0..<n {
        let weight = @math.pow(10.0, 6.0 * i.to_double() / (n - 1).to_double())
        result += x[i].power(2) * constant(weight)
      }
    Zakharov => {
      let mut linear = constant(0.0)
      for i in 0..<n {
        result += x[i].power(2)
        linear += x[i] * constant(0.5 * (i + 1).to_double())
      }
      result += linear.power(2) + linear.power(4)
    }
    DixonPrice => {
      result = (a - constant(1.0)).power(2)
      for i in 1..<n {
        result += (constant(2.0) * x[i].power(2) - x[i - 1]).power(2) *
          constant((i + 1).to_double())
      }
    }
    Quartic =>
      for i in 0..<n {
        result += x[i].power(4) * constant((i + 1).to_double())
      }
    DifferentPowers =>
      for i in 0..<n {
        result += x[i].abs().power(i + 2)
      }
    CoshBowl =>
      for v in x {
        result += v.cosh() - constant(1.0)
      }
    LogCosh =>
      for v in x {
        result += v.cosh().ln()
      }
    Trid => {
      for v in x {
        result += (v - constant(1.0)).power(2)
      }
      for i in 1..<n {
        result -= x[i - 1] * x[i]
      }
    }
    Matyas =>
      result = constant(0.26) * (a.power(2) + x[1].power(2)) -
        constant(0.48) * a * x[1]
    Beale => {
      let coefficients = [1.5, 2.25, 2.625]
      for i in 1..<=3 {
        result += (constant(coefficients[i - 1]) - a + a * x[1].power(i)).power(
          2,
        )
      }
    }
    Himmelblau =>
      result = (a.power(2) + x[1] - constant(11.0)).power(2) +
        (a + x[1].power(2) - constant(7.0)).power(2)
    ThreeHumpCamel =>
      result = constant(2.0) * a.power(2) -
        constant(1.05) * a.power(4) +
        a.power(6) / constant(6.0) +
        a * x[1] +
        x[1].power(2)
    PowellSingular =>
      result = (a + constant(10.0) * x[1]).power(2) +
        constant(5.0) * (x[2] - x[3]).power(2) +
        (x[1] - constant(2.0) * x[2]).power(4) +
        constant(10.0) * (a - x[3]).power(4)
    Ackley => {
      let mut squares = constant(0.0)
      let mut cosines = constant(0.0)
      for v in x {
        squares += v.power(2)
        cosines += (constant(2.0 * @math.PI) * v).cos()
      }
      result = -constant(20.0) *
        (-constant(0.2) * (squares / constant(n.to_double())).sqrt()).exp() -
        (cosines / constant(n.to_double())).exp() +
        constant(20.0 + @math.exp(1.0))
    }
    Griewank => {
      let mut product = constant(1.0)
      for i in 0..<n {
        result += x[i].power(2) / constant(4000.0)
        product = product * (x[i] / constant((i + 1).to_double().sqrt())).cos()
      }
      result += constant(1.0) - product
    }
    Levy => {
      let w = x.map(v => (v - constant(1.0)) / constant(4.0) + constant(1.0))
      result = (w[0] * constant(@math.PI)).sin().power(2)
      for i in 0..<(n - 1) {
        result += (w[i] - constant(1.0)).power(2) *
          (
            constant(1.0) +
            constant(10.0) *
            (w[i] * constant(@math.PI) + constant(1.0)).sin().power(2)
          )
      }
      result += (w[n - 1] - constant(1.0)).power(2) *
        (constant(1.0) + (w[n - 1] * constant(2.0 * @math.PI)).sin().power(2))
    }
    Easom =>
      result = -a.cos() *
        x[1].cos() *
        (-(a - constant(@math.PI)).power(2) -
        (x[1] - constant(@math.PI)).power(2)).exp()
    Qing =>
      for i in 0..<n {
        result += (x[i].power(2) - constant((i + 1).to_double())).power(2)
      }
    Brown =>
      for i in 0..<(n - 1) {
        let left = x[i].power(2)
        let right = x[i + 1].power(2)
        if left.value != 0.0 {
          result += ((right + constant(1.0)) * left.ln()).exp()
        }
        if right.value != 0.0 {
          result += ((left + constant(1.0)) * right.ln()).exp()
        }
      }
    Alpine =>
      for v in x {
        result += (v * v.sin() + constant(0.1) * v).abs()
      }
    Schwefel222 => {
      let mut product = constant(1.0)
      for v in x {
        result += v.abs()
        product = product * v.abs()
      }
      result += product
    }
    ExponentialFit =>
      for i in 0..<5 {
        let t = i.to_double() / 4.0
        let target = @math.exp(0.5 * t)
        result += (a * (x[1] * constant(t)).exp() - constant(target)).power(2)
      }
    LogisticFit =>
      for i in 0..<5 {
        let t = i.to_double() / 2.0 - 1.0
        let predicted = constant(1.0) /
          (constant(1.0) + (-(a + x[1] * constant(t))).exp())
        let target = 1.0 / (1.0 + @math.exp(-(0.5 + t)))
        result += (predicted - constant(target)).power(2)
      }
    GaussianFit =>
      for i in 0..<5 {
        let t = i.to_double() / 2.0 - 1.0
        let predicted = a *
          (-constant(t * t) / (constant(2.0) * x[1].power(2))).exp()
        let target = @math.exp(-t * t / (2.0 * 1.5 * 1.5))
        result += (predicted - constant(target)).power(2)
      }
    RidgeRegression => {
      for v in x {
        result += constant(0.1) * v.power(2)
      }
      for i in 0..<(n - 1) {
        result += (x[i] + constant(2.0) * x[i + 1]).power(2)
      }
    }
    PoissonLikelihood =>
      for i in 0..<n {
        result += (x[i].exp() - x[i] - constant(1.0)) *
          constant((i + 1).to_double())
      }
    SpringChain => {
      result = a.power(2)
      for i in 0..<(n - 1) {
        result += (x[i + 1] - x[i]).power(2) * constant((i + 1).to_double())
      }
    }
    SimplexQp =>
      for v in x {
        result += (v - constant(1.0 / n.to_double())).power(2)
      }
    DiskLinear => result = -a - x[1]
    Sphere | Rosenbrock | Booth | Rastrigin | LinearFit | CoupledQp =>
      abort("benchmark has a direct objective")
  }
  result
}

///|
fn differentiated_objective(
  problem : Problem,
  x : ArrayView[Double],
) -> (Double, Array[Double]) {
  let gradient = []
  let mut value = 0.0
  for j in 0..<x.length() {
    let variables = x.mapi((i, v) => {
      value: v,
      derivative: if i == j {
        1.0
      } else {
        0.0
      },
    })
    let result = catalog_formula(problem, variables[:])
    value = result.value
    gradient.push(result.derivative)
  }
  (value, gradient)
}
