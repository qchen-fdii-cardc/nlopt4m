///|
priv struct Dual {
  value : Double
  derivative : Double
}

///|
fn constant(value : Double) -> Dual {
  { value, derivative: 0.0, }
}

///|
impl Add for Dual with fn add(a, b) {
  { value: a.value + b.value, derivative: a.derivative + b.derivative, }
}

///|
impl Sub for Dual with fn sub(a, b) {
  { value: a.value - b.value, derivative: a.derivative - b.derivative, }
}

///|
impl Mul for Dual with fn mul(a, b) {
  {
    value: a.value * b.value,
    derivative: a.derivative * b.value + a.value * b.derivative,
  }
}

///|
impl Div for Dual with fn div(a, b) {
  {
    value: a.value / b.value,
    derivative: (a.derivative * b.value - a.value * b.derivative) /
    (b.value * b.value),
  }
}

///|
impl Neg for Dual with fn neg(a) {
  { value: -a.value, derivative: -a.derivative, }
}

///|
fn Dual::power(a : Dual, n : Int32) -> Dual {
  {
    value: @math.pow(a.value, n.to_double()),
    derivative: if n == 0 {
      0.0
    } else {
      n.to_double() * @math.pow(a.value, (n - 1).to_double()) * a.derivative
    },
  }
}

///|
fn Dual::exp(a : Dual) -> Dual {
  let value = @math.exp(a.value)
  { value, derivative: value * a.derivative, }
}

///|
fn Dual::ln(a : Dual) -> Dual {
  { value: @math.ln(a.value), derivative: a.derivative / a.value, }
}

///|
fn Dual::sin(a : Dual) -> Dual {
  { value: @math.sin(a.value), derivative: @math.cos(a.value) * a.derivative, }
}

///|
fn Dual::cos(a : Dual) -> Dual {
  { value: @math.cos(a.value), derivative: -@math.sin(a.value) * a.derivative, }
}

///|
fn Dual::cosh(a : Dual) -> Dual {
  {
    value: @math.cosh(a.value),
    derivative: @math.sinh(a.value) * a.derivative,
  }
}

///|
fn Dual::abs(a : Dual) -> Dual {
  let sign = if a.value > 0.0 {
    1.0
  } else if a.value < 0.0 {
    -1.0
  } else {
    0.0
  }
  { value: a.value.abs(), derivative: sign * a.derivative, }
}

///|
fn Dual::sqrt(a : Dual) -> Dual {
  let value = a.value.sqrt()
  {
    value,
    derivative: if value == 0.0 && a.derivative == 0.0 {
      0.0
    } else {
      a.derivative / (2.0 * value)
    },
  }
}
