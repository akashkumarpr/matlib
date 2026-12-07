//! Polynomial utilities. Coefficients are stored highest degree first, as in
//! MATLAB: `[a, b, c]` means `a*x^2 + b*x + c`.

use crate::{Matrix, MatrixError, Vector};

/// A complex number, used for polynomial roots.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Complex {
    pub re: f64,
    pub im: f64,
}

impl Complex {
    fn new(re: f64, im: f64) -> Self {
        Self { re, im }
    }
    fn add(self, o: Self) -> Self {
        Self::new(self.re + o.re, self.im + o.im)
    }
    fn sub(self, o: Self) -> Self {
        Self::new(self.re - o.re, self.im - o.im)
    }
    fn mul(self, o: Self) -> Self {
        Self::new(
            self.re * o.re - self.im * o.im,
            self.re * o.im + self.im * o.re,
        )
    }
    fn div(self, o: Self) -> Self {
        let d = o.re * o.re + o.im * o.im;
        Self::new(
            (self.re * o.re + self.im * o.im) / d,
            (self.im * o.re - self.re * o.im) / d,
        )
    }
    /// Magnitude.
    pub fn abs(self) -> f64 {
        self.re.hypot(self.im)
    }
}

fn check_finite(coeffs: &[f64]) -> Result<(), MatrixError> {
    if coeffs.is_empty() {
        return Err(MatrixError::EmptyInput);
    }
    if coeffs.iter().any(|x| !x.is_finite()) {
        return Err(MatrixError::NumericalError);
    }
    Ok(())
}

/// Evaluates a polynomial at `x` using Horner's method.
pub fn polyval(coeffs: &[f64], x: f64) -> Result<f64, MatrixError> {
    check_finite(coeffs)?;
    Ok(coeffs.iter().fold(0.0, |acc, &c| acc * x + c))
}

/// Adds two polynomials.
pub fn polyadd(a: &[f64], b: &[f64]) -> Result<Vec<f64>, MatrixError> {
    check_finite(a)?;
    check_finite(b)?;

    let n = a.len().max(b.len());
    let mut out = vec![0.0; n];
    for (i, &c) in a.iter().enumerate() {
        out[n - a.len() + i] += c;
    }
    for (i, &c) in b.iter().enumerate() {
        out[n - b.len() + i] += c;
    }
    Ok(out)
}

/// Multiplies two polynomials (convolution of coefficients).
pub fn polymul(a: &[f64], b: &[f64]) -> Result<Vec<f64>, MatrixError> {
    check_finite(a)?;
    check_finite(b)?;

    let mut out = vec![0.0; a.len() + b.len() - 1];
    for (i, &x) in a.iter().enumerate() {
        for (j, &y) in b.iter().enumerate() {
            out[i + j] += x * y;
        }
    }
    Ok(out)
}

/// Derivative of a polynomial.
pub fn polyder(coeffs: &[f64]) -> Result<Vec<f64>, MatrixError> {
    check_finite(coeffs)?;

    let degree = coeffs.len() - 1;
    if degree == 0 {
        return Ok(vec![0.0]);
    }
    Ok(coeffs[..degree]
        .iter()
        .enumerate()
        .map(|(i, &c)| c * (degree - i) as f64)
        .collect())
}

/// Antiderivative with the given constant of integration.
pub fn polyint(coeffs: &[f64], constant: f64) -> Result<Vec<f64>, MatrixError> {
    check_finite(coeffs)?;
    if !constant.is_finite() {
        return Err(MatrixError::NumericalError);
    }

    let n = coeffs.len();
    let mut out: Vec<f64> = coeffs
        .iter()
        .enumerate()
        .map(|(i, &c)| c / (n - i) as f64)
        .collect();
    out.push(constant);
    Ok(out)
}

/// Least-squares polynomial fit of the given degree.
///
/// Uses QR on the Vandermonde matrix and falls back to the SVD
/// minimum-norm solution when the fit is rank deficient.
pub fn polyfit(x: &Vector, y: &Vector, degree: usize) -> Result<Vector, MatrixError> {
    if x.len() != y.len() {
        return Err(MatrixError::DimensionMismatch {
            operation: "Polynomial fit",
            expected: (x.len(), 1),
            actual: (y.len(), 1),
        });
    }
    if x.is_empty() {
        return Err(MatrixError::EmptyInput);
    }

    let xs = x.as_slice();
    let vandermonde =
        Matrix::from_fn(xs.len(), degree + 1, |i, j| xs[i].powi((degree - j) as i32))?;

    match vandermonde.least_squares(y) {
        Err(MatrixError::SingularMatrix) | Err(MatrixError::DimensionMismatch { .. }) => {
            vandermonde.least_squares_svd(y)
        }
        other => other,
    }
}

/// Roots of a polynomial (Durand-Kerner iteration), returned as complex numbers.
pub fn roots(coeffs: &[f64]) -> Result<Vec<Complex>, MatrixError> {
    check_finite(coeffs)?;

    // Strip leading zeros, then pull out zero roots from trailing zeros.
    let first = coeffs
        .iter()
        .position(|&c| c != 0.0)
        .ok_or(MatrixError::NumericalError)?;
    let mut c = &coeffs[first..];
    let mut zero_roots = 0;
    while c.len() > 1 && c[c.len() - 1] == 0.0 {
        c = &c[..c.len() - 1];
        zero_roots += 1;
    }

    let degree = c.len() - 1;
    let mut result: Vec<Complex> = Vec::with_capacity(degree + zero_roots);

    if degree > 0 {
        let lead = c[0];
        let monic: Vec<f64> = c.iter().map(|x| x / lead).collect();

        let eval = |z: Complex| {
            monic.iter().fold(Complex::new(0.0, 0.0), |acc, &k| {
                acc.mul(z).add(Complex::new(k, 0.0))
            })
        };

        // Initial guesses on a spiral scaled by the root-magnitude bound.
        let radius = 1.0 + monic[1..].iter().fold(0.0_f64, |m, x| m.max(x.abs()));
        let seed = Complex::new(0.4, 0.9);
        let mut z: Vec<Complex> = Vec::with_capacity(degree);
        let mut p = Complex::new(radius * 0.5, 0.0);
        for _ in 0..degree {
            z.push(p);
            p = p.mul(seed);
        }

        let mut converged = false;
        for _ in 0..1000 {
            let mut max_step = 0.0_f64;

            for i in 0..degree {
                let mut denom = Complex::new(1.0, 0.0);
                for (j, &zj) in z.iter().enumerate() {
                    if j != i {
                        denom = denom.mul(z[i].sub(zj));
                    }
                }
                if denom.abs() == 0.0 {
                    return Err(MatrixError::NumericalError);
                }
                let step = eval(z[i]).div(denom);
                z[i] = z[i].sub(step);
                max_step = max_step.max(step.abs());
            }

            if z.iter().any(|w| !w.re.is_finite() || !w.im.is_finite()) {
                return Err(MatrixError::NumericalError);
            }
            if max_step < 1e-14 * radius {
                converged = true;
                break;
            }
        }

        if !converged {
            return Err(MatrixError::NotConverged { iterations: 1000 });
        }
        result.extend(z);
    }

    result.extend(std::iter::repeat_n(Complex::new(0.0, 0.0), zero_roots));
    Ok(result)
}
