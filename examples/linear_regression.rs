//! Fit a line and a quadratic to noisy data with QR least squares and `polyfit`.
//!
//! Run with: `cargo run --example linear_regression`

use matlib::polynomial::{polyfit, polyval};
use matlib::{Matrix, MatrixError, Vector};

fn main() -> Result<(), MatrixError> {
    // y = 2x + 1 plus deterministic pseudo-noise.
    let x = Vector::linspace(0.0, 10.0, 21);
    let noise = Matrix::randn(21, 1, 42)?;
    let y = Vector::from_vec(
        x.as_slice()
            .iter()
            .zip(noise.as_slice())
            .map(|(&xi, &n)| 2.0 * xi + 1.0 + 0.3 * n)
            .collect(),
    );

    // Design matrix [x, 1].
    let design = Matrix::from_fn(21, 2, |i, j| if j == 0 { x.as_slice()[i] } else { 1.0 })?;
    let beta = design.least_squares(&y)?;
    println!(
        "slope = {:.3}, intercept = {:.3}  (true: 2, 1)",
        beta.get(0).unwrap(),
        beta.get(1).unwrap()
    );

    let quad = polyfit(&x, &y, 2)?;
    println!("quadratic fit coefficients: {:.3?}", quad.as_slice());
    println!("fit at x = 5: {:.3}", polyval(quad.as_slice(), 5.0)?);
    Ok(())
}
