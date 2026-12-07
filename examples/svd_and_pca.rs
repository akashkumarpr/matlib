//! Principal component analysis via the covariance matrix and via the SVD.
//!
//! Run with: `cargo run --example svd_and_pca`

use matlib::{Matrix, MatrixError};

fn main() -> Result<(), MatrixError> {
    // 200 samples in 3D that mostly vary along one direction.
    let noise = Matrix::randn(200, 3, 7)?;
    let t = Matrix::randn(200, 1, 8)?;
    let direction = Matrix::from_vec(1, 3, vec![3.0, 2.0, 1.0])?;
    let data = t.matmul(&direction)?.try_add(&noise.scale(0.2))?;

    // Route 1: eigen-decomposition of the covariance matrix.
    let cov = data.covariance_matrix()?;
    let (values, _vectors) = cov.symmetric_eigen(1e-12, 10_000)?;
    println!("covariance eigenvalues: {values:.4?}");

    // Route 2: SVD of the centered data; s^2 / (n - 1) are the same values.
    let centered = data.broadcast_sub(&data.col_means()?)?;
    let svd = centered.svd()?;
    let from_svd: Vec<f64> = svd.s.iter().map(|s| s * s / 199.0).collect();
    println!("from singular values:   {from_svd:.4?}");

    println!("numerical rank = {}", data.rank()?);
    println!("condition number = {:.2}", data.condition_number()?);
    Ok(())
}
