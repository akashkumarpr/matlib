#![forbid(unsafe_code)]

//! # matlib
//!
//! A dependency-free, MATLAB-inspired numerical linear algebra library.
//!
//! * [`Matrix`] / [`Vector`]: dense `f64` containers with arithmetic,
//!   slicing, element-wise operations and broadcasting.
//! * [`LU`]: LU decomposition with partial pivoting, plus `determinant`,
//!   `inverse` and `solve`.
//! * QR (`qr`, `qr_reduced`), `least_squares`, `symmetric_eigen`.
//! * [`SVD`]: singular values, rank, condition number, pseudo-inverse and
//!   minimum-norm least squares.
//! * [`statistics`]: descriptive statistics and covariance.
//! * [`polynomial`]: `polyval`, `polyfit`, `roots` and friends.
//!
//! Every fallible operation returns `Result<_, MatrixError>`; nothing panics
//! on bad input.
//!
//! ```
//! use matlib::{Matrix, Vector};
//!
//! let a = Matrix::from_vec(2, 2, vec![2.0, 1.0, 1.0, 3.0]).unwrap();
//! let b = Vector::from_vec(vec![3.0, 5.0]);
//! let x = a.solve(&b).unwrap();
//! assert!((x.get(0).unwrap() - 0.8).abs() < 1e-12);
//! assert!((x.get(1).unwrap() - 1.4).abs() < 1e-12);
//! ```

pub mod error;
pub mod linalg;
pub mod matrix;
pub mod polynomial;
pub mod statistics;
pub mod svd;
pub mod vector;

pub use error::MatrixError;
pub use linalg::LU;
pub use matrix::Matrix;
pub use svd::SVD;
pub use vector::Vector;
