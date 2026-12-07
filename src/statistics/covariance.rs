use crate::{Matrix, MatrixError};

impl Matrix {
    /// Sample covariance matrix of the columns (rows are observations).
    ///
    /// Returns a symmetric `cols x cols` matrix using the `n - 1` denominator.
    pub fn covariance_matrix(&self) -> Result<Matrix, MatrixError> {
        let n = self.rows();
        if n < 2 {
            return Err(MatrixError::NumericalError);
        }

        let centered = self.broadcast_sub(&self.col_means()?)?;
        let cov = centered
            .transpose()
            .matmul(&centered)?
            .scale(1.0 / (n - 1) as f64);

        if cov.as_slice().iter().any(|x| !x.is_finite()) {
            return Err(MatrixError::NumericalError);
        }
        Ok(cov)
    }
}
