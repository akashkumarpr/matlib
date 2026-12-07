use crate::{Matrix, MatrixError, Vector};

impl Matrix {
    /// Solves an overdetermined least-squares problem.
    ///
    /// Minimizes ||Ax - b||_2.
    ///
    /// Requires rows >= columns and full column rank.
    pub fn least_squares(&self, b: &Vector) -> Result<Vector, MatrixError> {
        let (m, n) = self.shape();

        if m < n {
            return Err(MatrixError::DimensionMismatch {
                operation: "Least squares",
                expected: (n, n),
                actual: (m, n),
            });
        }

        if b.len() != m {
            return Err(MatrixError::DimensionMismatch {
                operation: "Least squares vector",
                expected: (m, 1),
                actual: (b.len(), 1),
            });
        }

        if self.as_slice().iter().any(|x| !x.is_finite())
            || b.as_slice().iter().any(|x| !x.is_finite())
        {
            return Err(MatrixError::NumericalError);
        }

        let (q, r) = self.qr()?;

        // Rank tolerance relative to the largest diagonal entry of R.
        let mut r_max = 0.0_f64;
        for i in 0..n {
            r_max = r_max.max(r.get(i, i)?.abs());
        }
        let rank_tolerance = f64::EPSILON * m.max(n) as f64 * r_max;

        // Calculate Q^T * b.
        let mut qty = vec![0.0; m];

        for (i, value) in qty.iter_mut().enumerate() {
            for j in 0..m {
                *value += q.get(j, i)? * b.as_slice()[j];
            }
        }

        // Back substitution using the leading n x n block of R.
        let mut x = vec![0.0; n];

        for i in (0..n).rev() {
            let mut value = qty[i];

            for (j, &x_j) in x.iter().enumerate().skip(i + 1) {
                value -= r.get(i, j)? * x_j;
            }

            let diagonal = r.get(i, i)?;

            if !diagonal.is_finite() || diagonal.abs() <= rank_tolerance {
                return Err(MatrixError::SingularMatrix);
            }

            x[i] = value / diagonal;

            if !x[i].is_finite() {
                return Err(MatrixError::NumericalError);
            }
        }

        Ok(Vector::from_vec(x))
    }
}
