use crate::{Matrix, MatrixError, Vector};

impl Matrix {
    /// Solves the linear system Ax = b using LU decomposition.
    pub fn solve(&self, b: &Vector) -> Result<Vector, MatrixError> {
        let (n, cols) = self.shape();

        if n != cols {
            return Err(MatrixError::NotSquare { rows: n, cols });
        }

        if b.len() != n {
            return Err(MatrixError::DimensionMismatch {
                operation: "Linear system solve",
                expected: (n, 1),
                actual: (b.len(), 1),
            });
        }

        let lu = super::LU::decompose(self)?;

        let mut y = vec![0.0; n];

        // Forward substitution: Ly = Pb.
        for i in 0..n {
            let mut value = b.get(lu.permutation[i]).unwrap();

            for (k, &y_k) in y.iter().enumerate().take(i) {
                value -= lu.l.get(i, k)? * y_k;
            }

            y[i] = value;
        }

        // Backward substitution: Ux = y.
        let mut x = vec![0.0; n];

        for i in (0..n).rev() {
            let mut value = y[i];

            for (k, &x_k) in x.iter().enumerate().skip(i + 1) {
                value -= lu.u.get(i, k)? * x_k;
            }

            let diagonal = lu.u.get(i, i)?;

            if diagonal == 0.0 {
                return Err(MatrixError::SingularMatrix);
            }

            x[i] = value / diagonal;
        }

        if x.iter().any(|value| !value.is_finite()) {
            return Err(MatrixError::NumericalError);
        }

        Ok(Vector::from_vec(x))
    }
}
