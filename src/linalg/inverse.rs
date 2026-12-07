use crate::{Matrix, MatrixError};

impl Matrix {
    pub fn inverse(&self) -> Result<Self, MatrixError> {
        let lu = super::LU::decompose(self)?;

        let n = self.rows();
        let mut inverse = Matrix::zeros(n, n)?;

        // Solve A*x = e_j for every column j.
        for col in 0..n {
            let mut y = vec![0.0; n];

            // Forward substitution: L*y = P*e_j.
            for i in 0..n {
                let mut value = if lu.permutation[i] == col { 1.0 } else { 0.0 };

                for (k, &y_k) in y.iter().enumerate().take(i) {
                    value -= lu.l.get(i, k)? * y_k;
                }

                y[i] = value;
            }

            // Backward substitution: U*x = y.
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

            for (i, &value) in x.iter().enumerate() {
                inverse.set(i, col, value)?;
            }
        }

        if inverse.as_slice().iter().any(|x| !x.is_finite()) {
            return Err(MatrixError::NumericalError);
        }

        Ok(inverse)
    }
}
