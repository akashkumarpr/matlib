use crate::{Matrix, MatrixError};

impl Matrix {
    pub fn determinant(&self) -> Result<f64, MatrixError> {
        let lu = super::LU::decompose(self)?;

        let mut determinant = if lu.swaps % 2 == 0 { 1.0 } else { -1.0 };

        for i in 0..self.rows() {
            determinant *= lu.u.get(i, i)?;
        }

        if !determinant.is_finite() {
            return Err(MatrixError::NumericalError);
        }

        Ok(determinant)
    }
}
