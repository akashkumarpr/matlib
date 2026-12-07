use crate::{Matrix, MatrixError};

impl Matrix {
    fn check_same_shape(&self, other: &Matrix, operation: &'static str) -> Result<(), MatrixError> {
        if self.shape() != other.shape() {
            return Err(MatrixError::DimensionMismatch {
                operation,
                expected: self.shape(),
                actual: other.shape(),
            });
        }
        Ok(())
    }

    /// Element-wise multiplication (Hadamard product).
    pub fn elem_mul(&self, other: &Matrix) -> Result<Matrix, MatrixError> {
        self.check_same_shape(other, "Element-wise multiplication")?;

        let data = self
            .as_slice()
            .iter()
            .zip(other.as_slice())
            .map(|(a, b)| a * b)
            .collect();

        Matrix::from_vec(self.rows(), self.cols(), data)
    }

    /// Element-wise division. Fails if any divisor is zero.
    pub fn elem_div(&self, other: &Matrix) -> Result<Matrix, MatrixError> {
        self.check_same_shape(other, "Element-wise division")?;

        if other.as_slice().contains(&0.0) {
            return Err(MatrixError::NumericalError);
        }

        let data = self
            .as_slice()
            .iter()
            .zip(other.as_slice())
            .map(|(a, b)| a / b)
            .collect();

        Matrix::from_vec(self.rows(), self.cols(), data)
    }

    /// Element-wise power.
    pub fn elem_pow(&self, exponent: f64) -> Result<Matrix, MatrixError> {
        if !exponent.is_finite() {
            return Err(MatrixError::NumericalError);
        }
        self.map(|x| x.powf(exponent))
    }

    /// Applies a function to every element. Fails if any result is not finite.
    pub fn map<F>(&self, f: F) -> Result<Matrix, MatrixError>
    where
        F: Fn(f64) -> f64,
    {
        let mut data = Vec::with_capacity(self.as_slice().len());

        for &x in self.as_slice() {
            let value = f(x);
            if !value.is_finite() {
                return Err(MatrixError::NumericalError);
            }
            data.push(value);
        }

        Matrix::from_vec(self.rows(), self.cols(), data)
    }
}
