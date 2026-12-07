use crate::{Matrix, MatrixError};

impl Matrix {
    /// Resolves the broadcast result shape, or fails if shapes are incompatible.
    ///
    /// Two dimensions are compatible when they are equal or one of them is 1,
    /// following NumPy/MATLAB semantics.
    fn broadcast_shape(
        &self,
        other: &Matrix,
        operation: &'static str,
    ) -> Result<(usize, usize), MatrixError> {
        let resolve = |a: usize, b: usize| {
            if a == b || b == 1 {
                Some(a)
            } else if a == 1 {
                Some(b)
            } else {
                None
            }
        };

        match (
            resolve(self.rows(), other.rows()),
            resolve(self.cols(), other.cols()),
        ) {
            (Some(r), Some(c)) => Ok((r, c)),
            _ => Err(MatrixError::DimensionMismatch {
                operation,
                expected: self.shape(),
                actual: other.shape(),
            }),
        }
    }

    /// Applies `f(a, b)` with broadcasting.
    pub fn broadcast_with<F>(
        &self,
        other: &Matrix,
        operation: &'static str,
        f: F,
    ) -> Result<Matrix, MatrixError>
    where
        F: Fn(f64, f64) -> f64,
    {
        let (rows, cols) = self.broadcast_shape(other, operation)?;
        let index = |m: &Matrix, i: usize, j: usize| {
            let r = if m.rows() == 1 { 0 } else { i };
            let c = if m.cols() == 1 { 0 } else { j };
            m.as_slice()[r * m.cols() + c]
        };

        let mut data = Vec::with_capacity(rows * cols);
        for i in 0..rows {
            for j in 0..cols {
                data.push(f(index(self, i, j), index(other, i, j)));
            }
        }

        Matrix::from_vec(rows, cols, data)
    }

    /// Broadcasting addition.
    pub fn broadcast_add(&self, other: &Matrix) -> Result<Matrix, MatrixError> {
        self.broadcast_with(other, "Broadcast addition", |a, b| a + b)
    }

    /// Broadcasting subtraction.
    pub fn broadcast_sub(&self, other: &Matrix) -> Result<Matrix, MatrixError> {
        self.broadcast_with(other, "Broadcast subtraction", |a, b| a - b)
    }

    /// Broadcasting element-wise multiplication.
    pub fn broadcast_mul(&self, other: &Matrix) -> Result<Matrix, MatrixError> {
        self.broadcast_with(other, "Broadcast multiplication", |a, b| a * b)
    }

    /// Broadcasting element-wise division. Fails if any divisor is zero.
    pub fn broadcast_div(&self, other: &Matrix) -> Result<Matrix, MatrixError> {
        if other.as_slice().contains(&0.0) {
            return Err(MatrixError::NumericalError);
        }
        self.broadcast_with(other, "Broadcast division", |a, b| a / b)
    }

    /// Sum of each column, as a `1 x cols` matrix.
    pub fn col_sums(&self) -> Result<Matrix, MatrixError> {
        let mut sums = vec![0.0; self.cols()];
        for row in self.as_slice().chunks(self.cols().max(1)) {
            for (s, &x) in sums.iter_mut().zip(row) {
                *s += x;
            }
        }
        if sums.iter().any(|x| !x.is_finite()) {
            return Err(MatrixError::NumericalError);
        }
        Matrix::from_vec(1, self.cols(), sums)
    }

    /// Sum of each row, as a `rows x 1` matrix.
    pub fn row_sums(&self) -> Result<Matrix, MatrixError> {
        let sums: Vec<f64> = if self.cols() == 0 {
            vec![0.0; self.rows()]
        } else {
            self.as_slice()
                .chunks(self.cols())
                .map(|r| r.iter().sum())
                .collect()
        };
        if sums.iter().any(|x| !x.is_finite()) {
            return Err(MatrixError::NumericalError);
        }
        Matrix::from_vec(self.rows(), 1, sums)
    }

    /// Mean of each column, as a `1 x cols` matrix.
    pub fn col_means(&self) -> Result<Matrix, MatrixError> {
        if self.rows() == 0 {
            return Err(MatrixError::EmptyInput);
        }
        Ok(self.col_sums()?.scale(1.0 / self.rows() as f64))
    }
}
