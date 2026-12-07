use crate::error::MatrixError;

/// Products larger than this many multiply-adds are computed in parallel.
const PARALLEL_THRESHOLD: usize = 1 << 21;

/// A dense, row-major matrix of `f64` values.
#[derive(Debug, Clone, PartialEq)]
pub struct Matrix {
    rows: usize,
    cols: usize,
    data: Vec<f64>,
}

impl Matrix {
    /// Creates a zero-filled matrix.
    pub fn zeros(rows: usize, cols: usize) -> Result<Self, MatrixError> {
        let size = rows.checked_mul(cols).ok_or(MatrixError::SizeOverflow)?;

        Ok(Self {
            rows,
            cols,
            data: vec![0.0; size],
        })
    }

    /// Creates a matrix from row-major data.
    pub fn from_vec(rows: usize, cols: usize, data: Vec<f64>) -> Result<Self, MatrixError> {
        let expected = rows.checked_mul(cols).ok_or(MatrixError::SizeOverflow)?;

        if expected != data.len() {
            return Err(MatrixError::InvalidDataLength {
                expected,
                actual: data.len(),
            });
        }

        Ok(Self { rows, cols, data })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn shape(&self) -> (usize, usize) {
        (self.rows, self.cols)
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    /// Returns an element at the specified position.
    pub fn get(&self, row: usize, col: usize) -> Result<f64, MatrixError> {
        if row >= self.rows || col >= self.cols {
            return Err(MatrixError::IndexOutOfBounds {
                row,
                col,
                rows: self.rows,
                cols: self.cols,
            });
        }

        Ok(self.data[row * self.cols + col])
    }

    /// Updates an element.
    pub fn set(&mut self, row: usize, col: usize, value: f64) -> Result<(), MatrixError> {
        if row >= self.rows || col >= self.cols {
            return Err(MatrixError::IndexOutOfBounds {
                row,
                col,
                rows: self.rows,
                cols: self.cols,
            });
        }

        self.data[row * self.cols + col] = value;
        Ok(())
    }

    /// Returns the matrix transpose.
    pub fn transpose(&self) -> Self {
        let mut result = Self {
            rows: self.cols,
            cols: self.rows,
            data: vec![0.0; self.data.len()],
        };

        for i in 0..self.rows {
            for j in 0..self.cols {
                result.data[j * result.cols + i] = self.data[i * self.cols + j];
            }
        }

        result
    }

    /// Element-wise matrix addition.
    pub fn try_add(&self, rhs: &Self) -> Result<Self, MatrixError> {
        if self.shape() != rhs.shape() {
            return Err(MatrixError::DimensionMismatch {
                operation: "Addition",
                expected: self.shape(),
                actual: rhs.shape(),
            });
        }

        let data = self
            .data
            .iter()
            .zip(rhs.data.iter())
            .map(|(a, b)| a + b)
            .collect();

        Ok(Self {
            rows: self.rows,
            cols: self.cols,
            data,
        })
    }

    /// Element-wise matrix subtraction.
    pub fn try_sub(&self, rhs: &Self) -> Result<Self, MatrixError> {
        if self.shape() != rhs.shape() {
            return Err(MatrixError::DimensionMismatch {
                operation: "Subtraction",
                expected: self.shape(),
                actual: rhs.shape(),
            });
        }

        let data = self
            .data
            .iter()
            .zip(rhs.data.iter())
            .map(|(a, b)| a - b)
            .collect();

        Ok(Self {
            rows: self.rows,
            cols: self.cols,
            data,
        })
    }

    /// Standard matrix multiplication.
    pub fn matmul(&self, rhs: &Self) -> Result<Self, MatrixError> {
        if self.cols != rhs.rows {
            return Err(MatrixError::DimensionMismatch {
                operation: "Multiplication",
                expected: (self.cols, rhs.cols),
                actual: (rhs.rows, rhs.cols),
            });
        }

        let mut result = Self::zeros(self.rows, rhs.cols)?;

        if self.rows == 0 || rhs.cols == 0 {
            return Ok(result);
        }

        let work = self.rows.saturating_mul(self.cols).saturating_mul(rhs.cols);
        let threads = if work >= PARALLEL_THRESHOLD {
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1)
                .min(self.rows)
        } else {
            1
        };

        let inner = self.cols;
        let out_cols = rhs.cols;
        let (lhs_data, rhs_data) = (&self.data, &rhs.data);

        // Computes the rows [first_row, first_row + chunk_rows) of the product.
        let kernel = |first_row: usize, chunk: &mut [f64]| {
            for (local, out_row) in chunk.chunks_mut(out_cols).enumerate() {
                let i = first_row + local;
                for k in 0..inner {
                    let a = lhs_data[i * inner + k];
                    let b_row = &rhs_data[k * out_cols..(k + 1) * out_cols];
                    for (o, &b) in out_row.iter_mut().zip(b_row) {
                        *o += a * b;
                    }
                }
            }
        };

        if threads <= 1 {
            kernel(0, &mut result.data);
        } else {
            let rows_per_thread = self.rows.div_ceil(threads);
            std::thread::scope(|scope| {
                for (index, chunk) in result
                    .data
                    .chunks_mut(rows_per_thread * out_cols)
                    .enumerate()
                {
                    let kernel = &kernel;
                    scope.spawn(move || kernel(index * rows_per_thread, chunk));
                }
            });
        }

        Ok(result)
    }

    /// Multiplies every element by a scalar.
    pub fn scale(&self, scalar: f64) -> Self {
        let data = self.data.iter().map(|x| x * scalar).collect();

        Self {
            rows: self.rows,
            cols: self.cols,
            data,
        }
    }

    /// Returns the underlying data as a slice.
    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    /// Creates an identity matrix.
    pub fn identity(size: usize) -> Result<Self, MatrixError> {
        let mut matrix = Self::zeros(size, size)?;

        for i in 0..size {
            matrix.data[i * size + i] = 1.0;
        }

        Ok(matrix)
    }

    /// Creates a diagonal matrix.
    pub fn diagonal(values: &[f64]) -> Result<Self, MatrixError> {
        let size = values.len();

        let mut matrix = Self::zeros(size, size)?;

        for (i, value) in values.iter().enumerate() {
            matrix.data[i * size + i] = *value;
        }

        Ok(matrix)
    }

    /// Element-wise square root (fails on negative input).
    pub fn sqrt(&self) -> Result<Matrix, MatrixError> {
        self.map(f64::sqrt)
    }

    /// Element-wise power.
    pub fn powf(&self, exponent: f64) -> Result<Matrix, MatrixError> {
        self.map(|x| x.powf(exponent))
    }

    /// Element-wise sine.
    pub fn sin(&self) -> Result<Matrix, MatrixError> {
        self.map(f64::sin)
    }

    /// Element-wise cosine.
    pub fn cos(&self) -> Result<Matrix, MatrixError> {
        self.map(f64::cos)
    }

    /// Element-wise exponential.
    pub fn exp(&self) -> Result<Matrix, MatrixError> {
        self.map(f64::exp)
    }

    /// Element-wise natural logarithm.
    pub fn ln(&self) -> Result<Matrix, MatrixError> {
        self.map(f64::ln)
    }

    /// Returns the sum of all elements.
    ///
    /// Fails with [`MatrixError::NumericalError`] if any element or the
    /// result is not finite (consistent with `Vector::sum`).
    pub fn sum(&self) -> Result<f64, MatrixError> {
        let sum: f64 = self.data.iter().sum();
        if self.data.iter().any(|x| !x.is_finite()) || !sum.is_finite() {
            return Err(MatrixError::NumericalError);
        }
        Ok(sum)
    }

    /// Largest absolute value of any element (0.0 for an empty matrix).
    pub fn max_abs(&self) -> f64 {
        self.data.iter().fold(0.0_f64, |m, x| m.max(x.abs()))
    }
}

pub mod broadcast;
pub mod constructors;
pub mod elementwise;
pub mod slicing;
