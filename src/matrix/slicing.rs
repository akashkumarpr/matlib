use crate::{Matrix, MatrixError};

impl Matrix {
    /// Extracts a complete row.
    pub fn row(&self, row: usize) -> Result<Vec<f64>, MatrixError> {
        if row >= self.rows() {
            return Err(MatrixError::IndexOutOfBounds {
                row,
                col: 0,
                rows: self.rows(),
                cols: self.cols(),
            });
        }

        let start = row * self.cols();
        Ok(self.as_slice()[start..start + self.cols()].to_vec())
    }

    /// Extracts a complete column.
    pub fn column(&self, col: usize) -> Result<Vec<f64>, MatrixError> {
        if col >= self.cols() {
            return Err(MatrixError::IndexOutOfBounds {
                row: 0,
                col,
                rows: self.rows(),
                cols: self.cols(),
            });
        }

        Ok(self
            .as_slice()
            .iter()
            .skip(col)
            .step_by(self.cols().max(1))
            .copied()
            .collect())
    }

    /// Extracts a rectangular submatrix (`rows` and `cols` are half-open ranges).
    pub fn slice(
        &self,
        row_range: std::ops::Range<usize>,
        col_range: std::ops::Range<usize>,
    ) -> Result<Matrix, MatrixError> {
        if row_range.start > row_range.end
            || col_range.start > col_range.end
            || row_range.end > self.rows()
            || col_range.end > self.cols()
        {
            return Err(MatrixError::IndexOutOfBounds {
                row: row_range.start,
                col: col_range.start,
                rows: self.rows(),
                cols: self.cols(),
            });
        }

        let rows = row_range.len();
        let cols = col_range.len();
        let mut data = Vec::with_capacity(rows * cols);

        for row in row_range {
            let base = row * self.cols();
            data.extend_from_slice(&self.as_slice()[base + col_range.start..base + col_range.end]);
        }

        Matrix::from_vec(rows, cols, data)
    }
}
