use crate::error::MatrixError;

#[derive(Debug, Clone, PartialEq)]
pub struct Vector {
    data: Vec<f64>,
}

impl Vector {
    pub fn from_vec(data: Vec<f64>) -> Self {
        Self { data }
    }

    pub fn zeros(size: usize) -> Self {
        Self {
            data: vec![0.0; size],
        }
    }

    pub fn len(&self) -> usize {
        self.data.len()
    }

    pub fn is_empty(&self) -> bool {
        self.data.is_empty()
    }

    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }

    pub fn get(&self, index: usize) -> Option<f64> {
        self.data.get(index).copied()
    }

    pub fn set(&mut self, index: usize, value: f64) -> bool {
        if let Some(element) = self.data.get_mut(index) {
            *element = value;
            true
        } else {
            false
        }
    }

    pub fn dot(&self, rhs: &Self) -> Result<f64, MatrixError> {
        if self.len() != rhs.len() {
            return Err(MatrixError::DimensionMismatch {
                operation: "Dot product",
                expected: (self.len(), 1),
                actual: (rhs.len(), 1),
            });
        }

        Ok(self
            .data
            .iter()
            .zip(rhs.data.iter())
            .map(|(a, b)| a * b)
            .sum())
    }

    pub fn norm(&self) -> f64 {
        self.data.iter().map(|x| x * x).sum::<f64>().sqrt()
    }

    pub fn normalize(&self) -> Result<Self, MatrixError> {
        let magnitude = self.norm();

        if magnitude == 0.0 || !magnitude.is_finite() {
            return Err(MatrixError::ZeroVector);
        }

        Ok(Self {
            data: self.data.iter().map(|x| x / magnitude).collect(),
        })
    }

    pub fn scale(&self, scalar: f64) -> Self {
        Self {
            data: self.data.iter().map(|x| x * scalar).collect(),
        }
    }

    pub fn try_add(&self, rhs: &Self) -> Result<Self, MatrixError> {
        if self.len() != rhs.len() {
            return Err(MatrixError::DimensionMismatch {
                operation: "Vector addition",
                expected: (self.len(), 1),
                actual: (rhs.len(), 1),
            });
        }

        Ok(Self {
            data: self
                .data
                .iter()
                .zip(rhs.data.iter())
                .map(|(a, b)| a + b)
                .collect(),
        })
    }

    /// Vector of ones.
    pub fn ones(size: usize) -> Self {
        Self {
            data: vec![1.0; size],
        }
    }

    /// `count` evenly spaced values from `start` to `end` inclusive.
    pub fn linspace(start: f64, end: f64, count: usize) -> Self {
        let data = match count {
            0 => Vec::new(),
            1 => vec![start],
            _ => {
                let step = (end - start) / (count - 1) as f64;
                (0..count)
                    .map(|i| {
                        if i == count - 1 {
                            end
                        } else {
                            start + step * i as f64
                        }
                    })
                    .collect()
            }
        };
        Self { data }
    }

    /// Element-wise vector subtraction.
    pub fn try_sub(&self, rhs: &Self) -> Result<Self, MatrixError> {
        if self.len() != rhs.len() {
            return Err(MatrixError::DimensionMismatch {
                operation: "Vector subtraction",
                expected: (self.len(), 1),
                actual: (rhs.len(), 1),
            });
        }

        Ok(Self {
            data: self
                .data
                .iter()
                .zip(rhs.data.iter())
                .map(|(a, b)| a - b)
                .collect(),
        })
    }

    /// Converts to a `len x 1` column matrix.
    pub fn to_column_matrix(&self) -> Result<crate::Matrix, MatrixError> {
        crate::Matrix::from_vec(self.len(), 1, self.data.clone())
    }
}
