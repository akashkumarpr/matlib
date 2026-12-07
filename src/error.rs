use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MatrixError {
    SizeOverflow,
    SingularMatrix,

    NotSquare {
        rows: usize,
        cols: usize,
    },

    NumericalError,
    ZeroVector,
    NotConverged {
        iterations: usize,
    },
    EmptyInput,

    InvalidDataLength {
        expected: usize,
        actual: usize,
    },

    DimensionMismatch {
        operation: &'static str,
        expected: (usize, usize),
        actual: (usize, usize),
    },

    IndexOutOfBounds {
        row: usize,
        col: usize,
        rows: usize,
        cols: usize,
    },
}

impl fmt::Display for MatrixError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::SizeOverflow => {
                write!(f, "Matrix dimensions overflow")
            }

            Self::InvalidDataLength { expected, actual } => {
                write!(f, "Expected {} elements, received {}", expected, actual)
            }

            Self::DimensionMismatch {
                operation,
                expected,
                actual,
            } => {
                write!(
                    f,
                    "{} requires dimensions {:?}, got {:?}",
                    operation, expected, actual
                )
            }

            Self::IndexOutOfBounds {
                row,
                col,
                rows,
                cols,
            } => {
                write!(
                    f,
                    "Index ({}, {}) out of bounds for {}x{} matrix",
                    row, col, rows, cols
                )
            }

            Self::SingularMatrix => {
                write!(f, "Matrix is singular and cannot be inverted")
            }

            Self::NotSquare { rows, cols } => {
                write!(f, "Expected square matrix, got {}x{}", rows, cols)
            }

            Self::ZeroVector => {
                write!(
                    f,
                    "Operation is undefined for a zero-length or zero-magnitude vector"
                )
            }

            Self::NotConverged { iterations } => {
                write!(
                    f,
                    "Algorithm did not converge within {} iterations",
                    iterations
                )
            }

            Self::EmptyInput => {
                write!(f, "Input is empty")
            }

            Self::NumericalError => {
                write!(f, "Numerical computation failed")
            }
        }
    }
}

impl std::error::Error for MatrixError {}
