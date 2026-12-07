use crate::{Matrix, MatrixError};

#[derive(Debug, Clone)]
/// LU decomposition with partial pivoting: `P * A = L * U`.
pub struct LU {
    pub l: Matrix,
    pub u: Matrix,
    pub permutation: Vec<usize>,
    pub swaps: usize,
}

impl LU {
    pub fn decompose(matrix: &Matrix) -> Result<Self, MatrixError> {
        let (n, cols) = matrix.shape();

        if n != cols {
            return Err(MatrixError::NotSquare { rows: n, cols });
        }

        if matrix.as_slice().iter().any(|x| !x.is_finite()) {
            return Err(MatrixError::NumericalError);
        }

        // Pivots below this threshold are treated as zero: the matrix is
        // singular to working precision.
        let tolerance = f64::EPSILON * n as f64 * matrix.max_abs();

        let mut u = matrix.clone();
        let mut l = Matrix::identity(n)?;

        let mut permutation: Vec<usize> = (0..n).collect();
        let mut swaps = 0;

        for k in 0..n {
            // Find the largest absolute pivot.
            let mut pivot = k;

            for i in (k + 1)..n {
                if u.get(i, k)?.abs() > u.get(pivot, k)?.abs() {
                    pivot = i;
                }
            }

            let pivot_value = u.get(pivot, k)?;

            if !pivot_value.is_finite() {
                return Err(MatrixError::NumericalError);
            }

            if pivot_value.abs() <= tolerance {
                return Err(MatrixError::SingularMatrix);
            }

            // Swap rows in U.
            if pivot != k {
                for j in 0..n {
                    let a = u.get(k, j)?;
                    let b = u.get(pivot, j)?;

                    u.set(k, j, b)?;
                    u.set(pivot, j, a)?;
                }

                // Swap previously computed entries in L.
                for j in 0..k {
                    let a = l.get(k, j)?;
                    let b = l.get(pivot, j)?;

                    l.set(k, j, b)?;
                    l.set(pivot, j, a)?;
                }

                permutation.swap(k, pivot);
                swaps += 1;
            }

            // Eliminate entries below the pivot.
            let pivot_value = u.get(k, k)?;

            for i in (k + 1)..n {
                let factor = u.get(i, k)? / pivot_value;

                l.set(i, k, factor)?;
                u.set(i, k, 0.0)?;

                for j in (k + 1)..n {
                    let value = u.get(i, j)? - factor * u.get(k, j)?;

                    u.set(i, j, value)?;
                }
            }
        }

        Ok(Self {
            l,
            u,
            permutation,
            swaps,
        })
    }
}
