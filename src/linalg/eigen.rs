use crate::{Matrix, MatrixError};

impl Matrix {
    /// Computes eigenvalues and eigenvectors of a real symmetric matrix
    /// (classical Jacobi method) without sorting them.
    ///
    /// Returns (eigenvalues, eigenvectors). Eigenvectors are stored as columns.
    pub fn symmetric_eigen_unsorted(
        &self,
        tolerance: f64,
        max_iterations: usize,
    ) -> Result<(Vec<f64>, Self), MatrixError> {
        let (n, cols) = self.shape();

        if n != cols {
            return Err(MatrixError::NotSquare { rows: n, cols });
        }

        if !tolerance.is_finite() || tolerance <= 0.0 {
            return Err(MatrixError::NumericalError);
        }

        if self.as_slice().iter().any(|x| !x.is_finite()) {
            return Err(MatrixError::NumericalError);
        }

        // Verify symmetry.
        for i in 0..n {
            for j in (i + 1)..n {
                let a = self.get(i, j)?;
                let b = self.get(j, i)?;

                let scale = 1.0_f64.max(a.abs()).max(b.abs());

                if (a - b).abs() > tolerance * scale {
                    return Err(MatrixError::NumericalError);
                }
            }
        }

        let mut a = self.clone();
        let mut eigenvectors = Self::identity(n)?;

        if n <= 1 {
            let values = (0..n).map(|i| a.get(i, i).unwrap()).collect();

            return Ok((values, eigenvectors));
        }

        for _ in 0..max_iterations {
            // Find largest off-diagonal element.
            let mut p = 0;
            let mut q = 1;
            let mut max_value = 0.0_f64;

            for i in 0..n {
                for j in (i + 1)..n {
                    let value = a.get(i, j)?.abs();

                    if value > max_value {
                        max_value = value;
                        p = i;
                        q = j;
                    }
                }
            }

            if max_value <= tolerance {
                let eigenvalues = (0..n).map(|i| a.get(i, i).unwrap()).collect::<Vec<_>>();

                return Ok((eigenvalues, eigenvectors));
            }

            let app = a.get(p, p)?;
            let aqq = a.get(q, q)?;
            let apq = a.get(p, q)?;

            // Compute stable Jacobi rotation.
            let tau = (aqq - app) / (2.0 * apq);

            let t = if tau >= 0.0 {
                1.0 / (tau + tau.hypot(1.0))
            } else {
                -1.0 / (-tau + tau.hypot(1.0))
            };

            let c = 1.0 / (1.0 + t * t).sqrt();
            let s = t * c;

            // Update diagonal values.
            a.set(p, p, app - t * apq)?;
            a.set(q, q, aqq + t * apq)?;
            a.set(p, q, 0.0)?;
            a.set(q, p, 0.0)?;

            // Update remaining matrix entries.
            for k in 0..n {
                if k != p && k != q {
                    let akp = a.get(k, p)?;
                    let akq = a.get(k, q)?;

                    let new_kp = c * akp - s * akq;
                    let new_kq = s * akp + c * akq;

                    a.set(k, p, new_kp)?;
                    a.set(p, k, new_kp)?;

                    a.set(k, q, new_kq)?;
                    a.set(q, k, new_kq)?;
                }
            }

            // Update eigenvectors.
            for k in 0..n {
                let vkp = eigenvectors.get(k, p)?;
                let vkq = eigenvectors.get(k, q)?;

                eigenvectors.set(k, p, c * vkp - s * vkq)?;
                eigenvectors.set(k, q, s * vkp + c * vkq)?;
            }
        }

        // Verify convergence.
        let mut residual = 0.0_f64;

        for i in 0..n {
            for j in 0..n {
                if i != j {
                    residual = residual.max(a.get(i, j)?.abs());
                }
            }
        }

        if residual > tolerance {
            return Err(MatrixError::NumericalError);
        }

        let eigenvalues = (0..n).map(|i| a.get(i, i).unwrap()).collect();

        Ok((eigenvalues, eigenvectors))
    }

    /// Computes eigenvalues and eigenvectors of a real symmetric matrix,
    /// sorted by eigenvalue in descending order.
    ///
    /// Column `i` of the returned matrix is the eigenvector for eigenvalue `i`.
    pub fn symmetric_eigen(
        &self,
        tolerance: f64,
        max_iterations: usize,
    ) -> Result<(Vec<f64>, Self), MatrixError> {
        let (values, vectors) = self.symmetric_eigen_unsorted(tolerance, max_iterations)?;
        let n = values.len();

        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| values[b].total_cmp(&values[a]));

        let sorted_values: Vec<f64> = order.iter().map(|&i| values[i]).collect();
        let mut sorted_vectors = Self::zeros(n, n)?;
        for (new_col, &old_col) in order.iter().enumerate() {
            for row in 0..n {
                sorted_vectors.set(row, new_col, vectors.get(row, old_col)?)?;
            }
        }

        Ok((sorted_values, sorted_vectors))
    }
}
