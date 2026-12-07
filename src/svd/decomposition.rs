use crate::{Matrix, MatrixError, Vector};

const MAX_SWEEPS: usize = 60;

/// Thin singular value decomposition `A = U * diag(s) * V^T`.
///
/// For an `m x n` matrix with `k = min(m, n)`:
/// * `u` is `m x k` with orthonormal columns,
/// * `s` holds `k` singular values in descending order,
/// * `v` is `n x k` with orthonormal columns.
#[derive(Debug, Clone)]
pub struct SVD {
    pub u: Matrix,
    pub s: Vec<f64>,
    pub v: Matrix,
}

impl SVD {
    /// Computes the SVD with the one-sided Jacobi (Hestenes) method.
    pub fn decompose(matrix: &Matrix) -> Result<Self, MatrixError> {
        if matrix.as_slice().iter().any(|x| !x.is_finite()) {
            return Err(MatrixError::NumericalError);
        }
        if matrix.is_empty() {
            return Err(MatrixError::EmptyInput);
        }

        // The Jacobi iteration needs rows >= cols; otherwise decompose A^T
        // and swap the roles of U and V.
        if matrix.rows() < matrix.cols() {
            let t = Self::jacobi_tall(&matrix.transpose())?;
            return Ok(Self {
                u: t.v,
                s: t.s,
                v: t.u,
            });
        }

        Self::jacobi_tall(matrix)
    }

    fn jacobi_tall(a: &Matrix) -> Result<Self, MatrixError> {
        let (m, n) = a.shape();
        let mut u = a.clone();
        let mut v = Matrix::identity(n)?;

        // Columns whose norm falls below this are numerical zeros (rank
        // deficiency). Rotating them against rounding noise never converges.
        let scale = a.as_slice().iter().fold(0.0_f64, |acc, x| acc.hypot(*x));
        let negligible_norm = f64::EPSILON * m.max(n) as f64 * scale;

        let mut converged = false;

        for _ in 0..MAX_SWEEPS {
            let mut rotated = false;

            for p in 0..n.saturating_sub(1) {
                for q in (p + 1)..n {
                    let (mut alpha, mut beta, mut gamma) = (0.0, 0.0, 0.0);
                    for i in 0..m {
                        let up = u.get(i, p)?;
                        let uq = u.get(i, q)?;
                        alpha += up * up;
                        beta += uq * uq;
                        gamma += up * uq;
                    }

                    if gamma == 0.0
                        || alpha.sqrt() <= negligible_norm
                        || beta.sqrt() <= negligible_norm
                        || gamma.abs() <= f64::EPSILON * (alpha * beta).sqrt()
                    {
                        continue;
                    }

                    rotated = true;

                    let zeta = (beta - alpha) / (2.0 * gamma);
                    let t = zeta.signum() / (zeta.abs() + zeta.hypot(1.0));
                    let t = if zeta == 0.0 { 1.0 } else { t };
                    let c = 1.0 / (1.0 + t * t).sqrt();
                    let s = c * t;

                    for i in 0..m {
                        let up = u.get(i, p)?;
                        let uq = u.get(i, q)?;
                        u.set(i, p, c * up - s * uq)?;
                        u.set(i, q, s * up + c * uq)?;
                    }
                    for i in 0..n {
                        let vp = v.get(i, p)?;
                        let vq = v.get(i, q)?;
                        v.set(i, p, c * vp - s * vq)?;
                        v.set(i, q, s * vp + c * vq)?;
                    }
                }
            }

            if !rotated {
                converged = true;
                break;
            }
        }

        if !converged {
            return Err(MatrixError::NotConverged {
                iterations: MAX_SWEEPS,
            });
        }

        // Singular values are the column norms of the rotated matrix.
        let mut norms = vec![0.0_f64; n];
        for (j, norm) in norms.iter_mut().enumerate() {
            for i in 0..m {
                *norm = norm.hypot(u.get(i, j)?);
            }
        }

        // Sort descending.
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| norms[b].total_cmp(&norms[a]));

        let s: Vec<f64> = order.iter().map(|&j| norms[j]).collect();
        let s_max = s.first().copied().unwrap_or(0.0);
        let negligible = f64::EPSILON * m.max(n) as f64 * s_max;

        let mut u_sorted = Matrix::zeros(m, n)?;
        let mut v_sorted = Matrix::zeros(n, n)?;
        let mut filled = vec![false; n];

        for (new_j, &old_j) in order.iter().enumerate() {
            for i in 0..n {
                v_sorted.set(i, new_j, v.get(i, old_j)?)?;
            }
            if s[new_j] > negligible && s[new_j] > 0.0 {
                for i in 0..m {
                    u_sorted.set(i, new_j, u.get(i, old_j)? / s[new_j])?;
                }
                filled[new_j] = true;
            }
        }

        // Rank-deficient input: complete U with orthonormal columns so that
        // U^T U = I still holds.
        for j in 0..n {
            if !filled[j] {
                Self::complete_column(&mut u_sorted, j, &filled)?;
                filled[j] = true;
            }
        }

        Ok(Self {
            u: u_sorted,
            s,
            v: v_sorted,
        })
    }

    /// Fills column `j` with a unit vector orthogonal to all filled columns.
    fn complete_column(u: &mut Matrix, j: usize, filled: &[bool]) -> Result<(), MatrixError> {
        let m = u.rows();

        for candidate in 0..m {
            let mut w = vec![0.0; m];
            w[candidate] = 1.0;

            // Two Gram-Schmidt passes for numerical orthogonality.
            for _ in 0..2 {
                for (k, _) in filled.iter().enumerate().filter(|&(k, &f)| f && k != j) {
                    let mut dot = 0.0;
                    for (i, &wi) in w.iter().enumerate() {
                        dot += wi * u.get(i, k)?;
                    }
                    for (i, wi) in w.iter_mut().enumerate() {
                        *wi -= dot * u.get(i, k)?;
                    }
                }
            }

            let norm = w.iter().fold(0.0_f64, |acc, x| acc.hypot(*x));
            if norm > 1e-8 {
                for (i, wi) in w.iter().enumerate() {
                    u.set(i, j, wi / norm)?;
                }
                return Ok(());
            }
        }

        Err(MatrixError::NumericalError)
    }

    /// Default rank tolerance: `eps * max(m, n) * largest singular value`.
    pub fn default_tolerance(&self) -> f64 {
        let max_dim = self.u.rows().max(self.v.rows());
        f64::EPSILON * max_dim as f64 * self.s.first().copied().unwrap_or(0.0)
    }

    /// Numerical rank: number of singular values above the tolerance.
    pub fn rank(&self) -> usize {
        let tol = self.default_tolerance();
        self.s.iter().filter(|&&x| x > tol).count()
    }

    /// 2-norm condition number (infinite for rank-deficient matrices).
    pub fn condition_number(&self) -> f64 {
        match (self.s.first(), self.s.last()) {
            (Some(&max), Some(&min)) if min > self.default_tolerance() => max / min,
            _ => f64::INFINITY,
        }
    }

    /// Rebuilds `U * diag(s) * V^T`.
    pub fn reconstruct(&self) -> Result<Matrix, MatrixError> {
        let scaled = Matrix::from_fn(self.u.rows(), self.s.len(), |i, j| {
            self.u.as_slice()[i * self.s.len() + j] * self.s[j]
        })?;
        scaled.matmul(&self.v.transpose())
    }

    /// Moore-Penrose pseudo-inverse (`n x m` for an `m x n` input).
    pub fn pseudo_inverse(&self) -> Result<Matrix, MatrixError> {
        let tol = self.default_tolerance();
        let k = self.s.len();

        // V * diag(1/s) * U^T, dropping negligible singular values.
        let v_scaled = Matrix::from_fn(self.v.rows(), k, |i, j| {
            if self.s[j] > tol {
                self.v.as_slice()[i * k + j] / self.s[j]
            } else {
                0.0
            }
        })?;

        v_scaled.matmul(&self.u.transpose())
    }
}

impl Matrix {
    /// Thin singular value decomposition. See [`SVD`].
    pub fn svd(&self) -> Result<SVD, MatrixError> {
        SVD::decompose(self)
    }

    /// Numerical rank computed from the singular values.
    pub fn rank(&self) -> Result<usize, MatrixError> {
        Ok(self.svd()?.rank())
    }

    /// 2-norm condition number.
    pub fn condition_number(&self) -> Result<f64, MatrixError> {
        Ok(self.svd()?.condition_number())
    }

    /// Moore-Penrose pseudo-inverse.
    pub fn pinv(&self) -> Result<Matrix, MatrixError> {
        self.svd()?.pseudo_inverse()
    }

    /// Minimum-norm least-squares solution of `A x ~ b`.
    ///
    /// Unlike [`Matrix::least_squares`], this accepts rank-deficient and
    /// underdetermined systems.
    pub fn least_squares_svd(&self, b: &Vector) -> Result<Vector, MatrixError> {
        if b.len() != self.rows() {
            return Err(MatrixError::DimensionMismatch {
                operation: "SVD least squares vector",
                expected: (self.rows(), 1),
                actual: (b.len(), 1),
            });
        }
        if b.as_slice().iter().any(|x| !x.is_finite()) {
            return Err(MatrixError::NumericalError);
        }

        let x = self.pinv()?.matmul(&b.to_column_matrix()?)?;
        Ok(Vector::from_vec(x.as_slice().to_vec()))
    }
}
