use crate::{Matrix, MatrixError};

impl Matrix {
    /// Computes the full QR decomposition using Householder reflections.
    ///
    /// Returns Q (m x m) and R (m x n), such that A = Q * R.
    pub fn qr(&self) -> Result<(Self, Self), MatrixError> {
        let (m, n) = self.shape();

        if self.as_slice().iter().any(|x| !x.is_finite()) {
            return Err(MatrixError::NumericalError);
        }

        let mut r = self.clone();
        let mut q = Self::identity(m)?;

        for k in 0..m.min(n) {
            // Extract the active part of column k.
            let mut x = Vec::with_capacity(m - k);

            for i in k..m {
                x.push(r.get(i, k)?);
            }

            // Stable Euclidean norm using hypot.
            let norm = x.iter().fold(0.0_f64, |acc, value| acc.hypot(*value));

            if norm == 0.0 {
                continue;
            }

            // Normalize before constructing the reflector.
            for value in &mut x {
                *value /= norm;
            }

            // Construct the Householder vector.
            let sign = if x[0] >= 0.0 { 1.0 } else { -1.0 };
            x[0] += sign;

            let v_norm = x.iter().fold(0.0_f64, |acc, value| acc.hypot(*value));

            if v_norm == 0.0 || !v_norm.is_finite() {
                return Err(MatrixError::NumericalError);
            }

            for value in &mut x {
                *value /= v_norm;
            }

            // Apply H to R: R = H * R.
            for j in k..n {
                let mut dot = 0.0;

                for (offset, &v) in x.iter().enumerate() {
                    dot += v * r.get(k + offset, j)?;
                }

                for (offset, &v) in x.iter().enumerate() {
                    let row = k + offset;
                    let value = r.get(row, j)? - 2.0 * v * dot;
                    r.set(row, j, value)?;
                }
            }

            // Apply H to Q from the right: Q = Q * H.
            for i in 0..m {
                let mut dot = 0.0;

                for (offset, &v) in x.iter().enumerate() {
                    dot += q.get(i, k + offset)? * v;
                }

                for (offset, &v) in x.iter().enumerate() {
                    let col = k + offset;
                    let value = q.get(i, col)? - 2.0 * dot * v;
                    q.set(i, col, value)?;
                }
            }

            // Explicitly remove floating-point noise below the diagonal.
            for i in (k + 1)..m {
                r.set(i, k, 0.0)?;
            }

            r.set(k, k, -sign * norm)?;
        }

        if q.as_slice()
            .iter()
            .chain(r.as_slice())
            .any(|x| !x.is_finite())
        {
            return Err(MatrixError::NumericalError);
        }

        Ok((q, r))
    }

    /// Computes the reduced ("economy") QR decomposition.
    ///
    /// For an `m x n` matrix with `m >= n` returns `Q` (`m x n`) with
    /// orthonormal columns and `R` (`n x n`) upper triangular. For `m < n`
    /// this is identical to the full decomposition.
    pub fn qr_reduced(&self) -> Result<(Self, Self), MatrixError> {
        let (m, n) = self.shape();
        let (q, r) = self.qr()?;
        let k = m.min(n);
        Ok((q.slice(0..m, 0..k)?, r.slice(0..k, 0..n)?))
    }
}
