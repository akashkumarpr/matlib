use crate::{Matrix, MatrixError};

/// Minimal SplitMix64 generator: deterministic, seedable, dependency-free.
/// Intended for tests, examples and benchmarks, not for cryptography.
struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    /// Uniform value in [0, 1).
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
}

impl Matrix {
    /// Matrix filled with ones.
    pub fn ones(rows: usize, cols: usize) -> Result<Self, MatrixError> {
        Self::full(rows, cols, 1.0)
    }

    /// Matrix filled with a constant value.
    pub fn full(rows: usize, cols: usize, value: f64) -> Result<Self, MatrixError> {
        let size = rows.checked_mul(cols).ok_or(MatrixError::SizeOverflow)?;
        Self::from_vec(rows, cols, vec![value; size])
    }

    /// MATLAB-style alias for [`Matrix::identity`].
    pub fn eye(size: usize) -> Result<Self, MatrixError> {
        Self::identity(size)
    }

    /// Builds a matrix from nested rows. All rows must have equal length.
    pub fn from_rows(rows: &[Vec<f64>]) -> Result<Self, MatrixError> {
        let cols = rows.first().map_or(0, Vec::len);
        let mut data = Vec::with_capacity(rows.len().saturating_mul(cols));

        for row in rows {
            if row.len() != cols {
                return Err(MatrixError::InvalidDataLength {
                    expected: cols,
                    actual: row.len(),
                });
            }
            data.extend_from_slice(row);
        }

        Self::from_vec(rows.len(), cols, data)
    }

    /// Builds a matrix by calling `f(row, col)` for every element.
    pub fn from_fn<F>(rows: usize, cols: usize, mut f: F) -> Result<Self, MatrixError>
    where
        F: FnMut(usize, usize) -> f64,
    {
        let size = rows.checked_mul(cols).ok_or(MatrixError::SizeOverflow)?;
        let mut data = Vec::with_capacity(size);

        for i in 0..rows {
            for j in 0..cols {
                data.push(f(i, j));
            }
        }

        Self::from_vec(rows, cols, data)
    }

    /// Uniform random matrix in `[0, 1)`; the same seed gives the same matrix.
    pub fn rand(rows: usize, cols: usize, seed: u64) -> Result<Self, MatrixError> {
        let mut rng = SplitMix64(seed);
        Self::from_fn(rows, cols, |_, _| rng.next_f64())
    }

    /// Standard-normal random matrix (Box-Muller); deterministic for a seed.
    pub fn randn(rows: usize, cols: usize, seed: u64) -> Result<Self, MatrixError> {
        let mut rng = SplitMix64(seed);
        Self::from_fn(rows, cols, |_, _| {
            let u1 = 1.0 - rng.next_f64(); // in (0, 1]
            let u2 = rng.next_f64();
            (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
        })
    }
}
