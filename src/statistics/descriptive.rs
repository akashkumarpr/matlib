use crate::{MatrixError, Vector};

impl Vector {
    /// Returns the arithmetic mean.
    pub fn mean(&self) -> Result<f64, MatrixError> {
        let data = self.as_slice();

        if data.is_empty() {
            return Err(MatrixError::NumericalError);
        }

        if data.iter().any(|x| !x.is_finite()) {
            return Err(MatrixError::NumericalError);
        }

        let sum: f64 = data.iter().sum();
        let mean = sum / data.len() as f64;

        if !mean.is_finite() {
            return Err(MatrixError::NumericalError);
        }

        Ok(mean)
    }

    /// Returns the median.
    pub fn median(&self) -> Result<f64, MatrixError> {
        let mut data = self.as_slice().to_vec();

        if data.is_empty() {
            return Err(MatrixError::NumericalError);
        }

        if data.iter().any(|x| !x.is_finite()) {
            return Err(MatrixError::NumericalError);
        }

        data.sort_by(f64::total_cmp);

        let n = data.len();

        let median = if n.is_multiple_of(2) {
            let a = data[n / 2 - 1];
            let b = data[n / 2];

            a / 2.0 + b / 2.0
        } else {
            data[n / 2]
        };

        Ok(median)
    }

    /// Returns sample variance (n - 1 denominator).
    pub fn variance(&self) -> Result<f64, MatrixError> {
        let data = self.as_slice();

        if data.len() < 2 {
            return Err(MatrixError::NumericalError);
        }

        let mean = self.mean()?;

        let variance =
            data.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (data.len() - 1) as f64;

        if !variance.is_finite() {
            return Err(MatrixError::NumericalError);
        }

        Ok(variance)
    }

    /// Returns sample covariance with another vector.
    pub fn covariance(&self, other: &Vector) -> Result<f64, MatrixError> {
        let x = self.as_slice();
        let y = other.as_slice();

        if x.len() != y.len() {
            return Err(MatrixError::DimensionMismatch {
                operation: "Covariance",
                expected: (x.len(), 1),
                actual: (y.len(), 1),
            });
        }

        if x.len() < 2 {
            return Err(MatrixError::NumericalError);
        }

        if x.iter().chain(y.iter()).any(|v| !v.is_finite()) {
            return Err(MatrixError::NumericalError);
        }

        let mean_x = self.mean()?;
        let mean_y = other.mean()?;

        let covariance = x
            .iter()
            .zip(y.iter())
            .map(|(&a, &b)| (a - mean_x) * (b - mean_y))
            .sum::<f64>()
            / (x.len() - 1) as f64;

        if !covariance.is_finite() {
            return Err(MatrixError::NumericalError);
        }

        Ok(covariance)
    }

    /// Returns Pearson correlation coefficient.
    pub fn correlation(&self, other: &Vector) -> Result<f64, MatrixError> {
        let covariance = self.covariance(other)?;
        let std_x = self.std_dev()?;
        let std_y = other.std_dev()?;

        let denominator = std_x * std_y;

        if !denominator.is_finite() || denominator == 0.0 {
            return Err(MatrixError::NumericalError);
        }

        let correlation = covariance / denominator;

        if !correlation.is_finite() {
            return Err(MatrixError::NumericalError);
        }

        Ok(correlation.clamp(-1.0, 1.0))
    }

    /// Returns population variance (n denominator).
    pub fn population_variance(&self) -> Result<f64, MatrixError> {
        let data = self.as_slice();

        if data.is_empty() {
            return Err(MatrixError::NumericalError);
        }

        let mean = self.mean()?;

        let variance = data.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / data.len() as f64;

        if !variance.is_finite() {
            return Err(MatrixError::NumericalError);
        }

        Ok(variance)
    }

    /// Returns population standard deviation.
    pub fn population_std_dev(&self) -> Result<f64, MatrixError> {
        Ok(self.population_variance()?.sqrt())
    }

    /// Returns sample standard deviation.
    pub fn std_dev(&self) -> Result<f64, MatrixError> {
        Ok(self.variance()?.sqrt())
    }

    /// Returns the minimum value.
    pub fn min(&self) -> Result<f64, MatrixError> {
        self.as_slice()
            .iter()
            .copied()
            .try_fold(f64::INFINITY, |acc, x| {
                if !x.is_finite() {
                    return Err(MatrixError::NumericalError);
                }

                Ok(acc.min(x))
            })
            .and_then(|value| {
                if value.is_finite() {
                    Ok(value)
                } else {
                    Err(MatrixError::NumericalError)
                }
            })
    }

    /// Returns the maximum value.
    pub fn max(&self) -> Result<f64, MatrixError> {
        self.as_slice()
            .iter()
            .copied()
            .try_fold(f64::NEG_INFINITY, |acc, x| {
                if !x.is_finite() {
                    return Err(MatrixError::NumericalError);
                }

                Ok(acc.max(x))
            })
            .and_then(|value| {
                if value.is_finite() {
                    Ok(value)
                } else {
                    Err(MatrixError::NumericalError)
                }
            })
    }

    /// Returns the sum of all elements.
    pub fn sum(&self) -> Result<f64, MatrixError> {
        let data = self.as_slice();

        if data.iter().any(|x| !x.is_finite()) {
            return Err(MatrixError::NumericalError);
        }

        let sum: f64 = data.iter().sum();

        if !sum.is_finite() {
            return Err(MatrixError::NumericalError);
        }

        Ok(sum)
    }
}
