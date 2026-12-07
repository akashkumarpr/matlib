# Changelog

## 0.1.0

Initial release.

- `Matrix` / `Vector` with arithmetic, slicing, element-wise ops, broadcasting,
  constructors (`zeros`, `ones`, `full`, `eye`, `from_rows`, `from_fn`, seeded `rand`/`randn`).
- LU with partial pivoting and scale-aware singularity detection; `determinant`, `inverse`, `solve`.
- Householder QR (full and reduced), rank-aware `least_squares`.
- `symmetric_eigen` (Jacobi), eigenvalues sorted descending.
- One-sided Jacobi SVD: rank, condition number, pseudo-inverse, minimum-norm least squares.
- Descriptive statistics, covariance and correlation, `covariance_matrix`.
- Polynomials: `polyval`, `polyfit`, `polyadd`, `polymul`, `polyder`, `polyint`, `roots`.
- Multi-threaded `matmul` for large products (std threads only, zero dependencies).
