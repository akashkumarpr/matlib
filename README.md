# matlib

A dependency-free, MATLAB-inspired numerical linear algebra library for Rust.
Every fallible operation returns `Result<_, MatrixError>`; the crate contains
no `unsafe` code and does not panic on bad input.

```rust
use matlib::{Matrix, Vector};

let a = Matrix::from_vec(2, 2, vec![2.0, 1.0, 1.0, 3.0])?;
let b = Vector::from_vec(vec![3.0, 5.0]);
let x = a.solve(&b)?;               // LU with partial pivoting
let (q, r) = a.qr()?;               // Householder QR
let svd = a.svd()?;                 // singular values in svd.s
let rank = a.rank()?;
```

## Features

| Area | API |
|------|-----|
| Construction | `zeros`, `ones`, `full`, `eye`, `diagonal`, `from_rows`, `from_fn`, `rand`, `randn` |
| Arithmetic | `try_add`, `try_sub`, `matmul` (parallel for large sizes), `scale`, `transpose` |
| Element-wise | `elem_mul`, `elem_div`, `elem_pow`, `map`, `sqrt`, `exp`, `ln`, `sin`, `cos` |
| Broadcasting | `broadcast_add/sub/mul/div`, `col_sums`, `row_sums`, `col_means` |
| Slicing | `row`, `column`, `slice(rows, cols)` |
| Linear systems | `LU`, `determinant`, `inverse`, `solve` |
| Orthogonal | `qr`, `qr_reduced`, `least_squares` |
| Spectral | `symmetric_eigen`, `svd`, `rank`, `condition_number`, `pinv`, `least_squares_svd` |
| Statistics | `mean`, `median`, `variance`, `std_dev`, `covariance`, `correlation`, `covariance_matrix` |
| Polynomials | `polyval`, `polyfit`, `polyadd`, `polymul`, `polyder`, `polyint`, `roots` |

## Numerical behaviour

* Singularity is detected with a scale-aware tolerance (`eps * n * max|a_ij|`),
  so nearly singular matrices return `MatrixError::SingularMatrix` instead of garbage.
* `least_squares` detects rank deficiency; use `least_squares_svd` for a
  minimum-norm solution of rank-deficient or underdetermined systems.
* Non-finite input and overflowing results are reported as `MatrixError::NumericalError`.
* Indexing is zero-based; matrices are stored row-major.

## Known limits

* `symmetric_eigen` uses the classical Jacobi method: accurate, but O(n^4)-ish; fine up to a few hundred rows.
* Only symmetric eigenproblems are supported (no general/complex eigenvalues).
* Dense `f64` only.

## Examples and benchmarks

```
cargo run --example linear_regression
cargo run --example svd_and_pca
cargo run --release --example bench
```

## License

MIT
