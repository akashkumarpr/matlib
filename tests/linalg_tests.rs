mod common;
use common::*;
use matlib::{LU, Matrix, MatrixError, Vector};

#[test]
fn lu_reconstructs_permuted_matrix() {
    let a = Matrix::randn(6, 6, 21).unwrap();
    let lu = LU::decompose(&a).unwrap();
    let lu_prod = lu.l.matmul(&lu.u).unwrap();
    let pa = Matrix::from_fn(6, 6, |i, j| a.get(lu.permutation[i], j).unwrap()).unwrap();
    assert_matrix_close(&lu_prod, &pa, 1e-10);
}

#[test]
fn determinant_known_values() {
    assert_close(
        m(2, 2, &[1.0, 2.0, 3.0, 4.0]).determinant().unwrap(),
        -2.0,
        1e-12,
    );
    assert_close(
        Matrix::identity(4).unwrap().determinant().unwrap(),
        1.0,
        1e-12,
    );
    assert_close(
        m(3, 3, &[2.0, 0.0, 0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 4.0])
            .determinant()
            .unwrap(),
        24.0,
        1e-12,
    );
}

#[test]
fn determinant_sign_tracks_row_swaps() {
    let a = m(2, 2, &[0.0, 1.0, 1.0, 0.0]);
    assert_close(a.determinant().unwrap(), -1.0, 1e-12);
}

#[test]
fn inverse_times_matrix_is_identity() {
    let a = Matrix::randn(5, 5, 8).unwrap();
    let inv = a.inverse().unwrap();
    assert_matrix_close(
        &a.matmul(&inv).unwrap(),
        &Matrix::identity(5).unwrap(),
        1e-9,
    );
}

#[test]
fn exactly_singular_matrix_is_rejected() {
    let a = m(2, 2, &[1.0, 2.0, 2.0, 4.0]);
    assert_eq!(a.inverse(), Err(MatrixError::SingularMatrix));
    assert_eq!(a.determinant(), Err(MatrixError::SingularMatrix));
}

#[test]
fn numerically_singular_matrix_is_rejected() {
    // Rows are dependent up to rounding error: 0.1 + 0.2 != 0.3 exactly.
    let a = m(3, 3, &[0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]);
    assert_eq!(a.inverse(), Err(MatrixError::SingularMatrix));
}

#[test]
fn non_square_is_rejected() {
    let a = Matrix::zeros(2, 3).unwrap();
    assert!(matches!(a.inverse(), Err(MatrixError::NotSquare { .. })));
    assert!(matches!(
        a.determinant(),
        Err(MatrixError::NotSquare { .. })
    ));
}

#[test]
fn solve_known_system() {
    let a = m(2, 2, &[2.0, 1.0, 1.0, 3.0]);
    let x = a.solve(&Vector::from_vec(vec![3.0, 5.0])).unwrap();
    assert_close(x.get(0).unwrap(), 0.8, 1e-12);
    assert_close(x.get(1).unwrap(), 1.4, 1e-12);
}

#[test]
fn solve_requires_pivoting() {
    let a = m(2, 2, &[0.0, 1.0, 1.0, 0.0]);
    let x = a.solve(&Vector::from_vec(vec![2.0, 3.0])).unwrap();
    assert_close(x.get(0).unwrap(), 3.0, 1e-12);
    assert_close(x.get(1).unwrap(), 2.0, 1e-12);
}

#[test]
fn solve_residual_is_small() {
    let a = Matrix::randn(30, 30, 99).unwrap();
    let b = Vector::from_vec(Matrix::randn(30, 1, 100).unwrap().as_slice().to_vec());
    let x = a.solve(&b).unwrap();
    let ax = a.matmul(&x.to_column_matrix().unwrap()).unwrap();
    for (p, q) in ax.as_slice().iter().zip(b.as_slice()) {
        assert_close(*p, *q, 1e-8);
    }
}

#[test]
fn solve_rejects_wrong_rhs_length() {
    let a = Matrix::identity(3).unwrap();
    assert!(a.solve(&Vector::from_vec(vec![1.0, 2.0])).is_err());
}

#[test]
fn hilbert_matrix_solution_is_reasonable() {
    // Ill-conditioned (cond ~ 1e7 for n = 6) but still solvable.
    let n = 6;
    let h = Matrix::from_fn(n, n, |i, j| 1.0 / (i + j + 1) as f64).unwrap();
    let ones = Vector::ones(n);
    let b = Vector::from_vec(
        h.matmul(&ones.to_column_matrix().unwrap())
            .unwrap()
            .as_slice()
            .to_vec(),
    );
    let x = h.solve(&b).unwrap();
    for v in x.as_slice() {
        assert_close(*v, 1.0, 1e-6);
    }
}

#[test]
fn overflowing_values_are_reported_not_returned() {
    let a = m(2, 2, &[1e308, 1e308, 1e308, -1e308]);
    let det = a.determinant();
    assert!(det.is_err());
}

#[test]
fn non_finite_input_is_rejected() {
    let a = m(2, 2, &[1.0, f64::INFINITY, 0.0, 1.0]);
    assert!(a.inverse().is_err());
}
