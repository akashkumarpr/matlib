mod common;
use common::*;
use matlib::{Matrix, MatrixError};

#[test]
fn eigen_of_diagonal_matrix_is_sorted_descending() {
    let a = Matrix::diagonal(&[1.0, 5.0, 3.0]).unwrap();
    let (values, _) = a.symmetric_eigen(1e-12, 1000).unwrap();
    assert_eq!(values.len(), 3);
    assert_close(values[0], 5.0, 1e-12);
    assert_close(values[1], 3.0, 1e-12);
    assert_close(values[2], 1.0, 1e-12);
}

#[test]
fn eigen_2x2_known_values() {
    let a = m(2, 2, &[2.0, 1.0, 1.0, 2.0]);
    let (values, _) = a.symmetric_eigen(1e-12, 1000).unwrap();
    assert_close(values[0], 3.0, 1e-10);
    assert_close(values[1], 1.0, 1e-10);
}

#[test]
fn eigen_satisfies_a_v_equals_lambda_v() {
    let b = Matrix::randn(6, 6, 31).unwrap();
    let a = b.try_add(&b.transpose()).unwrap(); // symmetric
    let (values, v) = a.symmetric_eigen(1e-12, 10_000).unwrap();
    for (k, &lambda) in values.iter().enumerate() {
        let col = v.slice(0..6, k..k + 1).unwrap();
        let av = a.matmul(&col).unwrap();
        let lv = col.scale(lambda);
        assert_matrix_close(&av, &lv, 1e-8);
    }
}

#[test]
fn eigenvectors_are_orthonormal() {
    let b = Matrix::randn(5, 5, 41).unwrap();
    let a = b.try_add(&b.transpose()).unwrap();
    let (_, v) = a.symmetric_eigen(1e-12, 10_000).unwrap();
    assert_matrix_close(
        &v.transpose().matmul(&v).unwrap(),
        &Matrix::identity(5).unwrap(),
        1e-9,
    );
}

#[test]
fn eigen_rejects_non_symmetric_and_non_square() {
    assert!(
        m(2, 2, &[1.0, 2.0, 3.0, 4.0])
            .symmetric_eigen(1e-12, 100)
            .is_err()
    );
    assert!(matches!(
        Matrix::zeros(2, 3).unwrap().symmetric_eigen(1e-12, 100),
        Err(MatrixError::NotSquare { .. })
    ));
}
