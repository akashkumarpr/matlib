mod common;
use common::*;
use matlib::polynomial::*;
use matlib::{MatrixError, Vector};

#[test]
fn polyval_horner() {
    // 2x^2 + 3x + 1 at x = 2 -> 15
    assert_close(polyval(&[2.0, 3.0, 1.0], 2.0).unwrap(), 15.0, 1e-12);
    assert_close(polyval(&[5.0], 100.0).unwrap(), 5.0, 1e-12);
}

#[test]
fn add_mul_der_int() {
    assert_eq!(
        polyadd(&[1.0, 2.0, 3.0], &[4.0, 5.0]).unwrap(),
        vec![1.0, 6.0, 8.0]
    );
    assert_eq!(
        polymul(&[1.0, 1.0], &[1.0, -1.0]).unwrap(),
        vec![1.0, 0.0, -1.0]
    );
    assert_eq!(polyder(&[3.0, 2.0, 1.0]).unwrap(), vec![6.0, 2.0]);
    assert_eq!(polyder(&[7.0]).unwrap(), vec![0.0]);
    assert_eq!(polyint(&[6.0, 2.0], 1.0).unwrap(), vec![3.0, 2.0, 1.0]);
}

#[test]
fn polyfit_recovers_exact_polynomial() {
    let x = Vector::linspace(-2.0, 2.0, 9);
    let y = Vector::from_vec(
        x.as_slice()
            .iter()
            .map(|&t| 2.0 * t * t - t + 3.0)
            .collect(),
    );
    let c = polyfit(&x, &y, 2).unwrap();
    assert_close(c.get(0).unwrap(), 2.0, 1e-9);
    assert_close(c.get(1).unwrap(), -1.0, 1e-9);
    assert_close(c.get(2).unwrap(), 3.0, 1e-9);
}

#[test]
fn polyfit_line_through_noisy_points() {
    let x = Vector::from_vec(vec![0.0, 1.0, 2.0, 3.0]);
    let y = Vector::from_vec(vec![1.0, 3.1, 4.9, 7.0]);
    let c = polyfit(&x, &y, 1).unwrap();
    assert_close(c.get(0).unwrap(), 2.0, 0.1);
    assert_close(c.get(1).unwrap(), 1.0, 0.2);
}

#[test]
fn polyfit_underdetermined_falls_back_to_min_norm() {
    let x = Vector::from_vec(vec![1.0, 2.0]);
    let y = Vector::from_vec(vec![3.0, 5.0]);
    let c = polyfit(&x, &y, 3).unwrap();
    for (xi, yi) in x.as_slice().iter().zip(y.as_slice()) {
        assert_close(polyval(c.as_slice(), *xi).unwrap(), *yi, 1e-8);
    }
}

#[test]
fn polyfit_validates_input() {
    let x = Vector::from_vec(vec![1.0, 2.0]);
    let y = Vector::from_vec(vec![1.0]);
    assert!(polyfit(&x, &y, 1).is_err());
}

fn sorted_real_roots(c: &[f64]) -> Vec<f64> {
    let mut r: Vec<f64> = roots(c)
        .unwrap()
        .iter()
        .map(|z| {
            assert!(z.im.abs() < 1e-8, "unexpected imaginary part {}", z.im);
            z.re
        })
        .collect();
    r.sort_by(f64::total_cmp);
    r
}

#[test]
fn roots_real() {
    let r = sorted_real_roots(&[1.0, -6.0, 11.0, -6.0]); // (x-1)(x-2)(x-3)
    for (got, want) in r.iter().zip([1.0, 2.0, 3.0]) {
        assert_close(*got, want, 1e-8);
    }
}

#[test]
fn roots_complex_pair() {
    let r = roots(&[1.0, 0.0, 1.0]).unwrap(); // x^2 + 1
    assert_eq!(r.len(), 2);
    for z in r {
        assert_close(z.re, 0.0, 1e-9);
        assert_close(z.im.abs(), 1.0, 1e-9);
    }
}

#[test]
fn roots_with_zero_roots_and_leading_zeros() {
    let r = sorted_real_roots(&[0.0, 1.0, -3.0, 0.0]); // x^2 - 3x
    assert_close(r[0], 0.0, 1e-12);
    assert_close(r[1], 3.0, 1e-9);
}

#[test]
fn roots_rejects_bad_input() {
    assert_eq!(roots(&[]).unwrap_err(), MatrixError::EmptyInput);
    assert!(roots(&[0.0, 0.0]).is_err());
    assert!(roots(&[1.0, f64::NAN]).is_err());
}

#[test]
fn constant_polynomial_has_no_roots() {
    assert!(roots(&[4.0]).unwrap().is_empty());
}
