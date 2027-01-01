#![allow(clippy::needless_range_loop)]
use lau_vibe_field::*;

fn random_field(seed: &mut u64, w: usize, h: usize) -> VibeField {
    let mut f = VibeField::new(w, h, 1.0);
    for y in 0..h {
        for x in 0..w {
            *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1);
            f.deposit(x, y, (*seed >> 33) as f64 % 100.0);
        }
    }
    f
}

#[test]
fn diffusion_keeps_the_total_and_matches_pairwise_flow() {
    let mut seed = 3;
    for (w, h) in [(1, 1), (1, 5), (5, 5), (7, 3)] {
        let mut f = random_field(&mut seed, w, h);
        // Slow model: every pair of adjacent cells exchanges rate * difference.
        let mut want = f.data.clone();
        for a in 0..w * h {
            for b in 0..w * h {
                if (a % w).abs_diff(b % w) + (a / w).abs_diff(b / w) == 1 {
                    want[a] += 0.2 * (f.data[b] - f.data[a]);
                }
            }
        }
        let total: f64 = f.data.iter().sum();
        f.diffuse(0.2);
        assert!((f.total_energy - total).abs() < 1e-9, "{w}x{h}");
        for (got, want) in f.data.iter().zip(&want) {
            assert!((got - want).abs() < 1e-9, "{w}x{h}");
        }
    }
}

#[test]
fn divergence_of_a_quadratic_is_two() {
    let mut f = VibeField::new(7, 7, 1.0);
    for y in 0..7 {
        for x in 0..7 {
            f.set(x, y, (x * x) as f64);
        }
    }
    assert_eq!(f.divergence(3, 3), 2.0);
}

#[test]
fn numbers_that_are_not_finite_are_refused() {
    let mut f = VibeField::new(3, 3, 1.0);
    f.deposit(1, 1, 5.0);
    for bad in [f64::NAN, f64::INFINITY] {
        assert!(!f.deposit(1, 1, bad) && !f.withdraw(1, 1, bad));
        f.set(1, 1, bad);
    }
    assert!(f.deposit(0, 0, f64::MAX) && !f.deposit(0, 1, f64::MAX));
    assert_eq!(f.get(1, 1), 5.0);
}

#[test]
fn an_unstable_rate_changes_nothing() {
    let mut f = VibeField::new(3, 3, 1.0);
    f.deposit(1, 1, 8.0);
    for rate in [0.3, -0.1, f64::NAN] {
        f.diffuse(rate);
        assert_eq!(f.get(1, 1), 8.0, "{rate}");
    }
}

#[test]
fn upsampling_a_flat_field_stays_flat() {
    let mut f = VibeField::new(2, 2, 1.0);
    for y in 0..2 {
        for x in 0..2 {
            f.set(x, y, 4.0);
        }
    }
    let g = f.resample(5, 5);
    assert!(
        g.data.iter().all(|v| (v - 4.0).abs() < 1e-12),
        "{:?}",
        g.data
    );
}

#[test]
fn absurd_sizes_and_positions_do_not_panic() {
    let f = VibeField::new(usize::MAX, 2, 1.0);
    assert_eq!((f.width, f.height), (0, 0));
    let f = VibeField::new(3, 3, 1.0);
    assert_eq!(f.neighborhood(0, 0, usize::MAX).len(), 9);
    let _ = (
        f.interpolate(1e300, -1e300),
        f.laplacian(usize::MAX, 0),
        f.divergence(usize::MAX, usize::MAX),
    );
    let mut short = f.clone();
    short.data.truncate(2);
    assert_eq!(short.get(2, 2), 0.0);
    assert!(!short.deposit(2, 2, 1.0));
}
