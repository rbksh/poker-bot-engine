//! Parallel Monte Carlo equity (hero vs N weighted ranges).
//!
//! Work is split into fixed-size chunks with independent, deterministically-seeded RNGs, so
//! the result is reproducible for a given (seed, samples) regardless of the thread count.

use crate::cards::{bit, id_bit, ids_of, mask_of, Card, Rng, WeightedRange};
use crate::eval::evaluate;
use rayon::prelude::*;

const CHUNK: u32 = 1024;

/// Single-threaded kernel. Returns (equity_sum, valid_samples).
pub fn equity_kernel(
    hero: (Card, Card),
    board: &[Card],
    ranges: &[WeightedRange],
    samples: u32,
    rng: &mut Rng,
) -> (f64, u32) {
    let hero_m = bit(hero.0) | bit(hero.1);
    let base_dead = ids_of(board) | id_bit(hero.0) | id_bit(hero.1);
    let board_m = mask_of(board);
    let need = 5 - board.len();
    let mut win = 0.0;
    let mut n = 0u32;
    let mut opp = [0u64; 9];

    'outer: for _ in 0..samples {
        let mut dead = base_dead;
        for (k, r) in ranges.iter().enumerate() {
            match r.sample(rng, dead) {
                Some((a, b)) => {
                    dead |= id_bit(a) | id_bit(b);
                    opp[k] = bit(a) | bit(b);
                }
                None => continue 'outer,
            }
        }
        let mut bm = board_m;
        for _ in 0..need {
            bm |= bit(rng.deal(&mut dead));
        }
        let hv = evaluate(bm | hero_m);
        let (mut best, mut ties) = (0u32, 0u32);
        for &o in &opp[..ranges.len()] {
            let v = evaluate(bm | o);
            if v > best {
                best = v;
                ties = 1;
            } else if v == best {
                ties += 1;
            }
        }
        if hv > best {
            win += 1.0;
        } else if hv == best {
            win += 1.0 / (ties + 1) as f64;
        }
        n += 1;
    }
    (win, n)
}

/// Parallel equity. Releases nothing itself; the PyO3 layer wraps it in `allow_threads`.
pub fn equity_vs_ranges(
    hero: (Card, Card),
    board: &[Card],
    ranges: &[WeightedRange],
    samples: u32,
    seed: u64,
) -> f64 {
    assert!(ranges.len() <= 9, "at most 9 opponents");
    let chunks = samples.div_ceil(CHUNK);
    let (w, n) = (0..chunks)
        .into_par_iter()
        .map(|ci| {
            let mut rng = Rng::new(seed ^ crate::cards::mix(ci as u64 + 1));
            let s = CHUNK.min(samples - ci * CHUNK);
            equity_kernel(hero, board, ranges, s, &mut rng)
        })
        .reduce(|| (0.0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    if n == 0 { 0.0 } else { w / n as f64 }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn aa_vs_kk() {
        // AhAs vs KdKc = 0.81255 exactly (enumerated over all 1,712,304 boards). The familiar
        // "AA vs KK = 82%" is the suit-averaged number; with no shared suits KK flushes more.
        let aa = (12 * 4 + 2, 12 * 4 + 3);
        let kk = WeightedRange::new(&[(11 * 4 + 1, 11 * 4, 1.0)], 0);
        let e = equity_vs_ranges(aa, &[], &[kk], 200_000, 1);
        assert!((e - 0.81255).abs() < 0.004, "{e}"); // ~4.5 standard errors at 200k samples
    }
}
