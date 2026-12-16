//! Browser bindings: the same three entry points as the PyO3 module, over a plain C ABI.
//!
//! Every call passes one flat `f64` buffer (card ids and seeds fit exactly), which keeps the
//! boundary to a single copy and needs no binding generator. `web/kernel.js` is the caller.
//! A range is encoded as `n, (card, card, weight) * n`. Bad input panics, which surfaces in
//! JavaScript as an exception, and the agent's failsafe then checks or folds.

use crate::cards::{ids_of, mask_of, Card, WeightedRange};
use crate::{equity, eval, mccfr};

struct Reader<'a>(std::slice::Iter<'a, f64>);

impl Reader<'_> {
    fn f(&mut self) -> f64 {
        *self.0.next().expect("input buffer too short")
    }
    fn n(&mut self) -> usize {
        self.f() as usize
    }
    fn card(&mut self) -> Card {
        let c = self.n();
        assert!(c < 52, "card id out of range");
        c as Card
    }
    fn cards(&mut self) -> Vec<Card> {
        let n = self.n();
        let v: Vec<Card> = (0..n).map(|_| self.card()).collect();
        assert_eq!(ids_of(&v).count_ones() as usize, n, "duplicate card");
        v
    }
    fn range(&mut self) -> Vec<(Card, Card, f64)> {
        (0..self.n()).map(|_| (self.card(), self.card(), self.f())).collect()
    }
    fn floats(&mut self) -> Vec<f64> {
        (0..self.n()).map(|_| self.f()).collect()
    }
}

/// Allocate `n` doubles for the caller to fill. Release with `free_f64`.
#[no_mangle]
pub extern "C" fn alloc_f64(n: usize) -> *mut f64 {
    Box::into_raw(vec![0.0f64; n].into_boxed_slice()) as *mut f64
}

/// # Safety
/// `ptr` must come from `alloc_f64(n)` with the same `n`, and not be used afterwards.
#[no_mangle]
pub unsafe extern "C" fn free_f64(ptr: *mut f64, n: usize) {
    drop(Box::from_raw(std::ptr::slice_from_raw_parts_mut(ptr, n)));
}

unsafe fn reader<'a>(ptr: *const f64, n: usize) -> Reader<'a> {
    Reader(std::slice::from_raw_parts(ptr, n).iter())
}

/// Input: `cards`. Returns the hand strength (higher is stronger).
///
/// # Safety
/// `ptr` must point to `n` readable doubles.
#[no_mangle]
pub unsafe extern "C" fn evaluate(ptr: *const f64, n: usize) -> u32 {
    let cards = reader(ptr, n).cards();
    assert!((5..=7).contains(&cards.len()), "evaluate expects 5..7 cards");
    eval::evaluate(mask_of(&cards))
}

/// Input: `samples, seed, hero cards, board cards, range count, ranges`. Returns hero equity.
///
/// # Safety
/// `ptr` must point to `n` readable doubles.
#[no_mangle]
pub unsafe extern "C" fn equity_vs_ranges(ptr: *const f64, n: usize) -> f64 {
    let mut r = reader(ptr, n);
    let (samples, seed) = (r.f() as u32, r.f() as u64);
    let (hero, board) = (r.cards(), r.cards());
    assert!(hero.len() == 2 && board.len() <= 5, "bad hero or board");
    let k = r.n();
    assert!((1..=9).contains(&k), "need 1..9 ranges");
    let dead = ids_of(&board) | ids_of(&hero);
    let ranges: Vec<WeightedRange> = (0..k).map(|_| WeightedRange::new(&r.range(), dead)).collect();
    equity::equity_vs_ranges((hero[0], hero[1]), &board, &ranges, samples, seed)
}

/// Input: see the read order below. Writes `nodes, (kind, amount, prob) * actions` to `out`
/// (at most `1 + 3 * MAX_A` doubles) and returns the number of actions.
///
/// # Safety
/// `ptr` must point to `n` readable doubles and `out` to `1 + 3 * MAX_A` writable ones.
#[no_mangle]
pub unsafe extern "C" fn mccfr_solve(ptr: *const f64, n: usize, out: *mut f64) -> usize {
    let mut r = reader(ptr, n);
    let (board, hero) = (r.cards(), r.cards());
    assert!((3..=5).contains(&board.len()) && hero.len() == 2, "bad board or hero hand");
    let hero_seat = r.n();
    assert!(hero_seat < 2, "bad hero seat");
    let pot = r.f();
    let stacks = [r.f(), r.f()];
    let street_bets = [r.f(), r.f()];
    let bb = r.f();
    let (max_raises, iterations, n_buckets, root_samples) =
        (r.f() as u8, r.f() as u32, r.f() as u32, r.f() as u32);
    assert!(n_buckets > 0, "need at least one bucket");
    let (seed, time_limit) = (r.f() as u64, r.f());
    let bet_fracs = r.floats();
    assert!(bet_fracs.len() <= mccfr::MAX_A - 3, "too many bet sizes");
    let (c0, c1) = (r.floats(), r.floats());
    let icm_curves = if c0.is_empty() {
        None
    } else {
        assert!(c0.len() >= 2 && c0.len() == c1.len(), "bad ICM curves");
        Some([c0, c1])
    };
    let ranges = [r.range(), r.range()];
    let res = mccfr::solve(&mccfr::SubgameSpec {
        board,
        hero_hand: (hero[0], hero[1]),
        hero_seat: hero_seat as u8,
        ranges,
        pot,
        stacks,
        street_bets,
        bb,
        bet_fracs,
        max_raises,
        iterations,
        n_buckets,
        root_samples,
        icm_curves,
        threads: 1,
        seed,
        time_limit,
    });
    let out = std::slice::from_raw_parts_mut(out, 1 + 3 * mccfr::MAX_A);
    out[0] = res.nodes as f64;
    for (i, (a, p)) in res.actions.iter().zip(&res.probs).enumerate() {
        out[1 + 3 * i..4 + 3 * i].copy_from_slice(&[a.kind as f64, a.amount, *p]);
    }
    res.actions.len()
}
