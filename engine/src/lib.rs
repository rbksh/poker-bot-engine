//! nlhe_core: hot-path engine for the NLHE agent.
//!
//! Layer map: this crate is the **Equity** layer (eval, equity) and the compute half of the
//! **Strategy** layer (mccfr). Everything stateful (opponent model, ICM, time control) stays in
//! Python where it is cheap and easy to iterate between 5-minute submissions.

pub mod cards;
pub mod clock;
pub mod equity;
pub mod eval;
pub mod mccfr;
#[cfg(target_arch = "wasm32")]
pub mod wasm;

#[cfg(feature = "python")]
mod py {
    use crate::cards::{mask_of, Card, WeightedRange};
    use crate::{equity, eval, mccfr};
    use pyo3::exceptions::PyValueError;
    use pyo3::prelude::*;

    type PyRange = Vec<(Card, Card, f64)>;

    fn check_cards(cards: &[Card], what: &str) -> PyResult<()> {
        let mut seen = 0u64;
        for &c in cards {
            if c >= 52 {
                return Err(PyValueError::new_err(format!("{what}: card id {c} out of range")));
            }
            if seen >> c & 1 == 1 {
                return Err(PyValueError::new_err(format!("{what}: duplicate card {c}")));
            }
            seen |= 1 << c;
        }
        Ok(())
    }

    fn pair(v: &[Card], what: &str) -> PyResult<(Card, Card)> {
        if v.len() != 2 {
            return Err(PyValueError::new_err(format!("{what}: expected 2 cards")));
        }
        check_cards(v, what)?;
        Ok((v[0], v[1]))
    }

    fn two(v: &[f64], what: &str) -> PyResult<[f64; 2]> {
        if v.len() != 2 {
            return Err(PyValueError::new_err(format!("{what}: expected 2 values")));
        }
        Ok([v[0], v[1]])
    }

    /// evaluate(cards: list[int]) -> int   (5..7 cards; higher is stronger)
    #[pyfunction]
    fn evaluate(cards: Vec<Card>) -> PyResult<u32> {
        if !(5..=7).contains(&cards.len()) {
            return Err(PyValueError::new_err("evaluate expects 5..7 cards"));
        }
        check_cards(&cards, "evaluate")?;
        Ok(eval::evaluate(mask_of(&cards)))
    }

    /// equity_vs_ranges(hero, board, ranges, samples=2000, seed=0) -> float
    ///
    /// The GIL is released for the whole Monte Carlo run, so Python threads (e.g. the
    /// Telemetry flusher or a watchdog) keep running while rayon saturates the cores.
    #[pyfunction]
    #[pyo3(signature = (hero, board, ranges, samples = 2000, seed = 0))]
    fn equity_vs_ranges(py: Python<'_>, hero: Vec<Card>, board: Vec<Card>,
                        ranges: Vec<PyRange>, samples: u32, seed: u64) -> PyResult<f64> {
        let hero = pair(&hero, "hero")?;
        check_cards(&board, "board")?;
        if board.len() > 5 || ranges.is_empty() || ranges.len() > 9 {
            return Err(PyValueError::new_err("need board <= 5 cards and 1..9 ranges"));
        }
        let dead = crate::cards::ids_of(&board) | 1u64 << hero.0 | 1u64 << hero.1;
        let rs: Vec<WeightedRange> = ranges.iter().map(|r| WeightedRange::new(r, dead)).collect();
        Ok(py.allow_threads(|| equity::equity_vs_ranges(hero, &board, &rs, samples, seed)))
    }

    /// mccfr_solve(...) -> (actions: list[(kind, amount)], probs: list[float], nodes: int)
    /// Same signature as the Python reference `_core_py.mccfr_solve`.
    #[pyfunction]
    #[pyo3(signature = (board, hero_hand, hero_seat, range0, range1, pot, stacks, street_bets,
                        bb, bet_fracs = vec![0.33, 0.66, 1.0], max_raises = 3,
                        iterations = 2000, n_buckets = 8, root_samples = 64,
                        icm_curve0 = None, icm_curve1 = None, threads = 0, seed = 1,
                        time_limit = 0.0))]
    #[allow(clippy::too_many_arguments)]
    fn mccfr_solve(py: Python<'_>, board: Vec<Card>, hero_hand: Vec<Card>, hero_seat: u8,
                   range0: PyRange, range1: PyRange, pot: f64, stacks: Vec<f64>,
                   street_bets: Vec<f64>, bb: f64, bet_fracs: Vec<f64>, max_raises: u8,
                   iterations: u32, n_buckets: u32, root_samples: u32,
                   icm_curve0: Option<Vec<f64>>, icm_curve1: Option<Vec<f64>>,
                   threads: usize, seed: u64, time_limit: f64)
                   -> PyResult<(Vec<(u8, f64)>, Vec<f64>, usize)> {
        check_cards(&board, "board")?;
        if !(3..=5).contains(&board.len()) {
            return Err(PyValueError::new_err("mccfr_solve is postflop only (3..5 board cards)"));
        }
        if hero_seat > 1 || n_buckets == 0 || bet_fracs.len() > mccfr::MAX_A - 3 {
            return Err(PyValueError::new_err("bad hero_seat / n_buckets / bet_fracs"));
        }
        let icm_curves = match (icm_curve0, icm_curve1) {
            (Some(a), Some(b)) if a.len() >= 2 && a.len() == b.len() => Some([a, b]),
            (None, None) => None,
            _ => return Err(PyValueError::new_err("icm curves: both or neither, equal len >= 2")),
        };
        let spec = mccfr::SubgameSpec {
            hero_hand: pair(&hero_hand, "hero_hand")?,
            board,
            hero_seat,
            ranges: [range0, range1],
            pot,
            stacks: two(&stacks, "stacks")?,
            street_bets: two(&street_bets, "street_bets")?,
            bb,
            bet_fracs,
            max_raises,
            iterations,
            n_buckets,
            root_samples,
            icm_curves,
            threads,
            seed,
            time_limit,
        };
        let r = py.allow_threads(|| mccfr::solve(&spec));
        Ok((r.actions.iter().map(|a| (a.kind, a.amount)).collect(), r.probs, r.nodes))
    }

    /// init_threads(n): size rayon's global pool once at agent start-up (call before any solve).
    #[pyfunction]
    fn init_threads(n: usize) -> PyResult<()> {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build_global()
            .map_err(|e| PyValueError::new_err(e.to_string()))
    }

    #[pymodule]
    fn nlhe_core(m: &Bound<'_, PyModule>) -> PyResult<()> {
        m.add("BACKEND", "rust")?;
        m.add_function(wrap_pyfunction!(evaluate, m)?)?;
        m.add_function(wrap_pyfunction!(equity_vs_ranges, m)?)?;
        m.add_function(wrap_pyfunction!(mccfr_solve, m)?)?;
        m.add_function(wrap_pyfunction!(init_threads, m)?)?;
        Ok(())
    }
}
