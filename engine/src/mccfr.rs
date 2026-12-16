//! External-sampling MCCFR with regret-matching+ and linear strategy averaging, run on a
//! heads-up postflop subgame rooted at the hero's *current* decision (real-time re-solve).
//!
//! Abstraction
//!  * Information: root street -> EHS of each combo vs the opposing range, mapped to an
//!    equal-mass percentile bucket within its own range (ties share a bucket). Later streets
//!    -> hand strength vs a fixed 24-combo probe of the opposing range (imperfect recall).
//!  * Action: {fold, check/call, f*pot for f in bet_fracs, all-in}, raises capped per street.
//!
//! Memory: infosets live in an arena `Vec<Node>` (68 B each, no per-node heap) indexed by a
//! `HashMap<u64, u32>` with an identity hasher (keys are already splitmix-mixed). Each worker
//! thread owns its table: zero locking, zero false sharing. Average strategies are summed
//! across threads at the end (an ensemble of independent MCCFR runs).
//!
//! This file is a line-by-line port of `python/nlhe_bot/_core_py.py::mccfr_solve`; the Python
//! version is the executable spec and the two must stay in lockstep.

use crate::clock::Stopwatch;
use crate::cards::{bit, id_bit, ids_of, mask_of, mix, Card, Rng, WeightedRange};
use crate::equity::equity_kernel;
use crate::eval::evaluate;
use rayon::prelude::*;
use std::collections::HashMap;
use std::hash::{BuildHasherDefault, Hasher};

pub const FOLD: u8 = 0;
pub const CALL: u8 = 1;
pub const BET: u8 = 2;
pub const ALLIN: u8 = 3;
pub const MAX_A: usize = 8; // fold + call + <=5 sizes + all-in
const EPS: f64 = 1e-9;
const PROBE: usize = 24;

#[derive(Clone, Copy, Debug, Default)]
pub struct Action {
    pub kind: u8,
    pub amount: f64,
}

#[derive(Clone, Copy)]
struct State {
    street_len: u8, // 3 flop, 4 turn, 5 river
    pot: f64,
    behind: [f64; 2],
    sb: [f64; 2], // committed on the current street
    to_act: u8,
    raises: u8,
    acted: u8,
    min_inc: f64,
    key: u64, // rolling hash of the public action history
}

#[derive(Clone, Copy)]
struct Node {
    n: u8,
    regret: [f32; MAX_A],
    strat: [f32; MAX_A],
}

#[derive(Default)]
struct IdHasher(u64);
impl Hasher for IdHasher {
    #[inline(always)]
    fn finish(&self) -> u64 {
        self.0
    }
    #[inline(always)]
    fn write(&mut self, _: &[u8]) {
        unreachable!("IdHasher only hashes u64")
    }
    #[inline(always)]
    fn write_u64(&mut self, x: u64) {
        self.0 = x;
    }
}

struct Table {
    index: HashMap<u64, u32, BuildHasherDefault<IdHasher>>,
    nodes: Vec<Node>,
}

impl Table {
    fn with_capacity(n: usize) -> Self {
        Table {
            index: HashMap::with_capacity_and_hasher(n, Default::default()),
            nodes: Vec::with_capacity(n),
        }
    }

    #[inline]
    fn get(&mut self, key: u64, n: usize) -> usize {
        let fresh = Node { n: n as u8, regret: [0.0; MAX_A], strat: [0.0; MAX_A] };
        match self.index.get(&key) {
            Some(&i) => {
                let i = i as usize;
                if self.nodes[i].n as usize != n {
                    self.nodes[i] = fresh; // 64-bit key collision: reset, as the Python spec does
                }
                i
            }
            None => {
                let i = self.nodes.len();
                self.nodes.push(fresh);
                self.index.insert(key, i as u32);
                i
            }
        }
    }
}

#[inline(always)]
fn regret_match(r: &[f32], out: &mut [f64]) {
    let s: f64 = r.iter().map(|&x| x.max(0.0) as f64).sum();
    if s <= 0.0 {
        let u = 1.0 / r.len() as f64;
        out.iter_mut().for_each(|o| *o = u);
    } else {
        for (o, &x) in out.iter_mut().zip(r) {
            *o = x.max(0.0) as f64 / s;
        }
    }
}

pub struct SubgameSpec {
    pub board: Vec<Card>,
    pub hero_hand: (Card, Card),
    pub hero_seat: u8,
    pub ranges: [Vec<(Card, Card, f64)>; 2],
    pub pot: f64,
    pub stacks: [f64; 2],
    pub street_bets: [f64; 2],
    pub bb: f64,
    pub bet_fracs: Vec<f64>,
    pub max_raises: u8,
    pub iterations: u32,
    pub n_buckets: u32,
    pub root_samples: u32,
    pub icm_curves: Option<[Vec<f64>; 2]>,
    pub threads: usize,
    pub seed: u64,
    /// Wall-clock deadline in seconds (0 = none). Iteration cost varies ~10x between spots
    /// (tree size), so the solver is anytime: workers check the clock every 256 iterations
    /// and `iterations` becomes an upper bound. The average strategy is valid at any stop.
    pub time_limit: f64,
}

struct Game {
    bb: f64,
    fracs: Vec<f64>,
    max_raises: u8,
    root_behind: [f64; 2],
    total: f64,
    curves: Option<[Vec<f64>; 2]>,
    root: State,
}

impl Game {
    fn new(s: &SubgameSpec) -> Self {
        let to_call = (s.street_bets[0] - s.street_bets[1]).abs();
        let to_call = if to_call < EPS { 0.0 } else { to_call };
        let acted = if to_call > 0.0 || s.hero_seat == 1 { 1 } else { 0 };
        Game {
            bb: s.bb,
            fracs: s.bet_fracs.clone(),
            max_raises: s.max_raises,
            root_behind: s.stacks,
            total: s.stacks[0] + s.stacks[1] + s.pot,
            curves: s.icm_curves.clone(),
            root: State {
                street_len: s.board.len() as u8,
                pot: s.pot,
                behind: s.stacks,
                sb: s.street_bets,
                to_act: s.hero_seat,
                raises: (to_call > 0.0) as u8,
                acted,
                min_inc: s.bb.max(to_call),
                key: 0,
            },
        }
    }

    fn legal(&self, st: &State, out: &mut [Action; MAX_A]) -> usize {
        let p = st.to_act as usize;
        let (me_b, op_b) = (st.behind[p], st.behind[1 - p]);
        let mut to_call = st.sb[1 - p] - st.sb[p];
        if to_call < EPS {
            to_call = 0.0;
        }
        let mut n = 0;
        if to_call > 0.0 {
            out[n] = Action { kind: FOLD, amount: 0.0 };
            n += 1;
        }
        out[n] = Action { kind: CALL, amount: to_call.min(me_b) };
        n += 1;
        if me_b > to_call && op_b > 0.0 && st.raises < self.max_raises {
            let first = n;
            for &f in &self.fracs {
                let mut put =
                    if to_call == 0.0 { f * st.pot } else { to_call + f * (st.pot + to_call) };
                put = put.max(to_call + st.min_inc);
                if put >= me_b * 0.98 {
                    continue; // within 2% of a shove: the all-in node covers it
                }
                let r = (put * 100.0).round();
                if out[first..n].iter().any(|a| (a.amount * 100.0).round() == r) {
                    continue;
                }
                out[n] = Action { kind: BET, amount: put };
                n += 1;
            }
            out[n] = Action { kind: ALLIN, amount: me_b };
            n += 1;
        }
        n
    }

    /// Terminal utility for player i, given player 0's final stack.
    #[inline]
    fn utility(&self, final0: f64, i: usize) -> f64 {
        match &self.curves {
            None => (if i == 0 { final0 } else { self.total - final0 }) - self.root_behind[i],
            Some(c) => {
                let curve = &c[i];
                let g = curve.len() - 1;
                let x = if self.total > 0.0 { final0 / self.total * g as f64 } else { 0.0 };
                let k = (x as usize).min(g - 1);
                let fr = x - k as f64;
                curve[k] * (1.0 - fr) + curve[k + 1] * fr
            }
        }
    }
}

/// Root-street buckets: EHS vs opposing range -> equal-mass percentile, ties grouped.
fn root_buckets(own: &WeightedRange, opp: &WeightedRange, board: &[Card], samples: u32,
                seed: u64, n_buckets: u32) -> Vec<u32> {
    let opp_slice = std::slice::from_ref(opp);
    let ehs: Vec<f64> = own
        .combos
        .par_iter()
        .enumerate()
        .map(|(i, &h)| {
            let mut rng = Rng::new(seed ^ mix(i as u64 + 101));
            let (w, n) = equity_kernel(h, board, opp_slice, samples, &mut rng);
            if n == 0 { 0.5 } else { w / n as f64 }
        })
        .collect();
    let mut order: Vec<usize> = (0..ehs.len()).collect();
    order.sort_by(|&a, &b| ehs[a].partial_cmp(&ehs[b]).unwrap());
    let total = own.total();
    let mut out = vec![0u32; ehs.len()];
    let (mut acc, mut g) = (0.0, 0);
    while g < order.len() {
        let mut e = g;
        let mut mass = 0.0;
        while e < order.len() && ehs[order[e]] - ehs[order[g]] < 1e-9 {
            mass += own.weights[order[e]];
            e += 1;
        }
        let b = (((acc + mass * 0.5) / total * n_buckets as f64) as u32).min(n_buckets - 1);
        for &j in &order[g..e] {
            out[j] = b;
        }
        acc += mass;
        g = e;
    }
    out
}

struct Walker<'a> {
    game: &'a Game,
    table: &'a mut Table,
    rng: &'a mut Rng,
    v: [u32; 2],            // showdown strengths for this iteration's deal
    buckets: [[u32; 3]; 2], // [player][street - flop]
    traverser: usize,
    t: f32,
}

impl Walker<'_> {
    #[inline(always)]
    fn node_key(&self, p: usize, st: &State) -> u64 {
        mix(st.key
            ^ ((self.buckets[p][st.street_len as usize - 3] as u64) << 8)
            ^ ((p as u64) << 4)
            ^ st.street_len as u64)
    }

    fn rec(&mut self, st: &State) -> f64 {
        let mut acts = [Action::default(); MAX_A];
        let n = self.game.legal(st, &mut acts);
        let p = st.to_act as usize;
        let idx = self.table.get(self.node_key(p, st), n);
        let mut sigma = [0.0f64; MAX_A];
        regret_match(&self.table.nodes[idx].regret[..n], &mut sigma[..n]);

        if p == self.traverser {
            let mut vals = [0.0f64; MAX_A];
            let mut ev = 0.0;
            for a in 0..n {
                vals[a] = self.child(st, acts[a], a);
                ev += sigma[a] * vals[a];
            }
            // Re-borrow after recursion: the arena may have reallocated.
            let node = &mut self.table.nodes[idx];
            for a in 0..n {
                node.regret[a] = (node.regret[a] + (vals[a] - ev) as f32).max(0.0); // RM+
            }
            ev
        } else {
            let node = &mut self.table.nodes[idx];
            for a in 0..n {
                node.strat[a] += self.t * sigma[a] as f32; // linear averaging
            }
            let mut x = self.rng.unit();
            let mut a = 0;
            while a < n - 1 && x > sigma[a] {
                x -= sigma[a];
                a += 1;
            }
            self.child(st, acts[a], a)
        }
    }

    fn showdown(&self, pot: f64, b0: f64) -> f64 {
        let f0 = match self.v[0].cmp(&self.v[1]) {
            std::cmp::Ordering::Greater => b0 + pot,
            std::cmp::Ordering::Less => b0,
            std::cmp::Ordering::Equal => b0 + pot * 0.5,
        };
        self.game.utility(f0, self.traverser)
    }

    fn child(&mut self, st: &State, a: Action, idx: usize) -> f64 {
        let p = st.to_act as usize;
        let nkey = mix(st.key.wrapping_mul(31).wrapping_add(idx as u64 + 1));
        if a.kind == FOLD {
            let f0 = if p == 0 { st.behind[0] } else { st.behind[0] + st.pot };
            return self.game.utility(f0, self.traverser);
        }
        let mut s = *st;
        let to_call = s.sb[1 - p] - s.sb[p];
        s.behind[p] -= a.amount;
        s.sb[p] += a.amount;
        s.pot += a.amount;
        s.key = nkey;
        if a.kind == CALL {
            if to_call > a.amount + EPS {
                // short all-in call: return the uncalled part of the bet
                let refund = to_call - a.amount;
                s.behind[1 - p] += refund;
                s.sb[1 - p] -= refund;
                s.pot -= refund;
            }
            let closes = to_call > EPS || st.acted >= 1;
            if !closes {
                s.to_act = 1 - st.to_act;
                s.acted += 1;
                return self.rec(&s);
            }
            if s.behind[0] <= EPS || s.behind[1] <= EPS || s.street_len == 5 {
                return self.showdown(s.pot, s.behind[0]);
            }
            s.street_len += 1;
            s.sb = [0.0; 2];
            s.to_act = 0;
            s.raises = 0;
            s.acted = 0;
            s.min_inc = self.game.bb;
            s.key = mix(nkey ^ 0xA5A5);
            return self.rec(&s);
        }
        let inc = s.sb[p] - s.sb[1 - p];
        s.to_act = 1 - st.to_act;
        s.raises += 1;
        s.acted += 1;
        s.min_inc = s.min_inc.max(inc);
        self.rec(&s)
    }
}

/// Later-street bucket: hand strength vs the fixed opponent probe on the first `len` cards.
fn probe_bucket(hand: (Card, Card), run: &[Card; 5], len: usize, probe: &[(Card, Card)],
                n_buckets: u32) -> u32 {
    let bm = mask_of(&run[..len]);
    let dead = ids_of(&run[..len]) | id_bit(hand.0) | id_bit(hand.1);
    let hv = evaluate(bm | bit(hand.0) | bit(hand.1));
    let (mut score, mut n) = (0u32, 0u32);
    for &(a, b) in probe {
        if (id_bit(a) | id_bit(b)) & dead != 0 {
            continue;
        }
        let v = evaluate(bm | bit(a) | bit(b));
        score += if hv > v { 2 } else if hv == v { 1 } else { 0 };
        n += 2;
    }
    let hs = if n == 0 { 0.5 } else { score as f64 / n as f64 };
    ((hs * n_buckets as f64) as u32).min(n_buckets - 1)
}

pub struct SolveResult {
    pub actions: Vec<Action>,
    pub probs: Vec<f64>,
    pub nodes: usize,
}

pub fn solve(spec: &SubgameSpec) -> SolveResult {
    let start = Stopwatch::start(); // includes root bucketing in the budget
    assert!(spec.bet_fracs.len() <= MAX_A - 3, "too many bet sizes");
    assert!((3..=5).contains(&spec.board.len()), "postflop only");
    let game = Game::new(spec);
    let board_dead = ids_of(&spec.board);
    let hero = (spec.hero_hand.0.min(spec.hero_hand.1), spec.hero_hand.0.max(spec.hero_hand.1));
    let mut ranges = [
        WeightedRange::new(&spec.ranges[0], board_dead),
        WeightedRange::new(&spec.ranges[1], board_dead),
    ];
    let hs = spec.hero_seat as usize;
    if !ranges[hs].combos.contains(&hero) {
        ranges[hs].push(hero.0, hero.1, 1e-3);
    }
    if ranges[0].is_empty() || ranges[1].is_empty() {
        let mut acts = [Action::default(); MAX_A];
        let n = game.legal(&game.root, &mut acts);
        return SolveResult { actions: acts[..n].to_vec(), probs: vec![1.0 / n as f64; n], nodes: 0 };
    }

    let rb: [Vec<u32>; 2] = [
        root_buckets(&ranges[0], &ranges[1], &spec.board, spec.root_samples, spec.seed, spec.n_buckets),
        root_buckets(&ranges[1], &ranges[0], &spec.board, spec.root_samples, spec.seed ^ 7, spec.n_buckets),
    ];
    let root_idx: [HashMap<(Card, Card), u32>; 2] = [0, 1].map(|p| {
        ranges[p].combos.iter().copied().zip(rb[p].iter().copied()).collect()
    });

    let threads = if spec.threads == 0 { rayon::current_num_threads() } else { spec.threads };
    let per_thread = spec.iterations.div_ceil(threads as u32).max(1);
    let root_len = spec.board.len();
    let mut board5 = [0 as Card; 5];
    board5[..root_len].copy_from_slice(&spec.board);

    let mut acts = [Action::default(); MAX_A];
    let n_root = game.legal(&game.root, &mut acts);
    let hero_bucket = root_idx[hs][&hero];
    let hero_key = mix((hero_bucket as u64) << 8 ^ (hs as u64) << 4 ^ root_len as u64);

    let (sums, nodes) = (0..threads)
        .into_par_iter()
        .map(|tid| {
            let mut rng = Rng::new(spec.seed ^ mix(0xC0FFEE + tid as u64));
            let mut table = Table::with_capacity(1 << 14);
            let probe: [Vec<(Card, Card)>; 2] = [0, 1].map(|p| {
                (0..PROBE).filter_map(|_| ranges[1 - p].sample(&mut rng, board_dead)).collect()
            });
            for it in 1..=per_thread {
                if it & 255 == 0 && spec.time_limit > 0.0
                    && start.secs() > spec.time_limit
                {
                    break;
                }
                let Some(h0) = ranges[0].sample(&mut rng, board_dead) else { continue };
                let mut dead = board_dead | id_bit(h0.0) | id_bit(h0.1);
                let Some(h1) = ranges[1].sample(&mut rng, dead) else { continue };
                dead |= id_bit(h1.0) | id_bit(h1.1);
                let mut run = board5;
                for c in run.iter_mut().skip(root_len) {
                    *c = rng.deal(&mut dead);
                }
                let hands = [h0, h1];
                let mut buckets = [[0u32; 3]; 2];
                for p in 0..2 {
                    for (si, len) in (3..=5).enumerate() {
                        buckets[p][si] = if len < root_len {
                            0
                        } else if len == root_len {
                            root_idx[p][&hands[p]]
                        } else {
                            probe_bucket(hands[p], &run, len, &probe[p], spec.n_buckets)
                        };
                    }
                }
                let rm = mask_of(&run);
                let v = [
                    evaluate(rm | bit(h0.0) | bit(h0.1)),
                    evaluate(rm | bit(h1.0) | bit(h1.1)),
                ];
                let mut w = Walker {
                    game: &game,
                    table: &mut table,
                    rng: &mut rng,
                    v,
                    buckets,
                    traverser: (it & 1) as usize,
                    t: it as f32,
                };
                w.rec(&game.root);
            }
            let mut s = [0.0f64; MAX_A];
            if let Some(&i) = table.index.get(&hero_key) {
                let node = &table.nodes[i as usize];
                if node.n as usize == n_root {
                    for a in 0..n_root {
                        s[a] = node.strat[a] as f64;
                    }
                }
            }
            (s, table.nodes.len())
        })
        .reduce(
            || ([0.0; MAX_A], 0),
            |a, b| {
                let mut s = a.0;
                for k in 0..MAX_A {
                    s[k] += b.0[k];
                }
                (s, a.1.max(b.1))
            },
        );

    let tot: f64 = sums[..n_root].iter().sum();
    let probs = if tot > 0.0 {
        sums[..n_root].iter().map(|x| x / tot).collect()
    } else {
        vec![1.0 / n_root as f64; n_root]
    };
    SolveResult { actions: acts[..n_root].to_vec(), probs, nodes }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c(s: &str) -> Card {
        ("23456789TJQKA".find(&s[..1]).unwrap() * 4 + "cdhs".find(&s[1..2]).unwrap()) as Card
    }
    fn hand(s: &str) -> (Card, Card, f64) {
        (c(&s[..2]), c(&s[2..]), 1.0)
    }

    #[test]
    fn river_polarisation() {
        let board: Vec<Card> = ["Ks", "8d", "4c", "2h", "3s"].iter().map(|s| c(s)).collect();
        let hero_r: Vec<_> = ["KhKd", "8h8s", "4h4d", "Jc9c", "Tc9d", "Jd7d", "Th6h"]
            .iter().map(|s| hand(s)).collect();
        let vill_r: Vec<_> = ["Ac8c", "Ad8h", "9h8c", "Qs8s", "Jh8d", "Ah4s"]
            .iter().map(|s| hand(s)).collect();
        let mk = |h: &str| SubgameSpec {
            board: board.clone(),
            hero_hand: (c(&h[..2]), c(&h[2..])),
            hero_seat: 1,
            ranges: [vill_r.clone(), hero_r.clone()],
            pot: 10.0,
            stacks: [50.0, 50.0],
            street_bets: [0.0, 0.0],
            bb: 1.0,
            bet_fracs: vec![0.33, 0.66, 1.0],
            max_raises: 3,
            iterations: 200_000,
            n_buckets: 4,
            root_samples: 64,
            icm_curves: None,
            threads: 0,
            seed: 11,
            time_limit: 0.0,
        };
        let bet = |r: &SolveResult| -> f64 {
            r.actions.iter().zip(&r.probs).filter(|(a, _)| a.kind >= BET).map(|(_, p)| p).sum()
        };
        let nut = solve(&mk("KhKd"));
        let air = solve(&mk("Jc9c"));
        assert!(bet(&nut) > 0.85, "nut bet {:?}", nut.probs);
        assert!(bet(&air) > 0.2 && bet(&air) < 0.8, "air bet {:?}", air.probs);
    }
}
