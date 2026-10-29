//! Card / bitboard primitives, RNG and weighted-range sampling.
//!
//! Card id `c` in 0..52: rank = c >> 2 (0 = deuce .. 12 = ace), suit = c & 3.
//! Two masks are used deliberately:
//!   * **bitboard** (`bit(c)`): bit `suit*16 + rank`. Each suit is a 13-bit rank lane, so the
//!     evaluator extracts suits with one shift+mask and gets the rank union with three ORs.
//!   * **id set** (`id_bit(c)`): bit `c`. Used for dead-card / conflict tests (one AND).

pub type Card = u8;

#[inline(always)]
pub const fn bit(c: Card) -> u64 {
    1u64 << (((c & 3) as u32) * 16 + (c >> 2) as u32)
}

#[inline(always)]
pub const fn id_bit(c: Card) -> u64 {
    1u64 << c
}

#[inline]
pub fn mask_of(cards: &[Card]) -> u64 {
    cards.iter().fold(0, |m, &c| m | bit(c))
}

#[inline]
pub fn ids_of(cards: &[Card]) -> u64 {
    cards.iter().fold(0, |m, &c| m | id_bit(c))
}

/// splitmix64 finalizer. Identical constants to the Python reference (`_mix`).
#[inline(always)]
pub fn mix(x: u64) -> u64 {
    let mut z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// xoshiro256++: 4x u64 state, ~1 ns/draw, no allocation, `Send` -> one per worker thread.
pub struct Rng([u64; 4]);

impl Rng {
    pub fn new(seed: u64) -> Self {
        let a = mix(seed);
        let b = mix(a);
        let c = mix(b);
        let d = mix(c);
        Rng([a, b, c, d | 1])
    }

    #[inline(always)]
    pub fn next_u64(&mut self) -> u64 {
        let s = &mut self.0;
        let r = s[0].wrapping_add(s[3]).rotate_left(23).wrapping_add(s[0]);
        let t = s[1] << 17;
        s[2] ^= s[0];
        s[3] ^= s[1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        r
    }

    /// Uniform in [0, n) via multiply-shift (Lemire); bias < 2^-32, irrelevant here.
    #[inline(always)]
    pub fn below(&mut self, n: u32) -> u32 {
        (((self.next_u64() >> 32) * n as u64) >> 32) as u32
    }

    #[inline(always)]
    pub fn unit(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
    }

    /// Deal one card not in `dead` (id set) and add it to `dead`.
    #[inline(always)]
    pub fn deal(&mut self, dead: &mut u64) -> Card {
        loop {
            let c = self.below(52) as Card;
            if *dead & id_bit(c) == 0 {
                *dead |= id_bit(c);
                return c;
            }
        }
    }
}

/// Weighted hole-card range with a prefix-sum table for O(log n) sampling.
#[derive(Clone)]
pub struct WeightedRange {
    pub combos: Vec<(Card, Card)>,
    pub weights: Vec<f64>,
    cum: Vec<f64>,
    total: f64,
}

impl WeightedRange {
    /// Normalises combos to (lo, hi) and drops zero-weight / board-conflicting entries.
    pub fn new(raw: &[(Card, Card, f64)], dead_ids: u64) -> Self {
        let mut combos = Vec::with_capacity(raw.len());
        let mut weights = Vec::with_capacity(raw.len());
        for &(a, b, w) in raw {
            if w <= 0.0 || a == b || a >= 52 || b >= 52 {
                continue;
            }
            if (id_bit(a) | id_bit(b)) & dead_ids != 0 {
                continue;
            }
            combos.push((a.min(b), a.max(b)));
            weights.push(w);
        }
        let mut r = WeightedRange { combos, weights, cum: Vec::new(), total: 0.0 };
        r.rebuild();
        r
    }

    pub fn push(&mut self, a: Card, b: Card, w: f64) {
        self.combos.push((a.min(b), a.max(b)));
        self.weights.push(w);
        self.rebuild();
    }

    fn rebuild(&mut self) {
        let mut t = 0.0;
        self.cum = self.weights.iter().map(|w| { t += w; t }).collect();
        self.total = t;
    }

    pub fn is_empty(&self) -> bool {
        self.combos.is_empty()
    }

    pub fn total(&self) -> f64 {
        self.total
    }

    /// Rejection-sample a combo disjoint from `dead` (id set). `None` after 64 misses.
    #[inline]
    pub fn sample(&self, rng: &mut Rng, dead: u64) -> Option<(Card, Card)> {
        if self.combos.is_empty() {
            return None;
        }
        for _ in 0..64 {
            let x = rng.unit() * self.total;
            let i = self.cum.partition_point(|&c| c < x).min(self.combos.len() - 1);
            let (a, b) = self.combos[i];
            if (id_bit(a) | id_bit(b)) & dead == 0 {
                return Some((a, b));
            }
        }
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lanes() {
        // Ace of spades: rank 12, suit 3 -> bit 3*16+12 = 60.
        assert_eq!(bit(12 * 4 + 3), 1 << 60);
        assert_eq!(mask_of(&[0, 1, 2, 3]), 1 | 1 << 16 | 1 << 32 | 1 << 48);
    }

    #[test]
    fn rng_below_in_range() {
        let mut r = Rng::new(1);
        for _ in 0..10_000 {
            assert!(r.below(52) < 52);
        }
    }
}
