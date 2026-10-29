//! Table-free 5..7 card evaluator on 4x13-bit suit lanes.
//!
//! Output word (u32, higher = stronger):  `cat << 20 | r0 << 16 | r1 << 12 | r2 << 8 | r3 << 4 | r4`
//! where `cat` in 0..=8 (high card .. straight flush) and r0.. are the ranks that decide
//! the hand inside its category, most significant first. Comparing two words compares hands.
//!
//! Hot path is ~25 integer ops + up to 5 `lzcnt`: no memory traffic beyond the input,
//! so it is L1-resident in a tight MCCFR loop and needs no 100+ MB lookup table
//! (a 2+2-style table would thrash cache when 8 solver threads run concurrently).

const LANE: u64 = 0x1FFF;

pub const HIGH: u32 = 0;
pub const PAIR: u32 = 1;
pub const TWO_PAIR: u32 = 2;
pub const TRIPS: u32 = 3;
pub const STRAIGHT: u32 = 4;
pub const FLUSH: u32 = 5;
pub const FULL_HOUSE: u32 = 6;
pub const QUADS: u32 = 7;
pub const STRAIGHT_FLUSH: u32 = 8;

#[inline(always)]
fn top(m: u32) -> u32 {
    debug_assert!(m != 0);
    31 - m.leading_zeros()
}

/// Highest rank topping a 5-card straight in rank mask `m` (wheel = 3, i.e. the five), or -1.
#[inline(always)]
fn straight_top(m: u32) -> i32 {
    let w = ((m << 1) | ((m >> 12) & 1)) & 0x3FFF; // bit0 = ace-low, bit r+1 = rank r
    let s = w & (w >> 1) & (w >> 2) & (w >> 3) & (w >> 4);
    if s != 0 { top(s) as i32 + 3 } else { -1 }
}

/// Pack the `k` highest ranks of `m` into nibbles starting at bit `sh` and going down.
#[inline(always)]
fn kickers(mut m: u32, k: u32, mut sh: u32) -> u32 {
    let mut v = 0;
    for _ in 0..k {
        let b = top(m);
        v |= b << sh;
        m ^= 1 << b;
        sh = sh.wrapping_sub(4);
    }
    v
}

#[inline]
pub fn evaluate(m: u64) -> u32 {
    let s = [
        (m & LANE) as u32,
        ((m >> 16) & LANE) as u32,
        ((m >> 32) & LANE) as u32,
        ((m >> 48) & LANE) as u32,
    ];
    let ranks = s[0] | s[1] | s[2] | s[3];

    // <= 7 cards: a 5-flush leaves <= 2 other cards, so quads / full house are impossible.
    for &x in &s {
        if x.count_ones() >= 5 {
            let st = straight_top(x);
            if st >= 0 {
                return STRAIGHT_FLUSH << 20 | (st as u32) << 16;
            }
            return FLUSH << 20 | kickers(x, 5, 16);
        }
    }

    let quads = s[0] & s[1] & s[2] & s[3];
    if quads != 0 {
        let q = top(quads);
        return QUADS << 20 | q << 16 | top(ranks & !(1 << q)) << 12;
    }

    // Bit-sliced 2-bit counter per rank across the 4 lanes: b0 = ones bit, b1 = twos bit.
    let (mut b0, mut b1) = (0u32, 0u32);
    for &x in &s {
        b1 ^= b0 & x;
        b0 ^= x;
    }
    let trips = b0 & b1;
    let pairs = b1 & !b0;

    if trips != 0 {
        let t = top(trips);
        let rest = (trips & !(1 << t)) | pairs;
        if rest != 0 {
            return FULL_HOUSE << 20 | t << 16 | top(rest) << 12;
        }
    }
    let st = straight_top(ranks);
    if st >= 0 {
        return STRAIGHT << 20 | (st as u32) << 16;
    }
    if trips != 0 {
        let t = top(trips);
        return TRIPS << 20 | t << 16 | kickers(ranks & !(1 << t), 2, 12);
    }
    if pairs != 0 {
        let p1 = top(pairs);
        let rest = pairs & !(1 << p1);
        if rest != 0 {
            let p2 = top(rest);
            return TWO_PAIR << 20 | p1 << 16 | p2 << 12 | top(ranks & !(1 << p1 | 1 << p2)) << 8;
        }
        return PAIR << 20 | p1 << 16 | kickers(ranks & !(1 << p1), 3, 12);
    }
    HIGH << 20 | kickers(ranks, 5, 16)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::cards::mask_of;

    fn h(s: &str) -> Vec<u8> {
        let r = "23456789TJQKA";
        let su = "cdhs";
        s.as_bytes()
            .chunks(2)
            .map(|p| (r.find(p[0] as char).unwrap() * 4 + su.find(p[1] as char).unwrap()) as u8)
            .collect()
    }

    fn ev(s: &str) -> u32 {
        evaluate(mask_of(&h(s)))
    }

    #[test]
    fn categories_and_edges() {
        assert_eq!(ev("Ah2c3d4s5hKd9c") >> 20, STRAIGHT);
        assert!(ev("2c3d4s5h6hKd9c") > ev("Ah2c3d4s5hKd9c"));
        assert_eq!(ev("Ah2h3h4h5hKd9c") >> 20, STRAIGHT_FLUSH);
        assert_eq!(ev("AhAdAcKsKdKc2h") >> 20, FULL_HOUSE);
        assert!(ev("AhAdKsKdQcQh2c") > ev("AhAdKsKdJcJh2c"));
        assert_eq!(ev("9h8h7h2h6c5dKh") >> 20, FLUSH);
        assert_eq!(ev("AsAhAdAc2c3c4d") >> 20, QUADS);
    }

    #[test]
    fn category_frequencies() {
        let mut r = crate::cards::Rng::new(7);
        let mut cnt = [0u32; 9];
        let n = 200_000;
        for _ in 0..n {
            let mut dead = 0u64;
            let mut m = 0u64;
            for _ in 0..7 {
                m |= crate::cards::bit(r.deal(&mut dead));
            }
            cnt[(evaluate(m) >> 20) as usize] += 1;
        }
        let expect = [0.174, 0.438, 0.235, 0.0483, 0.0462, 0.0303, 0.026, 0.00168];
        for (c, p) in expect.iter().enumerate() {
            let f = cnt[c] as f64 / n as f64;
            assert!((f - p).abs() < p * 0.08 + 0.002, "cat {c}: {f} vs {p}");
        }
    }
}
