//! Counter-based random numbers. Each value is a pure function of a seed,
//! so results do not depend on the order of evaluation or on the thread count.

/// The SplitMix64 mixing function.
pub const fn splitmix64(x: u64) -> u64 {
    let z = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    let z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// A new seed from a parent seed and a stable index.
pub const fn derive_seed(seed: u64, index: u64) -> u64 {
    splitmix64(seed ^ splitmix64(index))
}

/// A number in `0..n` from `seed`. `n` must not be 0.
pub const fn below(seed: u64, n: u64) -> u64 {
    ((splitmix64(seed) as u128 * n as u128) >> 64) as u64
}

/// A number in `[0, 1)` from `seed`.
pub const fn unit(seed: u64) -> f64 {
    (splitmix64(seed) >> 11) as f64 / (1u64 << 53) as f64
}

/// True with probability `p`.
pub const fn chance(seed: u64, p: f64) -> bool {
    unit(seed) < p
}

/// A number from the standard normal distribution (Box-Muller method).
pub fn normal(seed: u64) -> f64 {
    let u1 = 1.0 - unit(derive_seed(seed, 0));
    let u2 = unit(derive_seed(seed, 1));
    (-2.0 * u1.ln()).sqrt() * (std::f64::consts::TAU * u2).cos()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn below_stays_in_range_and_covers_all_values() {
        let counts = (0..9000u64).fold([0u32; 9], |counts, seed| {
            let k = below(seed, 9) as usize;
            std::array::from_fn(|i| counts[i] + u32::from(i == k))
        });
        assert!(
            counts.iter().all(|&c| (800..1200).contains(&c)),
            "{counts:?}"
        );
    }
}
