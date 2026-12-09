//! Stateless counter-based RNG. A draw is a pure function of `(seed, env, stream, counter)`,
//! so results never depend on thread scheduling, batch size or the order environments are
//! stepped in.
//!
//! Suggested use: `seed` = run seed, `env` = environment index (or episode id), `stream` =
//! one id per independent consumer (e.g. player slot * K + purpose), `counter` = tick or
//! shot number.

/// splitmix64 finalizer (Steele/Lea/Flood): a bijective 64-bit mixer.
#[inline(always)]
fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

const GOLDEN: u64 = 0x9E37_79B9_7F4A_7C15;

/// 64 well-mixed bits for the key `(seed, env, stream, counter)`. Each key component is
/// absorbed through its own finalizer round, so keys differing in any one component give
/// unrelated outputs.
#[inline]
pub fn hash64(seed: u64, env: u64, stream: u64, counter: u64) -> u64 {
    let mut h = mix64(seed.wrapping_add(GOLDEN));
    h = mix64(h ^ env.wrapping_add(GOLDEN));
    h = mix64(h ^ stream.wrapping_add(GOLDEN));
    mix64(h ^ counter.wrapping_add(GOLDEN))
}

/// Uniform f32 in `[0, 1)` (24 random bits, so 1.0 is never returned).
#[inline]
pub fn uniform(seed: u64, env: u64, stream: u64, counter: u64) -> f32 {
    (hash64(seed, env, stream, counter) >> 40) as f32 * (1.0 / 16_777_216.0)
}

/// Convenience cursor over one stream: each call consumes one counter value.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct Stream {
    pub seed: u64,
    pub env: u64,
    pub stream: u64,
    pub counter: u64,
}

impl Stream {
    pub fn new(seed: u64, env: u64, stream: u64) -> Stream {
        Stream { seed, env, stream, counter: 0 }
    }
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let v = hash64(self.seed, self.env, self.stream, self.counter);
        self.counter = self.counter.wrapping_add(1);
        v
    }
    /// Uniform in `[0, 1)`.
    #[inline]
    pub fn next_f32(&mut self) -> f32 {
        (self.next_u64() >> 40) as f32 * (1.0 / 16_777_216.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const N: u64 = 200_000;

    #[test]
    fn deterministic_and_key_sensitive() {
        assert_eq!(hash64(1, 2, 3, 4), hash64(1, 2, 3, 4));
        let base = hash64(1, 2, 3, 4);
        assert_ne!(base, hash64(2, 2, 3, 4));
        assert_ne!(base, hash64(1, 3, 3, 4));
        assert_ne!(base, hash64(1, 2, 4, 4));
        assert_ne!(base, hash64(1, 2, 3, 5));
        // Swapping components must not collide (keys are not simply summed).
        assert_ne!(hash64(0, 1, 2, 3), hash64(0, 2, 1, 3));
        assert_ne!(hash64(0, 0, 1, 0), hash64(0, 0, 0, 1));
    }

    #[test]
    fn stream_matches_free_function() {
        let mut s = Stream::new(9, 8, 7);
        for c in 0..100 {
            assert_eq!(s.next_f32(), uniform(9, 8, 7, c));
        }
        assert_eq!(s.counter, 100);
    }

    #[test]
    fn range_mean_and_chi_square() {
        let mut buckets = [0u64; 16];
        let mut sum = 0.0f64;
        for c in 0..N {
            let u = uniform(12345, 3, 1, c);
            assert!((0.0..1.0).contains(&u), "out of range: {u}");
            sum += u as f64;
            buckets[(u * 16.0) as usize] += 1;
        }
        let mean = sum / N as f64;
        // Std error of the mean is sqrt(1/12/N) ~ 0.00065.
        assert!((mean - 0.5).abs() < 0.004, "mean {mean}");
        let expect = N as f64 / 16.0;
        let chi: f64 = buckets.iter().map(|&b| (b as f64 - expect).powi(2) / expect).sum();
        // 15 degrees of freedom: 99.9th percentile is 37.7.
        assert!(chi < 37.7, "chi-square {chi}, buckets {buckets:?}");
        assert_eq!(buckets.iter().sum::<u64>(), N);
    }

    fn correlation(a: impl Fn(u64) -> f32, b: impl Fn(u64) -> f32) -> f64 {
        let (mut sa, mut sb, mut sab, mut saa, mut sbb) = (0.0f64, 0.0, 0.0, 0.0, 0.0);
        for c in 0..N {
            let (x, y) = (a(c) as f64, b(c) as f64);
            sa += x;
            sb += y;
            sab += x * y;
            saa += x * x;
            sbb += y * y;
        }
        let n = N as f64;
        let cov = sab / n - sa / n * sb / n;
        cov / ((saa / n - (sa / n).powi(2)) * (sbb / n - (sb / n).powi(2))).sqrt()
    }

    #[test]
    fn streams_envs_and_lags_are_uncorrelated() {
        // Std error of a correlation of N independent pairs is ~1/sqrt(N) = 0.0022.
        let lim = 0.012;
        let r = correlation(|c| uniform(7, 0, 0, c), |c| uniform(7, 0, 1, c));
        assert!(r.abs() < lim, "adjacent streams r={r}");
        let r = correlation(|c| uniform(7, 0, 0, c), |c| uniform(7, 1, 0, c));
        assert!(r.abs() < lim, "adjacent envs r={r}");
        let r = correlation(|c| uniform(7, 0, 0, c), |c| uniform(8, 0, 0, c));
        assert!(r.abs() < lim, "adjacent seeds r={r}");
        let r = correlation(|c| uniform(7, 0, 0, c), |c| uniform(7, 0, 0, c + 1));
        assert!(r.abs() < lim, "lag-1 r={r}");
        // Sanity: the estimator does detect correlation when it exists.
        let r = correlation(|c| uniform(7, 0, 0, c), |c| uniform(7, 0, 0, c));
        assert!(r > 0.999);
    }
}
