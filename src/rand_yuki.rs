//! yukicoder 向けの外部依存なし乱数モジュール。rand 0.9 の主要な API に対応。
//! Pcg64Mcg のシードと生の出力は rand_pcg 0.9 互換。範囲抽選などの結果は変わり得る。

use std::ops::{Range, RangeInclusive};

#[derive(Clone)]
pub struct Pcg64Mcg(u128);

impl Pcg64Mcg {
    pub fn new(state: u128) -> Self {
        Self(state | 1)
    }
}

pub trait SeedableRng: Sized {
    type Seed;
    fn from_seed(seed: Self::Seed) -> Self;
    fn seed_from_u64(seed: u64) -> Self;
}

impl SeedableRng for Pcg64Mcg {
    type Seed = [u8; 16];

    fn from_seed(seed: Self::Seed) -> Self {
        Self::new(u128::from_le_bytes(seed))
    }

    fn seed_from_u64(mut seed: u64) -> Self {
        // rand_core と同じ PCG32 で 64 bit のシードを展開する。
        let mut state = 0;
        for shift in [0, 32, 64, 96] {
            seed = seed
                .wrapping_mul(6364136223846793005)
                .wrapping_add(11634580027462260723);
            let word = (((seed >> 18) ^ seed) >> 27) as u32;
            state |= u128::from(word.rotate_right((seed >> 59) as u32)) << shift;
        }
        Self::new(state)
    }
}

pub trait RngCore {
    fn next_u64(&mut self) -> u64;

    #[inline]
    fn next_u32(&mut self) -> u32 {
        self.next_u64() as u32
    }
}

impl RngCore for Pcg64Mcg {
    #[inline]
    fn next_u64(&mut self) -> u64 {
        self.0 = self
            .0
            .wrapping_mul(0x2360_ed05_1fc6_5da4_4385_df64_9fcc_f645);
        ((self.0 as u64) ^ ((self.0 >> 64) as u64)).rotate_right((self.0 >> 122) as u32)
    }
}

pub trait Rng: RngCore {
    #[inline]
    fn random<T: RandomValue>(&mut self) -> T {
        T::draw(self)
    }

    #[inline]
    fn random_range<T, S: SampleRange<T>>(&mut self, range: S) -> T {
        range.draw(self)
    }

    #[inline]
    fn random_bool(&mut self, p: f64) -> bool {
        assert!((0.0..=1.0).contains(&p), "probability must be in [0, 1]");
        p == 1.0 || self.next_u64() < (p * 18446744073709551616.0) as u64
    }
}

impl<R: RngCore + ?Sized> Rng for R {}

pub trait RandomValue {
    fn draw(rng: &mut (impl Rng + ?Sized)) -> Self;
}

pub trait SampleRange<T> {
    fn draw(self, rng: &mut (impl Rng + ?Sized)) -> T;
}

trait Uniform: Sized + PartialOrd {
    fn draw_range(rng: &mut (impl Rng + ?Sized), lo: Self, hi: Self, inclusive: bool) -> Self;
}

impl<T: Uniform> SampleRange<T> for Range<T> {
    #[inline]
    fn draw(self, rng: &mut (impl Rng + ?Sized)) -> T {
        assert!(self.start < self.end, "empty range");
        T::draw_range(rng, self.start, self.end, false)
    }
}

impl<T: Uniform> SampleRange<T> for RangeInclusive<T> {
    #[inline]
    fn draw(self, rng: &mut (impl Rng + ?Sized)) -> T {
        assert!(!self.is_empty(), "empty range");
        let (lo, hi) = self.into_inner();
        T::draw_range(rng, lo, hi, true)
    }
}

// Lemire 法。剰余による補正は下位 64 bit が幅を下回るときだけ必要。
#[inline]
fn below(rng: &mut (impl Rng + ?Sized), width: u64) -> u64 {
    let mut product = u128::from(rng.next_u64()) * u128::from(width);
    if (product as u64) < width {
        let threshold = width.wrapping_neg() % width;
        while (product as u64) < threshold {
            product = u128::from(rng.next_u64()) * u128::from(width);
        }
    }
    (product >> 64) as u64
}

macro_rules! integers {
    ($next:ident; $($t:ty),+) => {$(
        impl RandomValue for $t {
            #[inline]
            fn draw(rng: &mut (impl Rng + ?Sized)) -> Self {
                rng.$next() as Self
            }
        }

        impl Uniform for $t {
            #[inline]
            fn draw_range(rng: &mut (impl Rng + ?Sized), lo: Self, hi: Self, inclusive: bool) -> Self {
                let width = (hi as u64).wrapping_sub(lo as u64).wrapping_add(u64::from(inclusive));
                // 幅が 2^64 のときは生の乱数を使う。
                let offset = if width == 0 { rng.next_u64() } else { below(rng, width) };
                lo.wrapping_add(offset as Self)
            }
        }
    )+};
}

integers!(next_u32; u8, u16, u32, i8, i16, i32);
integers!(next_u64; u64, usize, i64, isize);

impl RandomValue for bool {
    #[inline]
    fn draw(rng: &mut (impl Rng + ?Sized)) -> Self {
        (rng.next_u32() as i32) < 0
    }
}

macro_rules! floats {
    ($t:ty, $next:ident, $shift:expr, $scale:expr) => {
        impl RandomValue for $t {
            #[inline]
            fn draw(rng: &mut (impl Rng + ?Sized)) -> Self {
                (rng.$next() >> $shift) as Self * $scale
            }
        }

        impl Uniform for $t {
            #[inline]
            fn draw_range(
                rng: &mut (impl Rng + ?Sized),
                lo: Self,
                hi: Self,
                inclusive: bool,
            ) -> Self {
                let width = hi - lo;
                assert!(width.is_finite(), "range width must be finite");
                let unit = rng.random::<Self>();
                if inclusive {
                    (lo + width * (unit / (1.0 - $scale))).min(hi)
                } else {
                    (lo + width * unit).min(hi.next_down())
                }
            }
        }
    };
}

floats!(f32, next_u32, 8, 1.0 / 16777216.0);
floats!(f64, next_u64, 11, 1.0 / 9007199254740992.0);

pub mod seq {
    use super::Rng;

    pub trait IndexedRandom {
        type Output;
        fn choose(&self, rng: &mut (impl Rng + ?Sized)) -> Option<&Self::Output>;
    }

    pub trait IndexedMutRandom: IndexedRandom {
        fn choose_mut(&mut self, rng: &mut (impl Rng + ?Sized)) -> Option<&mut Self::Output>;
    }

    pub trait SliceRandom: IndexedMutRandom {
        fn shuffle(&mut self, rng: &mut (impl Rng + ?Sized));

        /// 選んだ要素と残りの要素を返す。選ぶ個数はスライス長で打ち切る。
        fn partial_shuffle(
            &mut self,
            rng: &mut (impl Rng + ?Sized),
            amount: usize,
        ) -> (&mut [Self::Output], &mut [Self::Output]);
    }

    impl<T> IndexedRandom for [T] {
        type Output = T;

        fn choose(&self, rng: &mut (impl Rng + ?Sized)) -> Option<&T> {
            (!self.is_empty()).then(|| &self[rng.random_range(0..self.len())])
        }
    }

    impl<T> IndexedMutRandom for [T] {
        fn choose_mut(&mut self, rng: &mut (impl Rng + ?Sized)) -> Option<&mut T> {
            (!self.is_empty()).then(|| {
                let i = rng.random_range(0..self.len());
                &mut self[i]
            })
        }
    }

    impl<T> SliceRandom for [T] {
        fn shuffle(&mut self, rng: &mut (impl Rng + ?Sized)) {
            self.partial_shuffle(rng, self.len());
        }

        fn partial_shuffle(
            &mut self,
            rng: &mut (impl Rng + ?Sized),
            amount: usize,
        ) -> (&mut [T], &mut [T]) {
            let split = self.len().saturating_sub(amount);
            for i in (split.max(1)..self.len()).rev() {
                self.swap(i, rng.random_range(0..=i));
            }
            let (rest, chosen) = self.split_at_mut(split);
            (chosen, rest)
        }
    }
}

pub mod prelude {
    pub use super::seq::{IndexedMutRandom, IndexedRandom, SliceRandom};
    pub use super::{Rng, RngCore, SeedableRng};
}
