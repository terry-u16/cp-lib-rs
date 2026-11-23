use ac_library::Monoid;
use num::traits::bounds::LowerBounded;
use std::{
    convert::Infallible,
    error::Error,
    fmt::Display,
    hash::{BuildHasherDefault, Hasher},
    marker::PhantomData,
    num::NonZeroUsize,
    time::Instant,
};

/// ビームの重複判定に使う、整数キー向けのハッシャー。
///
/// 64 bit 整数の混合には rustc-hash 2.1.1 の乗算と回転を使う。
/// 外部から与えられるキーの衝突攻撃への耐性は持たない。
#[derive(Default)]
pub struct BeamHasher(u64);

pub type BeamBuildHasher = BuildHasherDefault<BeamHasher>;

impl Hasher for BeamHasher {
    #[inline]
    fn finish(&self) -> u64 {
        self.0.rotate_left(26)
    }

    fn write(&mut self, bytes: &[u8]) {
        self.write_usize(bytes.len());
        let mut chunks = bytes.chunks_exact(8);
        for chunk in &mut chunks {
            self.write_u64(u64::from_le_bytes(chunk.try_into().unwrap()));
        }
        for &byte in chunks.remainder() {
            self.write_u8(byte);
        }
    }

    #[inline]
    fn write_u64(&mut self, value: u64) {
        self.0 = self
            .0
            .wrapping_add(value)
            .wrapping_mul(0xf135_7aea_2e62_a9c5);
    }

    #[inline]
    fn write_u8(&mut self, value: u8) {
        self.write_u64(value.into());
    }

    #[inline]
    fn write_u16(&mut self, value: u16) {
        self.write_u64(value.into());
    }

    #[inline]
    fn write_u32(&mut self, value: u32) {
        self.write_u64(value.into());
    }

    #[inline]
    fn write_usize(&mut self, value: usize) {
        self.write_u64(value as u64);
    }
}

pub trait BeamWidthSuggester {
    fn suggest(&mut self) -> usize;
    fn max_width(&self) -> usize;
}

pub struct FixedBeamWidthSuggester {
    beam_width: usize,
}

impl FixedBeamWidthSuggester {
    pub fn new(beam_width: usize) -> Self {
        assert!(beam_width > 0, "Beam width must be greater than 0.");
        Self { beam_width }
    }
}

impl BeamWidthSuggester for FixedBeamWidthSuggester {
    fn suggest(&mut self) -> usize {
        self.beam_width
    }

    fn max_width(&self) -> usize {
        self.beam_width
    }
}

/// ベイズ推定+カルマンフィルタにより適切なビーム幅を計算するBeamWidthSuggester。
/// ビーム幅1あたりの所要時間を正規分布で近似し、+3σ分の余裕を持ってビーム幅を決める。
///
/// ## モデル
///
/// カルマンフィルタを適用するにあたって、以下のモデルを考える。
///
/// - `i` ターン目のビーム幅1あたりの所要時間の平均値 `t_i` が正規分布 `N(μ_i, σ_i^2)` に従うと仮定する。
///   - 各ターンに観測される所要時間が `N(μ_i, σ_i^2)` に従うのではなく、所要時間の**平均値**が `N(μ_i, σ_i^2)` に従うとしている点に注意。
///     - すなわち `μ_i` は所要時間の平均値の平均値であり、所要時間の平均値が `μ_i` を中心とした確率分布を形成しているものとしている。ややこしい。
///   - この `μ_i` , `σ_i^2` をベイズ推定によって求めたい。
/// - 所要時間 `t_i` は `t_{i+1}=t_i+N(0, α^2)` により更新されるものとする。
///   - `N(0, α^2)` は標準偏差 `α` のノイズを意味する。お気持ちとしては「実行時間がターン経過に伴ってちょっとずつ変わっていくことがあるよ」という感じ。
///   - `α` は既知の定数とし、適当に決める。
///   - 本来は問題に合わせたちゃんとした更新式にすべき（ターン経過に伴って線形に増加するなど）なのだが、事前情報がないため大胆に仮定する。
/// - 所要時間の観測値 `τ_i` は `τ_i=t_i+N(0, β^2)` により得られるものとする。
///   - `β` は既知の定数とし、適当に決める。
///   - 本来この `β` も推定できると嬉しいのだが、取扱いが煩雑になるためこちらも大胆に仮定する。
///
/// ## モデルの初期化
///
/// - `μ_0` は実行時間制限を `T` 、標準ビーム幅を `W` 、実行ターン数を `M` として、 `μ_0=T/(WM)` などとすればよい。
/// - `σ_0` は適当に `σ_0=0.1μ_0` とする。ここは標準ビーム幅にどのくらい自信があるかによる。
/// - `α` は適当に `α=0.01μ_0` とする。定数は本当に勘。多分問題に合わせてちゃんと考えた方が良い。
/// - `β` は `β=0.05μ_0` とする。適当なベンチマーク問題で標準偏差を取ったらそのくらいだったため。
///
/// ## モデルの更新
///
/// 以下のように更新をかけていく。
///
/// 1. `t_0=N(μ_0, σ_0^2)` と初期化する。
/// 2. `t_1=t_0+N(0, α^2)` とし、事前分布 `t_1=N(μ_1, σ_1^2)=N(μ_0, σ_0^2+α^2)` を得る。ここはベイズ更新ではなく単純な正規分布の合成でよい。
/// 3. `τ_1` が観測されるので、ベイズ更新して事後分布 `N(μ_1', σ_1^2')` を得る。
/// 4. 同様に `t_2=N(μ_2, σ_2^2)` を得る。
/// 5. `τ_2` を用いてベイズ更新。以下同様。
///
/// ## 適切なビーム幅の推定
///
/// - 現在の推定値を残りの各ターンに使い、所要時間を独立な
///   `N(μ_i, σ_i^2+β^2)` として近似する。将来の状態ノイズ `α^2` の累積は省略する。
/// - 残りターン数を `M_i=M-i` とすると、ビーム幅1あたりの残り所要時間を
///   `N(M_i*μ_i, M_i*(σ_i^2+β^2))` と見積もる。
/// - 残り時間を `T_i` として、平均に標準偏差の3倍を加えた見積もりから
///   `W=floor(T_i/(M_i*μ_i+3*sqrt(M_i*(σ_i^2+β^2))))` を求める。
/// - 最後に `W_min` と `W_max` の範囲に収める。
/// - 独立性などを仮定した時間見積もりであり、制限時間内の終了を保証するものではない。
pub struct BayesianBeamWidthSuggester {
    /// ビーム幅1あたりの所要時間の平均値の平均値μ_i（逐次更新される）
    mean_sec: f64,
    /// ビーム幅1あたりの所要時間の平均値の分散σ_i^2（逐次更新される）
    variance_sec: f64,
    /// 1ターンごとに状態に作用するノイズの大きさを表す分散α^2（定数）
    variance_state_sec: f64,
    /// 観測時に乗るノイズの大きさを表す分散β^2（定数）
    variance_observe_sec: f64,
    /// 問題の実行時間制限T
    time_limit_sec: f64,
    /// 現在のターン数i
    current_turn: usize,
    /// 最大ターン数M
    max_turn: usize,
    /// 観測更新を開始するsuggest呼び出し時のターン（0始まり）。初回は更新しない。
    warmup_turn: usize,
    /// 最小ビーム幅W_min
    min_beam_width: usize,
    /// 最大ビーム幅W_max
    max_beam_width: usize,
    /// 現在のビーム幅W_i
    current_beam_width: usize,
    /// ログの出力インターバル
    verbose_interval: Option<NonZeroUsize>,
    /// ビーム開始時刻
    start_time: Instant,
    /// 前回の計測時刻
    last_time: Instant,
}

impl BayesianBeamWidthSuggester {
    pub fn new(
        max_turn: usize,
        warmup_turn: usize,
        time_limit_sec: f64,
        standard_beam_width: usize,
        min_beam_width: usize,
        max_beam_width: usize,
        verbose_interval: Option<NonZeroUsize>,
    ) -> Self {
        assert!(
            max_turn * standard_beam_width > 0,
            "ターン数とビーム幅設定が不正です。"
        );
        assert!(
            min_beam_width > 0,
            "最小のビーム幅は正の値でなければなりません。"
        );
        assert!(
            min_beam_width <= max_beam_width,
            "最大のビーム幅は最小のビーム幅以上でなければなりません。"
        );

        let mean_sec = time_limit_sec / (max_turn * standard_beam_width) as f64;

        // 雑にσ=10%ズレると仮定
        let stddev_sec = 0.1 * mean_sec;
        let variance_sec = stddev_sec * stddev_sec;
        let stddev_state_sec = 0.01 * mean_sec;
        let variance_state_sec = stddev_state_sec * stddev_state_sec;
        let stddev_observe_sec = 0.05 * mean_sec;
        let variance_observe_sec = stddev_observe_sec * stddev_observe_sec;

        Self {
            mean_sec,
            variance_sec,
            time_limit_sec,
            variance_state_sec,
            variance_observe_sec,
            current_turn: 0,
            min_beam_width,
            max_beam_width,
            verbose_interval,
            max_turn,
            warmup_turn,
            current_beam_width: 0,
            start_time: Instant::now(),
            last_time: Instant::now(),
        }
    }

    fn update_state(&mut self) {
        // N(0, α^2)のノイズが乗る
        self.variance_sec += self.variance_state_sec;
    }

    fn update_distribution(&mut self, duration_sec: f64) {
        let old_mean = self.mean_sec;
        let old_variance = self.variance_sec;
        let noise_variance = self.variance_observe_sec;

        self.mean_sec = (old_mean * noise_variance + old_variance * duration_sec)
            / (noise_variance + old_variance);
        self.variance_sec = old_variance * noise_variance / (old_variance + noise_variance);
    }

    fn calc_safe_beam_width(&self) -> usize {
        let remaining_turn = (self.max_turn - self.current_turn) as f64;
        let elapsed_time = (Instant::now() - self.start_time).as_secs_f64();
        let remaining_time = self.time_limit_sec - elapsed_time;

        // 平均値の分散σ^2と観測ノイズβ^2が乗ってくると考える
        let variance_total = self.variance_sec + self.variance_observe_sec;

        // 各ターンを独立なN(ξ, η^2)と近似し、Kターンの和をN(Kξ, Kη^2)で見積もる。
        let mean = remaining_turn * self.mean_sec;
        let variance = remaining_turn * variance_total;
        let stddev = variance.sqrt();

        // 3σの余裕を持たせる
        const SIGMA_COEF: f64 = 3.0;
        let needed_time_per_width = mean + SIGMA_COEF * stddev;
        let beam_width = ((remaining_time / needed_time_per_width) as usize)
            .max(self.min_beam_width)
            .min(self.max_beam_width);

        if let Some(verbose_interval) = self.verbose_interval {
            if self.current_turn % verbose_interval.get() == 0 {
                let stddev_per_run = (self.max_turn as f64 * variance_total).sqrt();
                let stddev_per_turn = variance_total.sqrt();

                eprintln!(
                    "turn: {:4}, beam width: {:4}, pase: {:.3}±{:.3}ms/run, iter time: {:.3}±{:.3}ms",
                    self.current_turn,
                    beam_width,
                    self.mean_sec * (beam_width * self.max_turn) as f64 * 1e3,
                    stddev_per_run * beam_width as f64 * 1e3,
                    self.mean_sec * beam_width as f64 * 1e3,
                    stddev_per_turn * beam_width as f64 * 1e3
                );
            }
        }

        beam_width
    }
}

impl BeamWidthSuggester for BayesianBeamWidthSuggester {
    fn suggest(&mut self) -> usize {
        assert!(
            self.current_turn < self.max_turn,
            "規定ターン終了後にsuggest()が呼び出されました。"
        );

        if self.current_turn > 0 && self.current_turn >= self.warmup_turn {
            let elapsed = (Instant::now() - self.last_time).as_secs_f64();
            let elapsed_per_beam = elapsed / self.current_beam_width as f64;
            self.update_state();
            self.update_distribution(elapsed_per_beam);
        }

        self.last_time = Instant::now();
        let beam_width = self.calc_safe_beam_width();
        self.current_beam_width = beam_width;
        self.current_turn += 1;
        beam_width
    }

    fn max_width(&self) -> usize {
        self.max_beam_width
    }
}

/// バッファを保持したまま再構築できる、候補選択用のセグメント木。
/// 論理サイズは毎回変えられる。Vecの容量は縮めず、未使用の葉は単位元に戻す。
pub(super) struct ReusableSegtree<M: Monoid> {
    size: usize,
    len: usize,
    data: Vec<M::S>,
}

impl<M: Monoid> ReusableSegtree<M> {
    pub(super) fn new() -> Self {
        Self {
            size: 0,
            len: 0,
            data: Vec::new(),
        }
    }

    /// valuesはlen個以下。残りの葉は単位元で埋める。
    pub(super) fn rebuild(&mut self, len: usize, values: impl IntoIterator<Item = M::S>) {
        self.len = len;
        self.size = len.next_power_of_two();
        self.data.resize(2 * self.size, M::identity());
        let leaves = &mut self.data[self.size..];
        leaves.fill(M::identity());
        for (index, value) in values.into_iter().enumerate() {
            assert!(index < len);
            leaves[index] = value;
        }
        for index in (1..self.size).rev() {
            self.data[index] =
                M::binary_operation(&self.data[2 * index], &self.data[2 * index + 1]);
        }
    }

    pub(super) fn get(&self, index: usize) -> M::S {
        assert!(index < self.len);
        self.data[self.size + index].clone()
    }

    pub(super) fn set(&mut self, index: usize, value: M::S) {
        assert!(index < self.len);
        let mut index = self.size + index;
        self.data[index] = value;
        while index > 1 {
            index /= 2;
            self.data[index] =
                M::binary_operation(&self.data[2 * index], &self.data[2 * index + 1]);
        }
    }

    pub(super) fn all_prod(&self) -> M::S {
        self.data[1].clone()
    }
}

pub(super) struct MaxCostIndex<T>(Infallible, PhantomData<fn() -> T>);

impl<T> Monoid for MaxCostIndex<T>
where
    T: Copy + PartialOrd + LowerBounded + Default,
{
    type S = (T, usize);

    fn identity() -> Self::S {
        (T::min_value(), !0)
    }

    fn binary_operation(a: &Self::S, b: &Self::S) -> Self::S {
        // multi_turnではセグ木容量を2冪で広めに取り、空きslotをidentityで埋める。
        // 実候補のコストがmin_value()のときでも空きslot(index == !0)を選ばない。
        match (a.1 == !0, b.1 == !0) {
            (true, _) => *b,
            (_, true) => *a,
            _ => {
                if a.0 >= b.0 {
                    *a
                } else {
                    *b
                }
            }
        }
    }
}

#[derive(Debug)]
pub enum BeamError {
    NoCandidates(NoCandidatesError),
}

#[derive(Debug)]
pub struct NoCandidatesError {
    turn: usize,
}

impl NoCandidatesError {
    pub(super) fn new(turn: usize) -> Self {
        Self { turn }
    }
}

impl Display for BeamError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BeamError::NoCandidates(err) => {
                write!(f, "[turn {}] No candidates found.", err.turn)
            }
        }
    }
}

impl Error for BeamError {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reusable_segtree_matches_acl_across_width_changes() {
        type M = MaxCostIndex<i32>;
        let mut tree = ReusableSegtree::<M>::new();
        let mut random = 123u64;
        for width in [16usize, 3, 8, 1, 33, 5, 32, 0, 17] {
            let old_capacity = tree.data.capacity();
            let old_ptr = tree.data.as_ptr();
            // 一部の葉しか使わない再構築でも古い値が残らないこと。
            let values: Vec<_> = (0..width / 2).map(|i| (i32::MIN, i)).collect();
            tree.rebuild(width, values.iter().copied());
            if 2 * width.next_power_of_two() <= old_capacity {
                assert_eq!(tree.data.capacity(), old_capacity);
                assert_eq!(tree.data.as_ptr(), old_ptr);
            }
            let mut leaves = vec![M::identity(); width];
            leaves[..values.len()].copy_from_slice(&values);
            let mut reference = ac_library::Segtree::<M>::from(leaves);
            assert_eq!(tree.all_prod(), reference.all_prod());
            for _ in 0..200 {
                if width == 0 {
                    break;
                }
                random = random.wrapping_mul(6364136223846793005).wrapping_add(1);
                let index = (random >> 32) as usize % width;
                // 同点を多く含め、選択されるインデックスまで比較する。
                let value = ((random % 7) as i32, index);
                tree.set(index, value);
                reference.set(index, value);
                assert_eq!(tree.all_prod(), reference.all_prod());
                for i in 0..width {
                    assert_eq!(tree.get(i), reference.get(i));
                }
            }
        }
    }

    #[test]
    fn bayesian_suggester_with_zero_warmup_keeps_distribution_finite_after_first_suggest() {
        let mut suggester = BayesianBeamWidthSuggester::new(10, 0, 1.0, 10, 1, 100, None);

        let beam_width = suggester.suggest();

        assert!((1..=100).contains(&beam_width));
        assert!(suggester.mean_sec.is_finite());
        assert!(suggester.variance_sec.is_finite());
    }
}
