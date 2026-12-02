//! [`Transition`] —— 权重包络计算器（纯函数，状态在外部）。

/// 过渡曲线。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Curve {
    Linear,
    Smoothstep,
}

impl Curve {
    pub fn eval(self, t: f32) -> f32 {
        let t = t.clamp(0.0, 1.0);
        match self {
            Curve::Linear => t,
            Curve::Smoothstep => t * t * (3.0 - 2.0 * t),
        }
    }

    /// 反解：给定权重求 `t`（单调曲线才有解）。
    pub fn invert(self, w: f32) -> f32 {
        let w = w.clamp(0.0, 1.0);
        match self {
            Curve::Linear => w,
            // w = 3t² - 2t³ 的解析反函数：t = 1/2 - sin(asin(1-2w)/3)
            Curve::Smoothstep => 0.5 - ((1.0 - 2.0 * w).clamp(-1.0, 1.0).asin() / 3.0).sin(),
        }
    }
}

/// 权重包络：给 `elapsed` 出权重，不持有进度。
#[derive(Clone, Copy, Debug)]
pub struct Transition {
    duration: f32,
    curve: Curve,
}

impl Transition {
    pub fn new(duration: f32, curve: Curve) -> Transition {
        Transition {
            duration: duration.max(1e-6),
            curve,
        }
    }

    pub fn duration(&self) -> f32 {
        self.duration
    }

    pub fn curve(&self) -> Curve {
        self.curve
    }

    /// `elapsed`（秒）→ 权重 0..1。
    pub fn step(&self, elapsed: f32) -> f32 {
        self.curve.eval(elapsed / self.duration)
    }

    /// 权重 → `elapsed`（秒），用于过渡被打断时接着走，避免权重跳变。
    pub fn elapsed_for(&self, weight: f32) -> f32 {
        self.curve.invert(weight) * self.duration
    }

    /// 推进状态并出权重。
    pub fn advance(&self, state: &mut TransitionState, dt: f32) -> f32 {
        state.elapsed += dt.max(0.0);
        self.step(state.elapsed)
    }
}

/// 过渡进度（每次过渡新建；进度不存回 `Transition`）。
#[derive(Clone, Copy, Debug, Default)]
pub struct TransitionState {
    pub elapsed: f32,
}

impl TransitionState {
    pub fn new() -> TransitionState {
        TransitionState::default()
    }

    /// 从当前权重接续（打断 / 反向过渡）。
    pub fn resume(transition: &Transition, weight: f32) -> TransitionState {
        TransitionState {
            elapsed: transition.elapsed_for(weight),
        }
    }
}
