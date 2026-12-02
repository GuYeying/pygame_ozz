//! [`Clip`] 关键帧资产 与 [`Sampler`] 采样开关。
//!
//! `Clip` 只描述"这段动画有哪些帧、多长、要不要循环"，不含播放状态；
//! `Sampler` 才是"一个播放实例"（持有 ozz `SamplingContext` 和输出缓冲）。
//! 同一段 Clip 一帧内要按两个相位各采一次（过渡期相位对齐）就开两个 Sampler。

use std::sync::Arc;

use ozz_animation_rs::{Animation, Archive, SamplingContext, SamplingJob, SoaTransform};

use crate::{build, Error, Pose, Result, Skeleton};

/// 一段烘焙好的关键帧动画（不可变资产）。
pub struct Clip {
    anim: Arc<Animation>,
    duration: f32,
    num_tracks: usize,
    num_joints: usize,
    skel_id: u64,
    looped: bool,
}

impl std::fmt::Debug for Clip {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "Clip(<{} tracks, {:.4}s, loop={}>)",
            self.num_tracks, self.duration, self.looped
        )
    }
}

impl Clip {
    /// 从 ozz animation archive 字节构建。
    pub fn from_bytes(bytes: &[u8], skel: &Skeleton, looped: bool) -> Result<Self> {
        let mut archive = Archive::from_slice(bytes)?;
        let anim = Animation::from_archive(&mut archive)?;
        if anim.num_soa_tracks() != skel.num_soa_joints() {
            return Err(Error::JointCountMismatch {
                expected: skel.num_soa_joints() * 4,
                got: anim.num_tracks(),
            });
        }
        Ok(Clip {
            duration: anim.duration(),
            num_tracks: anim.num_tracks(),
            num_joints: skel.num_joints(),
            skel_id: skel.id(),
            looped,
            anim: Arc::new(anim),
        })
    }

    /// 从采样好的帧数据构建（`locals` 是 AoS 平铺，每帧每骨 10 个数）。
    pub fn from_samples(
        skel: &Skeleton,
        name: &str,
        times: &[f32],
        locals: &[f32],
        looped: bool,
    ) -> Result<Self> {
        let n = skel.num_joints();
        if locals.len() != times.len() * n * 10 || times.len() < 2 {
            return Err(Error::InvalidLocals {
                len: locals.len(),
                n_joints: n,
            });
        }
        let stride = n * 10;
        let frames: Vec<Vec<[f32; 10]>> = (0..times.len())
            .map(|f| {
                locals[f * stride..(f + 1) * stride]
                    .chunks_exact(10)
                    .map(|c| {
                        let mut a = [0.0f32; 10];
                        a.copy_from_slice(c);
                        a
                    })
                    .collect()
            })
            .collect();
        let bytes = build::animation_bytes(name, times, &frames).ok_or(Error::Empty)?;
        Self::from_bytes(&bytes, skel, looped)
    }

    pub fn duration(&self) -> f32 {
        self.duration
    }

    pub fn num_tracks(&self) -> usize {
        self.num_tracks
    }

    pub fn num_joints(&self) -> usize {
        self.num_joints
    }

    pub fn skel_id(&self) -> u64 {
        self.skel_id
    }

    pub fn is_loop(&self) -> bool {
        self.looped
    }

    pub fn set_loop(&mut self, on: bool) {
        self.looped = on;
    }

    /// 开一个播放实例。
    pub fn sampler(&self) -> Sampler {
        Sampler {
            anim: self.anim.clone(),
            ctx: SamplingContext::new(self.anim.num_tracks()),
            duration: self.duration,
            num_joints: self.num_joints,
            skel_id: self.skel_id,
            looped: self.looped,
            time: 0.0,
            speed: 1.0,
        }
    }
}

/// 采样开关：`phase` → [`Pose`]，外加一个自带的时间轴。
///
/// 两条用法并存：
///
/// - **无状态**：`pose(phase)` 直接喂相位，调用方自己管时间——混合时两条
///   动画要相位对齐，只能走这条。
/// - **有状态**：`advance(dt)` 推进内部 `time` 并返回相位，`speed` 可负、
///   可变速；循环动画自动取模，非循环播完 `finished()` 置真。
///
/// 两条并存是因为"对齐采样"和"单条播放"是不同需求，不该逼调用方二选一。
///
/// 不是 `Sync`，一个实例只在一个线程用。
pub struct Sampler {
    anim: Arc<Animation>,
    ctx: SamplingContext,
    duration: f32,
    num_joints: usize,
    skel_id: u64,
    looped: bool,
    /// 内部播放时间（秒），可越界，读写时归一
    time: f32,
    /// 播放倍率，负数倒放
    speed: f32,
}

impl std::fmt::Debug for Sampler {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Sampler(<{} tracks>)", self.anim.num_tracks())
    }
}

impl Sampler {
    pub fn duration(&self) -> f32 {
        self.duration
    }

    pub fn num_joints(&self) -> usize {
        self.num_joints
    }

    pub fn skel_id(&self) -> u64 {
        self.skel_id
    }

    pub fn is_loop(&self) -> bool {
        self.looped
    }

    pub fn set_loop(&mut self, on: bool) {
        self.looped = on;
        self.time = self.wrap(self.time);
    }

    /// 推进 `dt * speed` 秒，返回推进后的相位。
    pub fn advance(&mut self, dt: f32) -> f32 {
        self.time = self.wrap(self.time + dt * self.speed);
        self.phase()
    }

    /// 推进并指定本次倍率（不改 `speed` 字段，用于临时加减速）。
    pub fn advance_by(&mut self, dt: f32, speed: f32) -> f32 {
        self.time = self.wrap(self.time + dt * speed);
        self.phase()
    }

    /// 当前内部时间（秒，已归一）。
    pub fn time(&self) -> f32 {
        self.time
    }

    /// 当前相位 `time / duration`。
    pub fn phase(&self) -> f32 {
        if self.duration <= 0.0 {
            0.0
        } else {
            self.time / self.duration
        }
    }

    /// 跳到指定秒数（按 loop / clamp 规则归一）。
    pub fn seek(&mut self, seconds: f32) {
        self.time = self.wrap(seconds);
    }

    /// 跳到指定相位。
    pub fn seek_phase(&mut self, phase: f32) {
        self.seek(phase * self.duration);
    }

    pub fn speed(&self) -> f32 {
        self.speed
    }

    pub fn set_speed(&mut self, speed: f32) {
        self.speed = speed;
    }

    /// 非循环动画是否播到头（`speed >= 0` 看尾部，倒放看头部）。循环动画恒假。
    pub fn finished(&self) -> bool {
        if self.looped {
            return false;
        }
        if self.speed >= 0.0 {
            self.time >= self.duration
        } else {
            self.time <= 0.0
        }
    }

    /// 回到起点（`speed` 保留）。
    pub fn reset(&mut self) {
        self.time = 0.0;
    }

    /// 秒数 → 合法时间。循环取模（负数也对），非循环 clamp。
    fn wrap(&self, t: f32) -> f32 {
        if self.duration <= 0.0 {
            0.0
        } else if self.looped {
            t.rem_euclid(self.duration)
        } else {
            t.clamp(0.0, self.duration)
        }
    }

    /// 采样到一个新 Pose。`loop = true` 时 `phase` 自动取模，否则 clamp 到 [0, 1]。
    pub fn pose(&mut self, phase: f32) -> Result<Pose> {
        let mut out = Pose::identity(self.num_joints, self.skel_id);
        self.pose_into(phase, &mut out)?;
        Ok(out)
    }

    /// 采样并写入已有 Pose（原地覆写）。
    pub fn pose_into(&mut self, phase: f32, out: &mut Pose) -> Result<()> {
        if out.n_joints() != self.num_joints {
            return Err(Error::JointCountMismatch {
                expected: self.num_joints,
                got: out.n_joints(),
            });
        }
        if out.skel_id() != self.skel_id {
            return Err(Error::SkeletonMismatch {
                expected: self.skel_id,
                got: out.skel_id(),
            });
        }
        let need = self.anim.num_soa_tracks();
        if out.locals().len() < need {
            return Err(Error::JointCountMismatch {
                expected: need * 4,
                got: out.locals().len() * 4,
            });
        }
        let ratio = if self.looped {
            phase.rem_euclid(1.0)
        } else {
            phase.clamp(0.0, 1.0)
        };
        {
            let mut job: SamplingJob<&Animation, &mut [SoaTransform], &mut SamplingContext> =
                SamplingJob::default();
            job.set_animation(self.anim.as_ref());
            job.set_context(&mut self.ctx);
            job.set_ratio(ratio);
            job.set_output(&mut out.locals_mut()[..need]);
            job.run()?;
        }
        Ok(())
    }

    /// 逆算相位：秒数 → 归一化相位（loop 时取模）。
    pub fn phase_at(&self, seconds: f32) -> f32 {
        if self.duration <= 0.0 {
            return 0.0;
        }
        let p = seconds / self.duration;
        if self.looped {
            p.rem_euclid(1.0)
        } else {
            p.clamp(0.0, 1.0)
        }
    }
}
