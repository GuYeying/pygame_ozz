//! pygame_ozz —— 3D 骨骼动画适配层（ozz-animation-rs 之上的句柄化运行时）。
//!
//! 设计文档：`pygame-rs-dev/docs/pygame_ozz 动画系统设计文档.md`（v2）。
//!
//! 类型分工：
//!
//! - [`Skeleton`] 骨架锚点：骨名 / 父索引 / rest pose / 合法性检查 / 蒙皮求值
//! - [`Clip`] 关键帧资产（只描述有哪些帧，不含播放状态，可设 loop）
//! - [`Sampler`] Clip + 采样上下文：`phase` → [`Pose`]
//! - [`Pose`] 一帧局部 TRS 快照（ozz SoA，4 骨一组 40 f32），不带 Skeleton
//! - [`Mask`] 每骨空间权重（0~1，可带 feather 过渡带）
//! - [`Transition`] 权重包络计算器（纯函数 + 反解，状态在外部）
//! - [`Layer`] 每帧组装的一层（pose + 权重 + 可选 mask + mode）
//! - [`MotionExtractor`] 有状态根运动提取（要上一帧根才能算增量）
//!
//! 混合入口只有两个：两层用 [`blend`]，N 层用 [`fold`]（`blend` 是 `fold` 的单层特例）。
//! `rest` 是**栈级零位**：override 栈权重不足 1 的缺额按它补齐，additive 层用它做增量基准。
//!
//! ⚠️ 工具链：上游 ozz-animation-rs 使用 `std::simd`，**需 nightly rustc 构建**。

#![feature(portable_simd)]

pub mod build;
pub mod render;

mod blend;
mod clip;
mod mask;
mod motion;
mod pose;
mod skeleton;
mod transition;

#[cfg(test)]
mod tests;

pub use blend::{blend, fold, BlendMode, Layer};
pub use clip::{Clip, Sampler};
pub use mask::{Mask, MaskSpec};
pub use motion::{MotionDelta, MotionExtractor};
pub use pose::{JointTrs, Pose};
pub use skeleton::Skeleton;
pub use transition::{Curve, Transition, TransitionState};

/// demo 骨架（ozz playback 测试资产内嵌——MPL-2.0，归属上游仓库）
pub fn demo_skeleton_bytes() -> &'static [u8] {
    include_bytes!("../assets/skeleton.ozz")
}

/// demo 动画（同上）
pub fn demo_animation_bytes() -> &'static [u8] {
    include_bytes!("../assets/animation.ozz")
}

/// 本 crate 的错误类型。
#[derive(Debug)]
pub enum Error {
    /// 上游 ozz job 报错
    Ozz(ozz_animation_rs::OzzError),
    /// 两个 Pose 的骨架指纹不一致（骨头对不上，硬混会得到静默错画面）
    SkeletonMismatch { expected: u64, got: u64 },
    /// 骨数不一致
    JointCountMismatch { expected: usize, got: usize },
    /// 骨名不在骨架里
    BoneNotFound(String),
    /// 空骨架 / 空层栈
    Empty,
    /// 关节索引越界
    JointOutOfRange { joint: usize, n_joints: usize },
    /// locals 数据长度不是 10 的倍数或与骨数对不上
    InvalidLocals { len: usize, n_joints: usize },
    /// 输出缓冲的骨数 / 骨架指纹与输入不符
    OutBufferMismatch,
    /// 骨数超过 max_bones（shader 的定长骨骼数组装不下）
    MaxBonesExceeded { bones: usize, max_bones: usize },
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::Ozz(e) => write!(f, "ozz: {e}"),
            Error::SkeletonMismatch { expected, got } => write!(
                f,
                "骨架指纹不一致：期望 {expected:#018x}，收到 {got:#018x}（Pose 来自另一副骨架）"
            ),
            Error::JointCountMismatch { expected, got } => {
                write!(f, "骨数不一致：期望 {expected}，收到 {got}")
            }
            Error::BoneNotFound(name) => write!(f, "骨名不存在：{name}"),
            Error::Empty => write!(f, "空的骨架或层栈"),
            Error::JointOutOfRange { joint, n_joints } => {
                write!(f, "关节索引 {joint} 越界（共 {n_joints} 根）")
            }
            Error::InvalidLocals { len, n_joints } => write!(
                f,
                "locals 长度 {len} 与骨数 {n_joints} 对不上（每骨 10 个数：t3 r4 s3）"
            ),
            Error::OutBufferMismatch => write!(f, "out 缓冲的骨数 / 骨架指纹与输入不符"),
            Error::MaxBonesExceeded { bones, max_bones } => write!(
                f,
                "骨骼 {bones} 根超过 max_bones {max_bones}——shader 的骨骼数组装不下"
            ),
        }
    }
}

impl std::error::Error for Error {}

impl From<ozz_animation_rs::OzzError> for Error {
    fn from(e: ozz_animation_rs::OzzError) -> Self {
        Error::Ozz(e)
    }
}

pub type Result<T> = std::result::Result<T, Error>;
