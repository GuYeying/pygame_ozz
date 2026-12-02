//! `blend` / `fold` —— 层栈求值与权重代数。
//!
//! 权重公式（对第 i 层第 j 根骨，`e = w * mask`）：
//!
//! ```text
//! p_i = e_i * Π_{k>i} (1 - e_k)
//! 缺额 1 - Σp_i 记到 rest 上
//! ```
//!
//! 这样每骨总权重恒为 1，不依赖 ozz `BlendingJob::threshold`（默认 0.1）
//! 那把低权重骨硬拽回 rest pose 的跳变。Additive 层不进这个归一化，一律在
//! override 栈求值完之后按顺序叠加，输入是普通姿态、增量转换在内部完成。

use std::simd::prelude::*;
use std::simd::{f32x4, StdFloat};

use ozz_animation_rs::SoaTransform;

use crate::{Error, Mask, Pose, Result};

/// 混合模式。
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BlendMode {
    /// 权重插值（`w = 0` 取底、`w = 1` 取本层）
    Override,
    /// 以 rest 为基准叠加增量（`w = 0` 不改变底）
    Additive,
}

/// 每帧组装的一层（零堆分配、全借用）。
#[derive(Clone, Copy)]
pub struct Layer<'a> {
    pub pose: &'a Pose,
    pub weight: f32,
    pub mask: Option<&'a Mask>,
    pub mode: BlendMode,
}

impl<'a> Layer<'a> {
    /// 全身 override 层。
    pub fn new(pose: &'a Pose, weight: f32) -> Layer<'a> {
        Layer {
            pose,
            weight,
            mask: None,
            mode: BlendMode::Override,
        }
    }

    pub fn mask(mut self, mask: &'a Mask) -> Layer<'a> {
        self.mask = Some(mask);
        self
    }

    pub fn mode(mut self, mode: BlendMode) -> Layer<'a> {
        self.mode = mode;
        self
    }
}

const ZERO: f32x4 = f32x4::from_array([0.0; 4]);
const ONE: f32x4 = f32x4::from_array([1.0; 4]);
const NEG_ONE: f32x4 = f32x4::from_array([-1.0; 4]);
const SMALL: f32x4 = f32x4::from_array([1e-12; 4]);

/// 两层混合（`fold` 的单层特例，同一条求值路径）。
///
/// `base` 是底（满权重），`pose` 是按 `w` 掺进去的一层；`rest` 是栈级零位。
pub fn blend(
    base: &Pose,
    pose: &Pose,
    w: f32,
    rest: &Pose,
    mask: Option<&Mask>,
    mode: BlendMode,
) -> Result<Pose> {
    let layers = [
        Layer {
            pose: base,
            weight: 1.0,
            mask: None,
            mode: BlendMode::Override,
        },
        Layer {
            pose,
            weight: w,
            mask,
            mode,
        },
    ];
    fold(&layers, rest)
}

/// 层栈求值：N 层 → 一个最终 Pose。
///
/// 规则：
/// - 每骨显式权重 `p_i = e_i · Π_{k>i}(1 - e_k)`；
/// - 缺额 `1 - Σp_i` 兜给第 0 层（限于它自己 mask 覆盖的骨），底层没盖到的才回 `rest`；
/// - `mask` 一律生效，没有"第一层忽略 mask"的特例；
/// - additive 层在全部 override 层之后按列表顺序叠加；
/// - `weight <= 0` 的层等价于不存在。
pub fn fold(layers: &[Layer<'_>], rest: &Pose) -> Result<Pose> {
    let mut out = Pose::identity(rest.n_joints(), rest.skel_id());
    fold_into(layers, rest, &mut out)?;
    Ok(out)
}

/// 同 [`fold`]，结果写进已有 Pose（原地覆写，不累加）。
pub fn fold_into(layers: &[Layer<'_>], rest: &Pose, out: &mut Pose) -> Result<()> {
    if layers.is_empty() {
        return Err(Error::Empty);
    }
    let n = rest.n_joints();
    let soa = n.div_ceil(4);
    let id = rest.skel_id();

    for l in layers {
        if l.pose.n_joints() != n {
            return Err(Error::JointCountMismatch {
                expected: n,
                got: l.pose.n_joints(),
            });
        }
        if l.pose.skel_id() != id {
            return Err(Error::SkeletonMismatch {
                expected: id,
                got: l.pose.skel_id(),
            });
        }
        if let Some(m) = l.mask {
            m.check(n, id)?;
        }
    }
    if out.n_joints() != n || out.skel_id() != id {
        return Err(Error::OutBufferMismatch);
    }

    // ---- 1. override 层的绝对比例权重（按骨） ----
    // 从最后一层往前乘 (1 - e)，得到 p_i = e_i · Π_{k>i}(1 - e_k)
    let mut remaining = vec![1.0f32; n];
    let mut weights: Vec<Option<Vec<f32>>> = vec![None; layers.len()];

    for i in (0..layers.len()).rev() {
        if layers[i].mode != BlendMode::Override {
            continue;
        }
        let w = layers[i].weight.clamp(0.0, 1.0);
        if w <= 0.0 {
            continue;
        }
        let mask_w: Option<&[f32]> = layers[i].mask.map(|m| m.weights());
        let mut p = vec![0.0f32; n];
        for j in 0..n {
            let m = mask_w.map(|mw| mw[j]).unwrap_or(1.0).clamp(0.0, 1.0);
            let e = (w * m).clamp(0.0, 1.0);
            p[j] = e * remaining[j];
            remaining[j] *= 1.0 - e;
        }
        weights[i] = Some(p);
    }

    // ---- 1b. 缺额兜底 ----
    // 循环走完 `remaining[j]` 就是 1 - Σp_i。缺额优先兜给第 0 层（它是"底"），
    // 但只在第 0 层自己 mask 允许的范围里兜——底层 mask 之外的骨仍旧回 rest，
    // 否则"只盖半身"的底层会把整副骨架都拽过去。
    let mut rest_w = vec![0.0f32; n];
    let base_is_override = layers[0].mode == BlendMode::Override;
    match weights[0].as_mut() {
        Some(p0) if base_is_override => {
            let base_mask: Vec<f32> = match layers[0].mask {
                Some(m) => (0..n).map(|j| m.weight(j).clamp(0.0, 1.0)).collect(),
                None => vec![1.0; n],
            };
            for j in 0..n {
                p0[j] += remaining[j] * base_mask[j];
                rest_w[j] = remaining[j] * (1.0 - base_mask[j]);
            }
        }
        _ => {
            // 第 0 层不是 override（或权重为 0）：缺额只能回 rest
            rest_w.copy_from_slice(&remaining);
        }
    }
    for j in 0..n {
        // 数值误差以外不应为负；为负说明权重溢出，硬归零
        rest_w[j] = rest_w[j].max(0.0);
    }

    // ---- 2. 加权累加（SoA，4 骨一组） ----
    let mut buf = vec![SoaTransform::ZERO; soa];
    let mut total = vec![ZERO; soa];

    for (i, layer) in layers.iter().enumerate() {
        if layer.mode != BlendMode::Override {
            continue;
        }
        let Some(p) = &weights[i] else { continue };
        let src = layer.pose.locals();
        for g in 0..soa {
            let wg = group4(p, g, n);
            accumulate(&mut buf[g], &mut total[g], &src[g], wg);
        }
    }
    {
        let src = rest.locals();
        for g in 0..soa {
            let wg = group4(&rest_w, g, n);
            accumulate(&mut buf[g], &mut total[g], &src[g], wg);
        }
    }

    // ---- 3. 归一化 ----
    for g in 0..soa {
        let inv = ONE / total[g].simd_max(SMALL);
        buf[g].translation = mul_vec3(&buf[g].translation, inv);
        buf[g].scale = mul_vec3(&buf[g].scale, inv);
        buf[g].rotation = normalize_quat(&buf[g].rotation);
    }

    // ---- 4. additive 层 ----
    for layer in layers {
        if layer.mode != BlendMode::Additive || layer.weight == 0.0 {
            continue;
        }
        let w = layer.weight.clamp(0.0, 1.0);
        let mask_w: Option<&[f32]> = layer.mask.map(|m| m.weights());
        let src = layer.pose.locals();
        let base = rest.locals();
        for g in 0..soa {
            let mg = group4_mask(mask_w, g, n);
            let wg = mg * f32x4::splat(w);
            apply_additive(&mut buf[g], &src[g], &base[g], wg);
        }
    }

    out.locals_mut().copy_from_slice(&buf);
    Ok(())
}

#[inline]
fn group4(w: &[f32], g: usize, n: usize) -> f32x4 {
    let mut a = [0.0f32; 4];
    for (k, slot) in a.iter_mut().enumerate() {
        let j = g * 4 + k;
        *slot = if j < n { w[j] } else { 0.0 };
    }
    f32x4::from_array(a)
}

#[inline]
fn group4_mask(w: Option<&[f32]>, g: usize, n: usize) -> f32x4 {
    match w {
        Some(w) => group4(w, g, n),
        None => {
            let mut a = [1.0f32; 4];
            for (k, slot) in a.iter_mut().enumerate() {
                if g * 4 + k >= n {
                    *slot = 0.0;
                }
            }
            f32x4::from_array(a)
        }
    }
}

/// 加权累加一次（四元数做半球对齐，与 ozz `blend_n_pass` 同语义）。
#[inline]
fn accumulate(dst: &mut SoaTransform, total: &mut f32x4, src: &SoaTransform, w: f32x4) {
    dst.translation.x += src.translation.x * w;
    dst.translation.y += src.translation.y * w;
    dst.translation.z += src.translation.z * w;

    dst.scale.x += src.scale.x * w;
    dst.scale.y += src.scale.y * w;
    dst.scale.z += src.scale.z * w;

    let dot = dst.rotation.x * src.rotation.x
        + dst.rotation.y * src.rotation.y
        + dst.rotation.z * src.rotation.z
        + dst.rotation.w * src.rotation.w;
    let sign = dot.simd_lt(ZERO).select(NEG_ONE, ONE);
    let ws = w * sign;
    dst.rotation.x += src.rotation.x * ws;
    dst.rotation.y += src.rotation.y * ws;
    dst.rotation.z += src.rotation.z * ws;
    dst.rotation.w += src.rotation.w * ws;

    *total += w;
}

#[inline]
fn mul_vec3(v: &ozz_animation_rs::SoaVec3, s: f32x4) -> ozz_animation_rs::SoaVec3 {
    ozz_animation_rs::SoaVec3 {
        x: v.x * s,
        y: v.y * s,
        z: v.z * s,
    }
}

#[inline]
fn normalize_quat(q: &ozz_animation_rs::SoaQuat) -> ozz_animation_rs::SoaQuat {
    let len2 = q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w;
    let inv = ONE / len2.simd_max(SMALL).sqrt();
    ozz_animation_rs::SoaQuat {
        x: q.x * inv,
        y: q.y * inv,
        z: q.z * inv,
        w: q.w * inv,
    }
}

/// additive：`pose` 相对 `rest` 的增量按 `w` 叠加到 `dst` 上。
#[inline]
fn apply_additive(dst: &mut SoaTransform, pose: &SoaTransform, rest: &SoaTransform, w: f32x4) {
    let one_minus_w = ONE - w;

    // 平移：加增量
    dst.translation.x += (pose.translation.x - rest.translation.x) * w;
    dst.translation.y += (pose.translation.y - rest.translation.y) * w;
    dst.translation.z += (pose.translation.z - rest.translation.z) * w;

    // 旋转：rest⁻¹ · pose 的增量，取 w 分量正半球后按 w 缩短，再右乘
    let delta = rest.rotation.conjugate().mul(&pose.rotation).positive_w();
    let interp = ozz_animation_rs::SoaQuat {
        x: delta.x * w,
        y: delta.y * w,
        z: delta.z * w,
        w: (delta.w - ONE) * w + ONE,
    };
    dst.rotation = dst.rotation.mul(&normalize_quat(&interp));

    // 缩放：按比例插值
    let ratio = ozz_animation_rs::SoaVec3 {
        x: pose.scale.x / rest.scale.x.simd_max(SMALL),
        y: pose.scale.y / rest.scale.y.simd_max(SMALL),
        z: pose.scale.z / rest.scale.z.simd_max(SMALL),
    };
    dst.scale.x *= one_minus_w + ratio.x * w;
    dst.scale.y *= one_minus_w + ratio.y * w;
    dst.scale.z *= one_minus_w + ratio.z * w;
}
