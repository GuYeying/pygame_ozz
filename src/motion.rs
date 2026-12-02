//! [`MotionExtractor`] —— 有状态根运动提取。
//!
//! 只有当前帧的 Pose 算不出增量，必须记住上一帧的根，所以是状态对象而不是
//! 纯函数。切换 Clip / 瞬移 / 重生时必须 [`MotionExtractor::reset`]。

use crate::{JointTrs, Pose, Result};

/// 一帧的根运动增量。
#[derive(Clone, Copy, Debug, Default)]
pub struct MotionDelta {
    pub translation: [f32; 3],
    /// `[x, y, z, w]` 单位四元数
    pub rotation: [f32; 4],
    /// `translation / dt`，方便直接喂角色控制器
    pub velocity: [f32; 3],
}

/// 根运动提取器（每个角色一个）。
pub struct MotionExtractor {
    root_joint: usize,
    prev: Option<JointTrs>,
}

impl std::fmt::Debug for MotionExtractor {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "MotionExtractor(<root {}>)", self.root_joint)
    }
}

impl MotionExtractor {
    pub fn new(root_joint: usize) -> MotionExtractor {
        MotionExtractor {
            root_joint,
            prev: None,
        }
    }

    pub fn root_joint(&self) -> usize {
        self.root_joint
    }

    /// 丢掉上一帧根（切换动画 / 瞬移后必须调，否则第一帧会出一个巨大的假增量）。
    pub fn reset(&mut self) {
        self.prev = None;
    }

    /// 提取本帧根增量，并返回"根平移归零"的新 Pose（供蒙皮）。
    pub fn extract(&mut self, pose: &Pose, dt: f32) -> Result<(Pose, MotionDelta)> {
        let cur = pose.joint(self.root_joint)?;
        let delta = match self.prev {
            None => MotionDelta {
                translation: [0.0; 3],
                rotation: [0.0, 0.0, 0.0, 1.0],
                velocity: [0.0; 3],
            },
            Some(prev) => {
                let translation = [
                    cur.translation[0] - prev.translation[0],
                    cur.translation[1] - prev.translation[1],
                    cur.translation[2] - prev.translation[2],
                ];
                let rotation = quat_mul(&quat_conj(&prev.rotation), &cur.rotation);
                let velocity = if dt > 0.0 {
                    [
                        translation[0] / dt,
                        translation[1] / dt,
                        translation[2] / dt,
                    ]
                } else {
                    [0.0; 3]
                };
                MotionDelta {
                    translation,
                    rotation,
                    velocity,
                }
            }
        };
        self.prev = Some(cur);

        let mut out = pose.clone();
        out.set_joint(
            self.root_joint,
            JointTrs {
                translation: [0.0; 3],
                rotation: cur.rotation,
                scale: cur.scale,
            },
        )?;
        Ok((out, delta))
    }
}

fn quat_conj(q: &[f32; 4]) -> [f32; 4] {
    [-q[0], -q[1], -q[2], q[3]]
}

fn quat_mul(a: &[f32; 4], b: &[f32; 4]) -> [f32; 4] {
    let (ax, ay, az, aw) = (a[0], a[1], a[2], a[3]);
    let (bx, by, bz, bw) = (b[0], b[1], b[2], b[3]);
    let q = [
        aw * bx + ax * bw + ay * bz - az * by,
        aw * by + ay * bw + az * bx - ax * bz,
        aw * bz + az * bw + ax * by - ay * bx,
        aw * bw - ax * bx - ay * by - az * bz,
    ];
    let len = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    if len > 0.0 && len.is_finite() {
        [q[0] / len, q[1] / len, q[2] / len, q[3] / len]
    } else {
        [0.0, 0.0, 0.0, 1.0]
    }
}
