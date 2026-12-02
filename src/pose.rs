//! [`Pose`] —— 一帧局部 TRS 快照。
//!
//! 内部按 ozz 的 SoA 形态存放（4 骨一组 40 f32：t.x[4] t.y[4] t.z[4]
//! r.x[4] r.y[4] r.z[4] r.w[4] s.x[4] s.y[4] s.z[4]），这样采样 / 混合 /
//! 局部转模型全程不需要转置。想按骨读写走 [`Pose::joint`] / [`Pose::set_joint`]，
//! 想整块导出走 [`Pose::to_locals`]（AoS，每骨 10 个数）。
//!
//! **不带 `Skeleton`**：只记 `n_joints` + 骨架指纹 `skel_id`，合法性由
//! `Skeleton::check(pose)` 检查；所有吃骨架的入口都会先查。

use ozz_animation_rs::SoaTransform;

use crate::{Error, Result, Skeleton};

/// 单骨局部变换（AoS 视图，[tx,ty,tz, rx,ry,rz,rw, sx,sy,sz] 的语义）。
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JointTrs {
    pub translation: [f32; 3],
    /// `[x, y, z, w]`，单位四元数
    pub rotation: [f32; 4],
    pub scale: [f32; 3],
}

impl JointTrs {
    pub const IDENTITY: JointTrs = JointTrs {
        translation: [0.0; 3],
        rotation: [0.0, 0.0, 0.0, 1.0],
        scale: [1.0; 3],
    };

    /// 从平铺的 10 个数构造（t3 r4 s3）。
    pub fn from_slice(v: &[f32]) -> JointTrs {
        JointTrs {
            translation: [v[0], v[1], v[2]],
            rotation: [v[3], v[4], v[5], v[6]],
            scale: [v[7], v[8], v[9]],
        }
    }

    /// 平铺成 10 个数。
    pub fn to_array(self) -> [f32; 10] {
        [
            self.translation[0],
            self.translation[1],
            self.translation[2],
            self.rotation[0],
            self.rotation[1],
            self.rotation[2],
            self.rotation[3],
            self.scale[0],
            self.scale[1],
            self.scale[2],
        ]
    }
}

impl Default for JointTrs {
    fn default() -> Self {
        JointTrs::IDENTITY
    }
}

/// 一帧局部 TRS 快照。
#[derive(Clone, Debug)]
pub struct Pose {
    n_joints: usize,
    skel_id: u64,
    locals: Vec<SoaTransform>,
}

impl Pose {
    /// 全单位姿态（骨数 + 骨架指纹决定归属）。
    pub fn identity(n_joints: usize, skel_id: u64) -> Pose {
        Pose {
            n_joints,
            skel_id,
            locals: vec![SoaTransform::IDENTITY; n_joints.div_ceil(4)],
        }
    }

    pub fn n_joints(&self) -> usize {
        self.n_joints
    }

    pub fn skel_id(&self) -> u64 {
        self.skel_id
    }

    pub fn num_soa_joints(&self) -> usize {
        self.locals.len()
    }

    /// 按骨索引读局部 TRS。
    pub fn joint(&self, i: usize) -> Result<JointTrs> {
        if i >= self.n_joints {
            return Err(Error::JointOutOfRange {
                joint: i,
                n_joints: self.n_joints,
            });
        }
        let g = i / 4;
        let k = i % 4;
        let t = &self.locals[g];
        Ok(JointTrs {
            translation: [t.translation.x[k], t.translation.y[k], t.translation.z[k]],
            rotation: [t.rotation.x[k], t.rotation.y[k], t.rotation.z[k], t.rotation.w[k]],
            scale: [t.scale.x[k], t.scale.y[k], t.scale.z[k]],
        })
    }

    /// 按骨索引写局部 TRS。
    pub fn set_joint(&mut self, i: usize, trs: JointTrs) -> Result<()> {
        if i >= self.n_joints {
            return Err(Error::JointOutOfRange {
                joint: i,
                n_joints: self.n_joints,
            });
        }
        let g = i / 4;
        let k = i % 4;
        let t = &mut self.locals[g];
        t.translation.x[k] = trs.translation[0];
        t.translation.y[k] = trs.translation[1];
        t.translation.z[k] = trs.translation[2];
        t.rotation.x[k] = trs.rotation[0];
        t.rotation.y[k] = trs.rotation[1];
        t.rotation.z[k] = trs.rotation[2];
        t.rotation.w[k] = trs.rotation[3];
        t.scale.x[k] = trs.scale[0];
        t.scale.y[k] = trs.scale[1];
        t.scale.z[k] = trs.scale[2];
        Ok(())
    }

    /// 整份拷贝（`out=` 复用时的写入口，不累加）。
    pub fn copy_from(&mut self, other: &Pose) -> Result<()> {
        if self.n_joints != other.n_joints {
            return Err(Error::JointCountMismatch {
                expected: self.n_joints,
                got: other.n_joints,
            });
        }
        if self.skel_id != other.skel_id {
            return Err(Error::SkeletonMismatch {
                expected: self.skel_id,
                got: other.skel_id,
            });
        }
        self.locals.copy_from_slice(&other.locals);
        Ok(())
    }

    /// 导出 AoS：每骨 10 个数 `[tx,ty,tz, rx,ry,rz,rw, sx,sy,sz]`。
    pub fn to_locals(&self) -> Vec<f32> {
        let mut out = Vec::with_capacity(self.n_joints * 10);
        for i in 0..self.n_joints {
            out.extend_from_slice(&self.joint(i).expect("索引已由 n_joints 保证").to_array());
        }
        out
    }

    /// 从 AoS 平铺数据建 Pose（与 [`Pose::to_locals`] 对称）。
    pub fn from_locals(skel: &Skeleton, data: &[f32]) -> Result<Pose> {
        let n = skel.num_joints();
        if data.len() != n * 10 {
            return Err(Error::InvalidLocals {
                len: data.len(),
                n_joints: n,
            });
        }
        let mut pose = Pose::identity(n, skel.id());
        for i in 0..n {
            pose.set_joint(i, JointTrs::from_slice(&data[i * 10..(i + 1) * 10]))?;
        }
        Ok(pose)
    }

    pub(crate) fn locals(&self) -> &[SoaTransform] {
        &self.locals
    }

    pub(crate) fn locals_mut(&mut self) -> &mut [SoaTransform] {
        &mut self.locals
    }
}
