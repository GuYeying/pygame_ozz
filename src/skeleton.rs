//! [`Skeleton`] —— 骨架锚点：骨名 / 父索引 / rest pose / 合法性检查 / 蒙皮求值。

use std::sync::Arc;

use glam::Mat4;
use ozz_animation_rs::{Archive, LocalToModelJob, Skeleton as OzzSkeleton, SoaTransform};

use crate::{build, Error, Mask, Pose, Result};

/// 骨架（ozz `Skeleton` 的句柄化封装）。
///
/// 一切"这撮 Pose 属于哪副骨架"的判断都落在 [`Skeleton::id`]（骨名序列 +
/// 父索引的稳定哈希）上：改名 / 重排会变，rest 数值微调不会变。
pub struct Skeleton {
    inner: Arc<OzzSkeleton>,
    id: u64,
    names: Vec<String>,
    parents: Vec<i16>,
    rest: Vec<SoaTransform>,
}

impl std::fmt::Debug for Skeleton {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Skeleton(<{} joints, id {:#018x}>)", self.names.len(), self.id)
    }
}

impl Skeleton {
    /// 从 ozz skeleton archive 字节构建。
    pub fn from_bytes(bytes: &[u8]) -> Result<Self> {
        let mut archive = Archive::from_slice(bytes)?;
        let inner = OzzSkeleton::from_archive(&mut archive)?;
        Ok(Self::from_ozz(inner))
    }

    /// 从 modelparse 的 `mesh()["bones"]` 形态构建（每项 name/parent/t/r/s，父在子前）。
    pub fn from_bones(bones: &[build::Joint]) -> Result<Self> {
        let bytes = build::skeleton_bytes(bones).ok_or(Error::Empty)?;
        Self::from_bytes(&bytes)
    }

    fn from_ozz(inner: OzzSkeleton) -> Self {
        let n = inner.num_joints();
        let names: Vec<String> = (0..n)
            .map(|i| inner.name_by_joint(i as i16).unwrap_or("").to_owned())
            .collect();
        let parents = inner.joint_parents().to_vec();
        let rest = inner.joint_rest_poses().to_vec();
        let id = fingerprint(&names, &parents);
        Skeleton {
            inner: Arc::new(inner),
            id,
            names,
            parents,
            rest,
        }
    }

    pub fn num_joints(&self) -> usize {
        self.inner.num_joints()
    }

    pub fn num_soa_joints(&self) -> usize {
        self.inner.num_soa_joints()
    }

    /// 骨名表（按骨索引，长度 = `num_joints()`）。
    pub fn joint_names(&self) -> &[String] {
        &self.names
    }

    /// 父索引表（根 = -1）。
    pub fn joint_parents(&self) -> &[i16] {
        &self.parents
    }

    /// 骨架指纹：骨名序列 + 父索引的稳定哈希。
    pub fn id(&self) -> u64 {
        self.id
    }

    /// 按骨名找索引。
    pub fn joint_index(&self, name: &str) -> Option<usize> {
        self.inner.joint_by_name(name).map(|i| i as usize)
    }

    /// rest pose 快照（每次调用拷一份 560 f32 量级的缓冲；建一次整栈复用）。
    pub fn rest_pose(&self) -> Pose {
        let mut pose = Pose::identity(self.num_joints(), self.id);
        pose.locals_mut().copy_from_slice(&self.rest);
        pose
    }

    /// 合法性检查：骨数 + 骨架指纹。
    pub fn check(&self, pose: &Pose) -> Result<()> {
        if pose.n_joints() != self.num_joints() {
            return Err(Error::JointCountMismatch {
                expected: self.num_joints(),
                got: pose.n_joints(),
            });
        }
        if pose.skel_id() != self.id {
            return Err(Error::SkeletonMismatch {
                expected: self.id,
                got: pose.skel_id(),
            });
        }
        Ok(())
    }

    /// 生成空间 Mask：列出的骨权重 1，`feather` 沿骨骼层级向子骨方向做过渡带。
    pub fn mask(&self, names: &[&str], feather: u32) -> Result<Mask> {
        Mask::new(self, names, feather)
    }

    /// 按骨索引生成空间 Mask（语义同 [`Skeleton::mask`]，省掉名字查找）。
    pub fn mask_indices(&self, indices: &[usize], feather: u32) -> Result<Mask> {
        Mask::from_indices(self, indices, feather)
    }

    /// 模型空间矩阵流（每骨 16 f32 列主序）。
    pub fn model_matrices(&self, pose: &Pose) -> Result<Vec<f32>> {
        let models = self.model_matrices_raw(pose)?;
        Ok(models.iter().flat_map(|m| m.to_cols_array()).collect())
    }

    /// 定长矩阵流：不足 `max_bones` 的槽位补单位阵（shader 的骨骼数组是定长）。
    pub fn model_matrices_padded(&self, pose: &Pose, max_bones: usize) -> Result<Vec<f32>> {
        if self.num_joints() > max_bones {
            return Err(Error::MaxBonesExceeded {
                bones: self.num_joints(),
                max_bones,
            });
        }
        let models = self.model_matrices_raw(pose)?;
        let mut out = Vec::with_capacity(max_bones * 16);
        for m in &models {
            out.extend_from_slice(&m.to_cols_array());
        }
        for _ in models.len()..max_bones {
            out.extend_from_slice(&Mat4::IDENTITY.to_cols_array());
        }
        Ok(out)
    }

    /// 关节世界位置（平铺 x, y）。
    pub fn joint_positions_xy(&self, pose: &Pose) -> Result<Vec<f32>> {
        let models = self.model_matrices_raw(pose)?;
        let mut out = Vec::with_capacity(models.len() * 2);
        for m in &models {
            out.push(m.w_axis.x);
            out.push(m.w_axis.y);
        }
        Ok(out)
    }

    /// 关节 xy 包围盒 `(minx, miny, maxx, maxy)`。
    pub fn joint_bounds_xy(&self, pose: &Pose) -> Result<(f32, f32, f32, f32)> {
        let models = self.model_matrices_raw(pose)?;
        let mut it = models.iter();
        let first = it.next().ok_or(Error::Empty)?;
        let (mut minx, mut miny) = (first.w_axis.x, first.w_axis.y);
        let (mut maxx, mut maxy) = (minx, miny);
        for m in it {
            let (x, y) = (m.w_axis.x, m.w_axis.y);
            minx = minx.min(x);
            miny = miny.min(y);
            maxx = maxx.max(x);
            maxy = maxy.max(y);
        }
        Ok((minx, miny, maxx, maxy))
    }

    /// 关节世界基向量（每骨 6 个数：世界位 x,y + x/y 基方向），2D 骨骼绘制用。
    pub fn joint_basis_2d(&self, pose: &Pose) -> Result<Vec<f32>> {
        let models = self.model_matrices_raw(pose)?;
        let mut out = Vec::with_capacity(models.len() * 6);
        for m in &models {
            out.extend_from_slice(&[
                m.w_axis.x, m.w_axis.y, m.x_axis.x, m.x_axis.y, m.y_axis.x, m.y_axis.y,
            ]);
        }
        Ok(out)
    }

    fn model_matrices_raw(&self, pose: &Pose) -> Result<Vec<Mat4>> {
        self.check(pose)?;
        let mut models = vec![Mat4::IDENTITY; self.num_joints()];
        let mut job: LocalToModelJob<&OzzSkeleton, &[SoaTransform], &mut [Mat4]> =
            LocalToModelJob::default();
        job.set_skeleton(self.inner.as_ref());
        job.set_input(pose.locals());
        job.set_output(&mut models);
        job.run()?;
        Ok(models)
    }
}

/// FNV-1a 64：骨名序列 + 父索引。
fn fingerprint(names: &[String], parents: &[i16]) -> u64 {
    const OFFSET: u64 = 0xcbf2_9ce4_8422_2325;
    const PRIME: u64 = 0x0000_0100_0000_01B3;
    let mut h = OFFSET;
    for name in names {
        for b in name.as_bytes() {
            h ^= *b as u64;
            h = h.wrapping_mul(PRIME);
        }
        h ^= 0xff;
        h = h.wrapping_mul(PRIME);
    }
    for p in parents {
        h ^= (*p as u16) as u64;
        h = h.wrapping_mul(PRIME);
    }
    h
}
