//! [`Mask`] —— 每骨空间权重（只含空间分布，不含时间维度）。

use crate::{Error, Result, Skeleton};

/// 空间权重表：列出的骨权重 1，`feather` 沿骨骼层级向子骨方向做过渡带。
///
/// 建一次永久复用，可跨动画对、跨帧使用。
pub struct Mask {
    n_joints: usize,
    skel_id: u64,
    names: Vec<String>,
    weights: Vec<f32>,
}

impl std::fmt::Debug for Mask {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let on = self.weights.iter().filter(|w| **w > 0.0).count();
        write!(f, "Mask(<{on}/{} joints>)", self.n_joints)
    }
}

impl Mask {
    /// 按骨名建 Mask。`feather = 0` 是硬边界；`feather = n` 表示向子骨方向
    /// 铺 n 层过渡带（第 d 层权重 `1 - d/(n+1)`）。
    pub fn new(skel: &Skeleton, names: &[&str], feather: u32) -> Result<Mask> {
        let n = skel.num_joints();
        let mut weights = vec![0.0f32; n];

        // 子骨表（父索引恒小于子索引，正向一遍就够）
        let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (i, p) in skel.joint_parents().iter().enumerate() {
            if *p >= 0 {
                children[*p as usize].push(i);
            }
        }

        let mut seeded = vec![false; n];
        let mut seeds = Vec::with_capacity(names.len());
        for name in names {
            let idx = skel
                .joint_index(name)
                .ok_or_else(|| Error::BoneNotFound((*name).to_owned()))?;
            seeds.push(idx);
            seeded[idx] = true;
            weights[idx] = 1.0;
        }
        if seeds.is_empty() {
            return Err(Error::Empty);
        }

        if feather > 0 {
            let mut depth = vec![u32::MAX; n];
            let mut frontier = seeds;
            for d in 0..feather {
                let mut next = Vec::new();
                for &i in &frontier {
                    for &c in &children[i] {
                        // 显式列出的骨恒为 1.0，不被过渡带覆盖
                        if seeded[c] || depth[c] <= d + 1 {
                            continue;
                        }
                        depth[c] = d + 1;
                        let w = 1.0 - (d + 1) as f32 / (feather + 1) as f32;
                        weights[c] = weights[c].max(w);
                        next.push(c);
                    }
                }
                if next.is_empty() {
                    break;
                }
                frontier = next;
            }
        }

        Ok(Mask {
            n_joints: n,
            skel_id: skel.id(),
            names: names.iter().map(|s| (*s).to_owned()).collect(),
            weights,
        })
    }

    pub fn n_joints(&self) -> usize {
        self.n_joints
    }

    pub fn skel_id(&self) -> u64 {
        self.skel_id
    }

    /// 显式列出的骨名（调试 / 序列化用）。
    pub fn names(&self) -> &[String] {
        &self.names
    }

    pub fn weight(&self, joint: usize) -> f32 {
        self.weights.get(joint).copied().unwrap_or(0.0)
    }

    pub(crate) fn weights(&self) -> &[f32] {
        &self.weights
    }

    pub(crate) fn check(&self, n_joints: usize, skel_id: u64) -> Result<()> {
        if self.n_joints != n_joints {
            return Err(Error::JointCountMismatch {
                expected: n_joints,
                got: self.n_joints,
            });
        }
        if self.skel_id != skel_id {
            return Err(Error::SkeletonMismatch {
                expected: skel_id,
                got: self.skel_id,
            });
        }
        Ok(())
    }
}
