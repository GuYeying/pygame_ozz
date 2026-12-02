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

/// Mask 的构造参数。两条老路径（`names` + `feather`、`table` + `default` + `root`）
/// 都在这里合流，落到同一份 `Vec<f32>`。
///
/// 求值顺序：全骨铺 `default` → `root` 子树外归零 → `names` / `indices` 置 1.0 →
/// `feather` 铺过渡带 → `table` 逐骨覆盖（显式值优先于作用域）。
#[derive(Clone, Copy, Debug, Default)]
pub struct MaskSpec<'a> {
    /// 显式列出的骨（按名），置 1.0。
    pub names: &'a [&'a str],
    /// 显式列出的骨（按索引），语义同 `names`，省掉建表时的名字查找。
    pub indices: &'a [usize],
    /// 从 `names` / `indices` 向子骨铺的过渡带层数。
    pub feather: u32,
    /// 逐骨覆盖表，最后写，优先级最高。
    pub table: &'a [(&'a str, f32)],
    /// 所有骨的起始值。
    pub default: f32,
    /// 作用域：只在该骨的子树内保留权重，子树外恒 0。
    pub root: Option<&'a str>,
}

impl Mask {
    /// 按骨名建 Mask。`feather = 0` 是硬边界；`feather = n` 表示向子骨方向
    /// 铺 n 层过渡带（第 d 层权重 `1 - d/(n+1)`）。
    pub fn new(skel: &Skeleton, names: &[&str], feather: u32) -> Result<Mask> {
        Mask::build(
            skel,
            &MaskSpec {
                names,
                feather,
                ..MaskSpec::default()
            },
        )
    }

    /// 按逐骨权重表建 Mask。
    ///
    /// `default` 铺满全骨，`root` 把子树外归零，`table` 最后覆盖——表里的骨
    /// 即使落在 `root` 外也照写，显式值优先于作用域。
    pub fn from_table(
        skel: &Skeleton,
        table: &[(&str, f32)],
        default: f32,
        root: Option<&str>,
    ) -> Result<Mask> {
        Mask::build(
            skel,
            &MaskSpec {
                table,
                default,
                root,
                ..MaskSpec::default()
            },
        )
    }

    /// 按骨索引建 Mask，语义同 [`Mask::new`]，省掉名字查找。
    pub fn from_indices(skel: &Skeleton, indices: &[usize], feather: u32) -> Result<Mask> {
        Mask::build(
            skel,
            &MaskSpec {
                indices,
                feather,
                ..MaskSpec::default()
            },
        )
    }

    /// 统一构造：两条路径合流到这里。
    pub fn build(skel: &Skeleton, spec: &MaskSpec) -> Result<Mask> {
        let n = skel.num_joints();
        let mut weights = vec![spec.default.clamp(0.0, 1.0); n];

        if let Some(r) = spec.root {
            let ri = skel
                .joint_index(r)
                .ok_or_else(|| Error::BoneNotFound(r.to_owned()))?;
            // 父索引恒小于子索引，从 root 正向一遍就能标出整棵子树
            let parents = skel.joint_parents();
            let mut inside = vec![false; n];
            inside[ri] = true;
            for j in (ri + 1)..n {
                let p = parents[j];
                if p >= 0 && inside[p as usize] {
                    inside[j] = true;
                }
            }
            for j in 0..n {
                if !inside[j] {
                    weights[j] = 0.0;
                }
            }
        }

        // 子骨表（父索引恒小于子索引，正向一遍就够）
        let mut children: Vec<Vec<usize>> = vec![Vec::new(); n];
        for (i, p) in skel.joint_parents().iter().enumerate() {
            if *p >= 0 {
                children[*p as usize].push(i);
            }
        }

        let mut seeded = vec![false; n];
        let mut seeds = Vec::with_capacity(spec.names.len() + spec.indices.len());
        for name in spec.names {
            let idx = skel
                .joint_index(name)
                .ok_or_else(|| Error::BoneNotFound((*name).to_owned()))?;
            seeds.push(idx);
            seeded[idx] = true;
            weights[idx] = 1.0;
        }
        for &idx in spec.indices {
            if idx >= n {
                return Err(Error::JointOutOfRange {
                    joint: idx,
                    n_joints: n,
                });
            }
            seeds.push(idx);
            seeded[idx] = true;
            weights[idx] = 1.0;
        }

        if spec.feather > 0 {
            let feather = spec.feather;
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

        for (name, w) in spec.table {
            let i = skel
                .joint_index(name)
                .ok_or_else(|| Error::BoneNotFound((*name).to_owned()))?;
            weights[i] = w.clamp(0.0, 1.0);
        }

        let mut names: Vec<String> = spec.names.iter().map(|s| (*s).to_owned()).collect();
        for &idx in spec.indices {
            let name = skel.joint_names()[idx].clone();
            if !names.iter().any(|n| *n == name) {
                names.push(name);
            }
        }
        for (name, _) in spec.table {
            if !names.iter().any(|n| n == name) {
                names.push((*name).to_owned());
            }
        }

        // 全空 = 一张没有任何骨的 mask，等同没建
        if names.is_empty() && spec.default <= 0.0 {
            return Err(Error::Empty);
        }
        Ok(Mask {
            n_joints: n,
            skel_id: skel.id(),
            names,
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

    /// 就地改一根骨的权重（clamp 到 0..=1）。
    ///
    /// 每帧要动遮罩走这条：不重建、不分配、不查名字。`Mask::build` 是建资产时用的，
    /// 放进帧循环里光那几次 `String` 分配就够呛。
    pub fn set_weight(&mut self, joint: usize, w: f32) -> Result<()> {
        if joint >= self.n_joints {
            return Err(Error::JointOutOfRange {
                joint,
                n_joints: self.n_joints,
            });
        }
        self.weights[joint] = w.clamp(0.0, 1.0);
        Ok(())
    }

    /// 一次改一批骨（按索引），全部写同一个权重。
    pub fn set_weights(&mut self, indices: &[usize], w: f32) -> Result<()> {
        for &j in indices {
            self.set_weight(j, w)?;
        }
        Ok(())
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
