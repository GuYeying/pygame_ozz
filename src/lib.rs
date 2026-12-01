//! pygame_ozz —— 3D 骨骼动画适配层（阶段 4 绑定范式：rapier-starfish-debug
//! 兄弟 crate 同款——上游运行时 + 生态侧薄适配）。
//!
//! 上游 = [ozz-animation-rs](https://github.com/SlimeYummy/ozz-animation-rs)
//! （MPL-2.0，ozz-animation 的 Rust 移植——确定性采样 / 混合 / IK /
//! 蒙皮 job 管线）。**工具链前置：上游使用 std::simd——需 nightly rustc
//! 构建**（生态默认 stable；本 crate 经 pygamest feature `ozz` 门控，
//! nightly 宿主构建激活，stable 默认构建不受影响）。
//!
//! 本 crate 封装一个 [`Player`]（采样→局部→模型矩阵三段 job 的薄会话），
//! 并把 playback 测试资产内嵌为 demo 字节（零资产测试链；资产 MPL-2.0
//! 归属上游仓库）。
//!
//! 渲染接入路径（v1 数据面）：`model_matrices()` = 每关节 16 f32 列主
//! 矩阵流——引擎蒙皮 mesh draw 面落地后接 GPU；v1 为数据出口。

pub mod build;

use glam::Mat4;
use ozz_animation_rs::{
    Animation, LocalToModelJob, SamplingContext, SamplingJob, Skeleton, SoaTransform,
};
use std::io::Cursor;
use std::sync::{Arc, RwLock};

/// demo 骨架（ozz playback 测试资产内嵌——MPL-2.0，归属上游仓库）
pub fn demo_skeleton_bytes() -> &'static [u8] {
    include_bytes!("../assets/skeleton.ozz")
}

/// demo 动画（同上）
pub fn demo_animation_bytes() -> &'static [u8] {
    include_bytes!("../assets/animation.ozz")
}

/// 采样→模型矩阵会话（job 泛型的薄会话化——Python 侧一个对象跑全程）。
pub struct Player {
    skeleton: Arc<Skeleton>,
    animation: Arc<Animation>,
    context: SamplingContext,
    locals: Arc<RwLock<Vec<SoaTransform>>>,
    models: Arc<RwLock<Vec<Mat4>>>,
}

impl Player {
    /// 从 ozz archive 字节构建（skeleton.ozz + animation.ozz）。
    pub fn new(
        skeleton_bytes: &[u8],
        animation_bytes: &[u8],
    ) -> Result<Self, ozz_animation_rs::OzzError> {
        let skeleton = {
            let mut ar = ozz_animation_rs::Archive::new(Cursor::new(skeleton_bytes))?;
            Skeleton::from_archive(&mut ar)?
        };
        let animation = {
            let mut ar = ozz_animation_rs::Archive::new(Cursor::new(animation_bytes))?;
            Animation::from_archive(&mut ar)?
        };
        let num_tracks = animation.num_tracks();
        Ok(Self {
            locals: Arc::new(RwLock::new(vec![
                SoaTransform::default();
                skeleton.num_soa_joints()
            ])),
            models: Arc::new(RwLock::new(vec![Mat4::IDENTITY; skeleton.num_joints()])),
            skeleton: Arc::new(skeleton),
            animation: Arc::new(animation),
            context: SamplingContext::new(num_tracks),
        })
    }

    /// 关节数。
    pub fn num_joints(&self) -> usize {
        self.skeleton.num_joints()
    }

    /// 关节名表（骨序——bimap 反查排序）。
    pub fn joint_names(&self) -> Vec<String> {
        let mut pairs: Vec<(i16, String)> = self
            .skeleton
            .joint_names()
            .iter()
            .map(|(name, idx)| (*idx, name.clone()))
            .collect();
        pairs.sort_by_key(|(idx, _)| *idx);
        pairs.into_iter().map(|(_, name)| name).collect()
    }

    /// 采样（ratio 0..1 归一动画时间）→ 模型矩阵（就地缓存）。
    pub fn sample(&mut self, ratio: f32) -> Result<(), ozz_animation_rs::OzzError> {
        let mut sampling = SamplingJob::default();
        sampling.set_animation(self.animation.clone());
        sampling.set_context(self.context.clone());
        sampling.set_ratio(ratio.clamp(0.0, 1.0));
        sampling.set_output(self.locals.clone());
        sampling.run()?;

        let mut l2m = LocalToModelJob::default();
        l2m.set_skeleton(self.skeleton.clone());
        l2m.set_input(self.locals.clone());
        l2m.set_output(self.models.clone());
        l2m.run()
    }

    /// 模型矩阵流（每关节 16 f32 列主——上一次 sample 的缓存）。
    pub fn model_matrices(&self) -> Vec<f32> {
        self.models
            .read()
            .map(|m| m.iter().flat_map(|x| x.to_cols_array()).collect())
            .unwrap_or_default()
    }

    /// 定长版本的模型矩阵流——GPU 骨骼数组的消费形态：不足 `max_bones`
    /// 的槽位补单位阵，shader 里 `array<mat4x4<f32>, N>` 是定长，调用方
    /// 不用再在脚本里拼单位阵。骨数超过 `max_bones` 直接报错（截断会写出
    /// 静默错画面，不干）。
    pub fn model_matrices_padded(&self, max_bones: usize) -> Result<Vec<f32>, String> {
        let models = self
            .models
            .read()
            .map_err(|_| "模型矩阵锁被占（上一次 sample 还没结束？）".to_owned())?;
        if models.len() > max_bones {
            return Err(format!(
                "骨骼 {} 根超过 max_bones {max_bones}——shader 的骨骼数组装不下",
                models.len()
            ));
        }
        let mut out: Vec<f32> = Vec::with_capacity(max_bones * 16);
        for m in models.iter() {
            out.extend_from_slice(&m.to_cols_array());
        }
        for _ in models.len()..max_bones {
            out.extend_from_slice(&[
                1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0,
            ]);
        }
        Ok(out)
    }

    /// 动画时长（秒）。
    pub fn duration(&self) -> f32 {
        self.animation.duration()
    }

    /// 关节世界位置（xy 平面——上一次 sample 的缓存；骨骼可视化 /
    /// 平面投影 demo 的消费形态）。
    pub fn joint_positions_xy(&self) -> Vec<(f32, f32)> {
        self.models
            .read()
            .map(|m| m.iter().map(|t| (t.w_axis.x, t.w_axis.y)).collect())
            .unwrap_or_default()
    }

    /// 关节世界位置的 xy 包围盒 (minx, miny, maxx, maxy)——上一次 sample
    /// 的缓存。
    ///
    /// 自适应缩放的调用方只要这 4 个数，不必把每个关节搬出去再自己
    /// 求 min/max。关节数组在构造时按单位阵铺好，所以未 sample 时是
    /// (0,0,0,0)（全在原点）——要在 sample() 之后取。None 只在读锁被
    /// 毒化时出现。
    pub fn joint_bounds_xy(&self) -> Option<(f32, f32, f32, f32)> {
        let models = self.models.read().ok()?;
        let mut it = models.iter();
        let first = it.next()?;
        let (mut minx, mut miny) = (first.w_axis.x, first.w_axis.y);
        let (mut maxx, mut maxy) = (minx, miny);
        for t in it {
            let (x, y) = (t.w_axis.x, t.w_axis.y);
            if x < minx {
                minx = x;
            }
            if y < miny {
                miny = y;
            }
            if x > maxx {
                maxx = x;
            }
            if y > maxy {
                maxy = y;
            }
        }
        Some((minx, miny, maxx, maxy))
    }

    /// 父关节索引表（骨序；根 = -1）——骨骼连线段的拓扑。
    pub fn joint_parents(&self) -> Vec<i16> {
        self.skeleton.joint_parents().to_vec()
    }

    /// 关节世界基向量（xy 平面——上一次 sample 的缓存）：每骨
    /// (px, py, rx, ry, ux, uy) = 世界位 + x/y 基方向（含骨变换旋转；
    /// 关节盒体等程序化蒙皮 demo 的消费形态）。
    pub fn joint_basis_2d(&self) -> Vec<(f32, f32, f32, f32, f32, f32)> {
        self.models
            .read()
            .map(|m| {
                m.iter()
                    .map(|t| {
                        (
                            t.w_axis.x, t.w_axis.y,
                            t.x_axis.x, t.x_axis.y,
                            t.y_axis.x, t.y_axis.y,
                        )
                    })
                    .collect()
            })
            .unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn demo_pipeline_samples() {
        let mut p = Player::new(demo_skeleton_bytes(), demo_animation_bytes())
            .expect("demo 资产加载");
        assert!(p.num_joints() > 0, "关节数 > 0");
        assert!(p.duration() > 0.0);
        p.sample(0.0).expect("采样 ratio=0");
        let m0 = p.model_matrices();
        assert_eq!(m0.len(), p.num_joints() * 16);
        assert!(m0.iter().all(|v| v.is_finite()), "矩阵全有限值");
        p.sample(0.5).expect("采样 ratio=0.5");
        assert_eq!(p.model_matrices().len(), m0.len());
    }

    #[test]
    fn joint_names_resolve() {
        let p = Player::new(demo_skeleton_bytes(), demo_animation_bytes()).unwrap();
        let names = p.joint_names();
        assert_eq!(names.len(), p.num_joints());
        assert!(names.iter().all(|n| !n.is_empty()));
    }
}
