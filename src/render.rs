//! 骨骼调试几何（2D 屏域）
//!
//! 骨骼可视化有两档形态，两者的**几何规则**都归这里：
//!
//! - [`joint_quads`] 关节盒体：每个关节一块四边形，沿「父 → 关节」的
//!   骨段方向定向（关节自身基向量随动画旋转剧烈，骨段方向才是可读的
//!   肢体朝向），根关节画正放小方块；
//! - [`joint_bones`] 父子连线：每个非根关节一条线段（屏幕像素整数化，
//!   SDL 骨骼线风格），配合 `pygame.draw.lines` 时代的手感。
//!
//! 本模块只做数值（不依赖任何渲染后端）——缩放居中、定向、取整、可选
//! 变换全在生成期一次烘完，返回扁平数组；绑定层只负责把产物封成 GPU
//! 缓冲。

use glam::{Mat4, Vec4};

/// 关节盒体网格（三角流；每成功成面的关节 4 顶点 2 三角）
#[derive(Debug, Clone, Default)]
pub struct JointQuads {
    /// 顶点位置（xyz 扁平流，屏域单位，z 恒 0）
    pub positions: Vec<[f32; 3]>,
    /// 三角索引（指向 `positions`，按 4 顶点一组）
    pub indices: Vec<u16>,
    /// 成功成面的关节数（父索引越界的关节被跳过）
    pub count: usize,
}

/// 关节盒体（4 顶点 / 关节，2 三角）
///
/// - `joints`：关节世界位 xy（骨骼域）
/// - `parents`：父关节索引（负 = 根）
/// - `scale`：骨骼域 → 屏域缩放
/// - `origin`：屏域中心偏移（缩放后加）
/// - `half_width`：盒体半宽（**屏域单位**——与骨骼缩放解耦，骨骼域随
///   资产变化而盒体粗细应当稳定）
/// - `transform`：可选定位矩阵（在取整前施加于屏域坐标）
///
/// 线段退化（父子同位）按 1e-6 兜底，不会出 NaN。
pub fn joint_quads(
    joints: &[(f32, f32)],
    parents: &[i16],
    scale: f32,
    origin: (f32, f32),
    half_width: f32,
    transform: Option<Mat4>,
) -> JointQuads {
    let map = |x: f32, y: f32| -> [f32; 3] {
        match transform {
            Some(m) => {
                let v = m * Vec4::new(x, y, 0.0, 1.0);
                [v.x, v.y, 0.0]
            }
            None => [x, y, 0.0],
        }
    };
    let pt = |i: usize| {
        (
            joints[i].0 * scale + origin.0,
            joints[i].1 * scale + origin.1,
        )
    };
    let mut positions: Vec<[f32; 3]> = Vec::with_capacity(parents.len() * 4);
    let mut indices: Vec<u16> = Vec::with_capacity(parents.len() * 6);
    let mut count = 0usize;
    for (i, parent) in parents.iter().enumerate() {
        if i >= joints.len() {
            break;
        }
        let (jx, jy) = pt(i);
        let corners: [(f32, f32); 4] = if *parent >= 0 {
            let pi = *parent as usize;
            if pi >= joints.len() {
                continue;
            }
            let (px_, py_) = pt(pi);
            let (dx, dy) = (jx - px_, jy - py_);
            let len = (dx * dx + dy * dy).sqrt().max(1e-6);
            let (dx, dy) = (dx / len, dy / len);
            let (per_x, per_y) = (-dy, dx);
            [
                (jx + per_x * half_width, jy + per_y * half_width),
                (jx - per_x * half_width, jy - per_y * half_width),
                (px_ - per_x * half_width, py_ - per_y * half_width),
                (px_ + per_x * half_width, py_ + per_y * half_width),
            ]
        } else {
            [
                (jx - half_width, jy - half_width),
                (jx + half_width, jy - half_width),
                (jx + half_width, jy + half_width),
                (jx - half_width, jy + half_width),
            ]
        };
        for (cx, cy) in corners {
            positions.push(map(cx, cy));
        }
        let b = (count * 4) as u16;
        indices.extend_from_slice(&[b, b + 1, b + 2, b + 2, b + 3, b]);
        count += 1;
    }
    JointQuads {
        positions,
        indices,
        count,
    }
}

/// 父子骨段（线段端点对；每非根关节一段）
///
/// 屏幕像素**整数化**后再施加 `transform`——骨骼线是调试观感件，像素
/// 对齐的半像素抖动比精度更显眼（i32 化在缩放偏移之后、变换之前，与
/// pygamest 历史行为一致）。
pub fn joint_bones(
    joints: &[(f32, f32)],
    parents: &[i16],
    scale: f32,
    origin: (f32, f32),
    transform: Option<Mat4>,
) -> Vec<[(f32, f32); 2]> {
    let px = |x: f32| (x * scale + origin.0) as i32;
    let py = |y: f32| (y * scale + origin.1) as i32;
    let mut out: Vec<[(f32, f32); 2]> = Vec::with_capacity(parents.len());
    for (i, parent) in parents.iter().enumerate() {
        if *parent < 0 || i >= joints.len() {
            continue;
        }
        let pi = *parent as usize;
        if pi >= joints.len() {
            continue;
        }
        let (jx, jy) = joints[i];
        let (px_, py_) = joints[pi];
        let seg = [
            (px(jx) as f32, py(jy) as f32),
            (px(px_) as f32, py(py_) as f32),
        ];
        let seg = match transform {
            Some(m) => seg.map(|(x, y)| {
                let v = m * Vec4::new(x, y, 0.0, 1.0);
                (v.x, v.y)
            }),
            None => seg,
        };
        out.push(seg);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 三骨链：root(0,0) → mid(10,0) → tip(10,10)
    fn chain() -> (Vec<(f32, f32)>, Vec<i16>) {
        (
            vec![(0.0, 0.0), (10.0, 0.0), (10.0, 10.0)],
            vec![-1, 0, 1],
        )
    }

    #[test]
    fn quads_cover_every_joint() {
        let (pos, parents) = chain();
        let q = joint_quads(&pos, &parents, 2.0, (100.0, 50.0), 3.0, None);
        assert_eq!(q.count, 3);
        assert_eq!(q.positions.len(), 12);
        assert_eq!(q.indices.len(), 18);
        // 索引不得越界
        let n = q.positions.len() as u16;
        assert!(q.indices.iter().all(|&i| i < n));
    }

    #[test]
    fn root_is_axis_aligned_square() {
        let (pos, parents) = chain();
        let q = joint_quads(&pos, &parents, 1.0, (0.0, 0.0), 4.0, None);
        // 根关节：(0,0) ± 4 → 四角
        let mut xs: Vec<f32> = q.positions[0..4].iter().map(|p| p[0]).collect();
        xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        assert_eq!(xs, vec![-4.0, -4.0, 4.0, 4.0]);
    }

    #[test]
    fn child_quad_follows_bone_direction() {
        let (pos, parents) = chain();
        // mid 在 (10,0)，父在原点 → 骨段沿 +x，盒体宽度落在 ±y
        let q = joint_quads(&pos, &parents, 1.0, (0.0, 0.0), 3.0, None);
        let quad = &q.positions[4..8];
        let ys: Vec<f32> = quad.iter().map(|p| p[1]).collect();
        assert!(ys.iter().all(|y| (y.abs() - 3.0).abs() < 1e-5), "{ys:?}");
    }

    #[test]
    fn transform_applies_to_positions() {
        let (pos, parents) = chain();
        let m = Mat4::from_translation(glam::Vec3::new(7.0, -2.0, 0.0));
        let a = joint_quads(&pos, &parents, 1.0, (0.0, 0.0), 2.0, None);
        let b = joint_quads(&pos, &parents, 1.0, (0.0, 0.0), 2.0, Some(m));
        for (p, q) in a.positions.iter().zip(b.positions.iter()) {
            assert!((q[0] - (p[0] + 7.0)).abs() < 1e-5);
            assert!((q[1] - (p[1] - 2.0)).abs() < 1e-5);
        }
    }

    #[test]
    fn missing_parent_is_skipped_without_index_drift() {
        let (mut pos, mut parents) = chain();
        parents.push(9); // 越界父
        pos.push((5.0, 5.0));
        let q = joint_quads(&pos, &parents, 1.0, (0.0, 0.0), 2.0, None);
        assert_eq!(q.count, 3);
        let max = *q.indices.iter().max().unwrap() as usize;
        assert!(max < q.count * 4);
    }

    #[test]
    fn bones_skip_root_and_integralize() {
        let (pos, parents) = chain();
        let segs = joint_bones(&pos, &parents, 3.0, (0.5, 0.5), None);
        assert_eq!(segs.len(), 2);
        // 全是整数值（像素对齐）
        for s in &segs {
            for (x, y) in s {
                assert_eq!(*x, x.round());
                assert_eq!(*y, y.round());
            }
        }
        // 第一段：mid(10,0)*3+0.5 → (30.5→30, 0.5→0) 到 root → (0.5→0, 0.5→0)
        assert_eq!(segs[0], [(30.0, 0.0), (0.0, 0.0)]);
    }
}
