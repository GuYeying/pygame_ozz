//! 主链单测：权重代数、mask 遮盖、additive 增量、loop 取模、根运动。

use crate::build::Joint;
use crate::*;

fn make_skeleton(n: usize) -> Skeleton {
    let joints: Vec<Joint> = (0..n)
        .map(|i| Joint {
            name: format!("j{i}"),
            parent: if i == 0 { None } else { Some(0) },
            ..Joint::default()
        })
        .collect();
    Skeleton::from_bones(&joints).expect("骨架构建")
}

/// 全骨 flat 平移的姿态。
fn pose_with(skel: &Skeleton, x: f32, y: f32) -> Pose {
    let mut p = Pose::identity(skel.num_joints(), skel.id());
    for i in 0..skel.num_joints() {
        let mut trs = JointTrs::IDENTITY;
        trs.translation = [x + i as f32 * 0.0, y, 0.0];
        p.set_joint(i, trs).unwrap();
    }
    p
}

#[test]
fn blend_two_layers_is_lerp() {
    let skel = make_skeleton(3);
    let rest = skel.rest_pose();
    let a = pose_with(&skel, 0.0, 0.0);
    let b = pose_with(&skel, 10.0, 0.0);
    let out = blend(&a, &b, 0.5, &rest, None, BlendMode::Override).unwrap();
    assert!((out.joint(0).unwrap().translation[0] - 5.0).abs() < 1e-5);
    assert!((out.joint(2).unwrap().translation[0] - 5.0).abs() < 1e-5);

    // w = 0 → 纯 base；w = 1 → 纯本层
    let out0 = blend(&a, &b, 0.0, &rest, None, BlendMode::Override).unwrap();
    assert!(out0.joint(0).unwrap().translation[0].abs() < 1e-6);
    let out1 = blend(&a, &b, 1.0, &rest, None, BlendMode::Override).unwrap();
    assert!((out1.joint(0).unwrap().translation[0] - 10.0).abs() < 1e-5);
}

#[test]
fn mask_covers_only_listed_joints() {
    let skel = make_skeleton(4);
    let rest = skel.rest_pose();
    let a = pose_with(&skel, 0.0, 0.0);
    let b = pose_with(&skel, 10.0, 0.0);
    let mask = skel.mask(&["j0"], 0).unwrap();

    let out = blend(&a, &b, 1.0, &rest, Some(&mask), BlendMode::Override).unwrap();
    assert!((out.joint(0).unwrap().translation[0] - 10.0).abs() < 1e-5, "被盖住的骨取本层");
    assert!(out.joint(1).unwrap().translation[0].abs() < 1e-6, "没盖住的骨仍取 base");
    assert!(out.joint(3).unwrap().translation[0].abs() < 1e-6);
}

#[test]
fn fold_three_layers_uses_absolute_weights() {
    let skel = make_skeleton(2);
    let rest = skel.rest_pose();
    let a = pose_with(&skel, 0.0, 0.0);
    let b = pose_with(&skel, 10.0, 0.0);
    let c = pose_with(&skel, 20.0, 0.0);

    let out = fold(
        &[
            Layer::new(&a, 1.0),
            Layer::new(&b, 0.5),
            Layer::new(&c, 0.5),
        ],
        &rest,
    )
    .unwrap();
    // p = [0.25, 0.25, 0.5] → 0*0.25 + 10*0.25 + 20*0.5 = 12.5
    assert!(
        (out.joint(0).unwrap().translation[0] - 12.5).abs() < 1e-4,
        "got {}",
        out.joint(0).unwrap().translation[0]
    );
}

#[test]
fn additive_layer_uses_rest_as_reference() {
    let skel = make_skeleton(2);
    let rest = skel.rest_pose(); // t = 0
    let base = pose_with(&skel, 1.0, 0.0);
    let add = pose_with(&skel, 3.0, 0.0); // 相对 rest 的增量 = 3

    let out = fold(
        &[Layer::new(&base, 1.0), Layer::new(&add, 0.5).mode(BlendMode::Additive)],
        &rest,
    )
    .unwrap();
    // 1 + 3 * 0.5 = 2.5
    assert!(
        (out.joint(0).unwrap().translation[0] - 2.5).abs() < 1e-4,
        "got {}",
        out.joint(0).unwrap().translation[0]
    );

    // 权重 0 的 additive 层等价于不存在
    let out0 = fold(
        &[Layer::new(&base, 1.0), Layer::new(&add, 0.0).mode(BlendMode::Additive)],
        &rest,
    )
    .unwrap();
    assert!((out0.joint(0).unwrap().translation[0] - 1.0).abs() < 1e-4);
}

#[test]
fn fold_rest_fills_uncovered_weight() {
    // 只有半身层：没盖到的骨应落在 rest 上，而不是留在某个"底"
    let skel = make_skeleton(3);
    let rest = skel.rest_pose();
    let b = pose_with(&skel, 10.0, 0.0);
    let mask = skel.mask(&["j0"], 0).unwrap();

    let out = fold(&[Layer::new(&b, 1.0).mask(&mask)], &rest).unwrap();
    assert!((out.joint(0).unwrap().translation[0] - 10.0).abs() < 1e-5);
    assert!(out.joint(1).unwrap().translation[0].abs() < 1e-6, "缺额补 rest");
}

#[test]
fn fold_deficit_falls_into_base_layer() {
    // 两层各 0.5：缺额兜给第 0 层，结果就是纯净的 0.5/0.5，不掺 rest
    let skel = make_skeleton(2);
    let rest = skel.rest_pose();
    let a = pose_with(&skel, 0.0, 0.0);
    let b = pose_with(&skel, 10.0, 0.0);
    let out = fold(&[Layer::new(&a, 0.5), Layer::new(&b, 0.5)], &rest).unwrap();
    assert!((out.joint(0).unwrap().translation[0] - 5.0).abs() < 1e-4);

    // 底层带 mask：mask 外的骨仍然回 rest，不被底层拽走
    let mask = skel.mask(&["j0"], 0).unwrap();
    let out = fold(&[Layer::new(&b, 1.0).mask(&mask)], &rest).unwrap();
    assert!((out.joint(0).unwrap().translation[0] - 10.0).abs() < 1e-4);
    assert!(out.joint(1).unwrap().translation[0].abs() < 1e-6, "mask 外回 rest");
}

#[test]
fn skeleton_mismatch_is_rejected() {
    let skel_a = make_skeleton(3);
    let skel_b = {
        let joints: Vec<Joint> = (0..3)
            .map(|i| Joint {
                name: format!("other{i}"),
                parent: if i == 0 { None } else { Some(0) },
                ..Joint::default()
            })
            .collect();
        Skeleton::from_bones(&joints).unwrap()
    };
    let rest = skel_a.rest_pose();
    let a = pose_with(&skel_a, 0.0, 0.0);
    let b = pose_with(&skel_b, 1.0, 0.0);
    let err = blend(&a, &b, 0.5, &rest, None, BlendMode::Override).unwrap_err();
    match err {
        Error::SkeletonMismatch { .. } => {}
        other => panic!("应报骨架指纹不一致，得到 {other:?}"),
    }
}

fn make_clip(skel: &Skeleton, looped: bool) -> Clip {
    // 3 帧：j0 的 x = 0 / 1 / 2
    let n = skel.num_joints();
    let times = [0.0f32, 1.0, 2.0];
    let mut locals = Vec::new();
    for f in 0..3 {
        for j in 0..n {
            let mut trs = JointTrs::IDENTITY;
            if j == 0 {
                trs.translation = [f as f32, 0.0, 0.0];
            }
            locals.extend_from_slice(&trs.to_array());
        }
    }
    Clip::from_samples(skel, "test", &times, &locals, looped).expect("Clip 构建")
}

#[test]
fn loop_phase_wraps_and_clamps() {
    let skel = make_skeleton(2);
    let clip = make_clip(&skel, true);
    let mut s = clip.sampler();
    let p25 = s.pose(0.25).unwrap().joint(0).unwrap().translation[0];
    let p125 = s.pose(1.25).unwrap().joint(0).unwrap().translation[0];
    assert!((p25 - 0.5).abs() < 2e-2, "phase 0.25 → 0.5，得 {p25}");
    assert!((p125 - p25).abs() < 1e-4, "loop 时 1.25 应等于 0.25");

    let mut c = clip;
    c.set_loop(false);
    let mut s2 = c.sampler();
    let p2 = s2.pose(1.5).unwrap().joint(0).unwrap().translation[0];
    assert!((p2 - 2.0).abs() < 2e-2, "不 loop 时 clamp 到末帧，得 {p2}");
}

#[test]
fn motion_extractor_accumulates_delta() {
    let skel = make_skeleton(2);
    let mut mx = MotionExtractor::new(0);
    let p1 = pose_with(&skel, 1.0, 0.0);
    let (out1, d1) = mx.extract(&p1, 0.5).unwrap();
    assert_eq!(d1.translation, [0.0, 0.0, 0.0], "第一帧无上一帧，增量为 0");
    assert_eq!(out1.joint(0).unwrap().translation, [0.0, 0.0, 0.0], "输出根平移归零");

    let p2 = pose_with(&skel, 2.0, 0.0);
    let (_, d2) = mx.extract(&p2, 0.5).unwrap();
    assert!((d2.translation[0] - 1.0).abs() < 1e-6);
    assert!((d2.velocity[0] - 2.0).abs() < 1e-6);

    mx.reset();
    let (_, d3) = mx.extract(&p2, 0.5).unwrap();
    assert_eq!(d3.translation, [0.0, 0.0, 0.0], "reset 后重新开始");
}

#[test]
fn transition_smoothstep_inverts() {
    let t = Transition::new(0.2, Curve::Smoothstep);
    for w in [0.0f32, 0.25, 0.5, 0.75, 1.0] {
        let e = t.elapsed_for(w);
        let back = t.step(e);
        assert!((back - w).abs() < 1e-4, "w={w} 反解回来是 {back}");
    }
    let mut st = TransitionState::new();
    assert_eq!(t.advance(&mut st, 0.1), 0.5);
    assert_eq!(t.advance(&mut st, 0.1), 1.0);
}

#[test]
fn mask_feather_ramps_down_the_hierarchy() {
    // 链式骨架 j0 → j1 → j2
    let joints: Vec<Joint> = (0..3)
        .map(|i| Joint {
            name: format!("j{i}"),
            parent: if i == 0 { None } else { Some(i - 1) },
            ..Joint::default()
        })
        .collect();
    let skel = Skeleton::from_bones(&joints).unwrap();
    let mask = skel.mask(&["j0"], 2).unwrap();
    assert!((mask.weight(0) - 1.0).abs() < 1e-6);
    assert!((mask.weight(1) - (1.0 - 1.0 / 3.0)).abs() < 1e-6);
    assert!((mask.weight(2) - (1.0 - 2.0 / 3.0)).abs() < 1e-6);
}

/// 分叉骨架：j0 → {j1 → j2, j3}
fn make_fork_skeleton() -> Skeleton {
    let parents = [None, Some(0), Some(1), Some(0)];
    let joints: Vec<Joint> = parents
        .iter()
        .enumerate()
        .map(|(i, p)| Joint {
            name: format!("j{i}"),
            parent: *p,
            ..Joint::default()
        })
        .collect();
    Skeleton::from_bones(&joints).unwrap()
}

#[test]
fn mask_from_table_uses_default_outside_the_overrides() {
    let skel = make_skeleton(4);
    let mask = Mask::from_table(&skel, &[("j1", 1.0)], 0.5, None).unwrap();
    assert!((mask.weight(0) - 0.5).abs() < 1e-6, "没覆盖的骨取 default");
    assert!((mask.weight(1) - 1.0).abs() < 1e-6, "表里的骨取表值");
    assert!((mask.weight(2) - 0.5).abs() < 1e-6);
    assert!((mask.weight(3) - 0.5).abs() < 1e-6);

    // 超界值被 clamp
    let mask = Mask::from_table(&skel, &[("j0", 3.0)], 0.0, None).unwrap();
    assert!((mask.weight(0) - 1.0).abs() < 1e-6);
}

#[test]
fn mask_from_table_root_limits_default_scope() {
    let skel = make_fork_skeleton();
    // j1 子树 = {j1, j2}；j0 和 j3 在树外
    let mask = Mask::from_table(&skel, &[], 1.0, Some("j1")).unwrap();
    assert!(mask.weight(0).abs() < 1e-6, "root 自身之上归零");
    assert!((mask.weight(1) - 1.0).abs() < 1e-6);
    assert!((mask.weight(2) - 1.0).abs() < 1e-6);
    assert!(mask.weight(3).abs() < 1e-6, "旁支归零");

    // 显式值优先于作用域：root 外的骨也能写进来
    let mask = Mask::from_table(&skel, &[("j3", 0.4)], 1.0, Some("j1")).unwrap();
    assert!((mask.weight(3) - 0.4).abs() < 1e-6);
    assert!((mask.weight(1) - 1.0).abs() < 1e-6);

    // root 不存在时报错
    assert!(Mask::from_table(&skel, &[], 1.0, Some("nope")).is_err());
    // 表里的骨不存在时报错
    assert!(Mask::from_table(&skel, &[("nope", 1.0)], 1.0, None).is_err());
}

#[test]
fn mask_by_index_matches_mask_by_name() {
    let skel = make_fork_skeleton();
    let by_name = skel.mask(&["j0"], 2).unwrap();
    let by_idx = skel.mask_indices(&[0], 2).unwrap();
    for j in 0..skel.num_joints() {
        assert!(
            (by_name.weight(j) - by_idx.weight(j)).abs() < 1e-6,
            "第 {j} 根权重不一致：{} vs {}",
            by_name.weight(j),
            by_idx.weight(j)
        );
    }
    // 索引越界要报错
    assert!(skel.mask_indices(&[9], 0).is_err());
}

#[test]
fn mask_set_weight_is_in_place() {
    let skel = make_fork_skeleton();
    let mut mask = Mask::from_table(&skel, &[], 1.0, None).unwrap();
    mask.set_weight(3, 0.25).unwrap();
    assert!((mask.weight(3) - 0.25).abs() < 1e-6, "就地改权重");
    assert!((mask.weight(0) - 1.0).abs() < 1e-6, "别的骨不受影响");

    mask.set_weights(&[0, 1], 0.0).unwrap();
    assert!(mask.weight(0).abs() < 1e-6);
    assert!(mask.weight(1).abs() < 1e-6);

    // 超界值与越界索引
    mask.set_weight(2, 5.0).unwrap();
    assert!((mask.weight(2) - 1.0).abs() < 1e-6, "clamp 到 1");
    assert!(mask.set_weight(9, 0.5).is_err());
}

#[test]
fn sampler_advance_walks_the_time_line() {
    let skel = make_skeleton(2);
    let clip = make_clip(&skel, true);      // 2 秒、循环
    let mut s = clip.sampler();
    assert_eq!(s.phase(), 0.0);

    // 半秒 → 相位 0.25
    let p = s.advance(0.5);
    assert!((p - 0.25).abs() < 1e-6, "0.5s / 2s = 0.25，得 {p}");
    assert!((s.time() - 0.5).abs() < 1e-6);

    // 超过一圈要绕回
    let p = s.advance(2.0);
    assert!((p - 0.25).abs() < 1e-6, "2.5s 应绕回 0.25，得 {p}");

    // 倒放
    s.seek(0.5);
    s.set_speed(-1.0);
    let p = s.advance(0.25);
    assert!((p - 0.125).abs() < 1e-6, "倒放 0.25s → 0.125，得 {p}");
    assert!(!s.finished(), "循环动画永远不算播完");

    // seek_phase 与 phase 对称
    s.set_speed(1.0);
    s.seek_phase(0.5);
    assert!((s.time() - 1.0).abs() < 1e-6);
}

#[test]
fn sampler_finished_only_for_clamped_clips() {
    let skel = make_skeleton(2);
    let clip = make_clip(&skel, false);     // 2 秒、不循环
    let mut s = clip.sampler();
    assert!(!s.finished(), "还没开始");
    s.advance(1.5);
    assert!(!s.finished(), "1.5s 还没到头");
    s.advance(1.0);
    assert!(s.finished(), "越过 2s 应标记播完");
    assert!((s.time() - 2.0).abs() < 1e-6, "非循环 clamp 到时长");

    s.reset();
    assert!(!s.finished());
    assert_eq!(s.time(), 0.0);
}
