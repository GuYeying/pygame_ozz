//! ozz 资产的**写出**（archive writer）——上游 ozz-animation-rs 只有读侧
//! （`Skeleton::from_archive` / `Animation::from_archive`），要拿 glTF/FBX
//! 里的骨骼动画喂给 ozz 运行时，就得自己按 archive 格式写字节。
//!
//! 格式照读侧逐字节反推，写在本文件头：
//!
//! ```text
//! 文件 = 1 字节端序标记（0=大端, 1=小端）+ 各段
//! 字符串 = NUL 结尾的 UTF-8（Skeleton 用）；Animation 的 name 是 u32 长度 + 裸字节
//!
//! Skeleton（tag "ozz-skeleton" v2）
//!   u32 version=2, u32 num_joints, u32 char_count（读侧忽略）,
//!   num_joints × 关节名(NUL 结尾), num_joints × i16 父索引,
//!   ceil(num_joints/4) × SoaTransform(40 × f32)
//!     SoaTransform = t.x[4] t.y[4] t.z[4]  r.x[4] r.y[4] r.z[4] r.w[4]  s.x[4] s.y[4] s.z[4]
//!
//! Animation（tag "ozz-animation" v7）
//!   f32 duration, u32 num_tracks, u32 name_len,
//!   u32 timepoints_count, u32 translations_count, u32 rotations_count, u32 scales_count,
//!   u32 t_iframe_entries_count, u32 t_iframe_desc_count（写 0 = 无加速表）,
//!   u32 r_iframe_*_count, u32 s_iframe_*_count,
//!   name 裸字节,
//!   f32 timepoints[timepoints_count],
//!   每属性一组（t / r / s 各一遍）：
//!     ratios（timepoints_count <= 255 用 u8，否则 u16）[keys],
//!     previouses u16[keys], iframe_entries u8[0], iframe_desc u32[0],
//!     f32 iframe_interval, 键值[keys]
//! ```
//!
//! 键值压缩：平移/缩放是 IEEE binary16（`Float3Key`）；旋转是 16 位量化
//! 四元数（`QuaternionKey`）——丢掉绝对值最大的分量，剩下三个按
//! `[-√2/2, √2/2]` 映射到 15 位，最大值分量号 2 位、符号 1 位，共 48 位。
//!
//! 这里只写「同一时间点集」的动画：每条轨道键数相同、时间点全一致
//! （glTF 里逐关节通道采样到同一批帧，正是烘焙后的形态），所以
//! `ratios[i] = i % keys`、`previouses[i] = i % keys`。

/// 一个关节：名字、父关节（父必在子之前）、局部静止变换。
#[derive(Debug, Clone)]
pub struct Joint {
    pub name: String,
    pub parent: Option<usize>,
    pub translation: [f32; 3],
    pub rotation: [f32; 4], // [x, y, z, w]
    pub scale: [f32; 3],
}

impl Default for Joint {
    fn default() -> Self {
        Self {
            name: String::new(),
            parent: None,
            translation: [0.0; 3],
            rotation: [0.0, 0.0, 0.0, 1.0],
            scale: [1.0; 3],
        }
    }
}

/// f32 → IEEE binary16（就近取整，溢出到 inf）。
fn f32_to_f16(v: f32) -> u16 {
    if v.is_nan() {
        return 0x7E00;
    }
    let bits = v.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let expo = ((bits >> 23) & 0xFF) as i32;
    let mant = bits & 0x007F_FFFF;

    if expo == 0xFF {
        // inf
        return sign | 0x7C00;
    }
    let e = expo - 127 + 15;
    if e >= 0x1F {
        return sign | 0x7C00; // 溢出
    }
    if e <= 0 {
        // 次正规：补一个隐含位后右移
        if e < -10 {
            return sign;
        }
        let m = mant | 0x0080_0000;
        let shift = (14 - e) as u32;
        let half = m >> shift;
        // 就近取整
        let rem = m & ((1 << shift) - 1);
        let round = (rem > (1 << (shift - 1)))
            || (rem == (1 << (shift - 1)) && (half & 1) == 1);
        return sign | (half as u16 + round as u16);
    }
    let half = ((e as u32) << 10) | (mant >> 13);
    let rem = mant & 0x1FFF;
    let round = (rem > 0x1000) || (rem == 0x1000 && (half & 1) == 1);
    sign | (half as u16 + round as u16)
}

/// 单位四元数 → ozz 的 16 位量化（3 × 15 位 + 最大分量号 2 位 + 符号 1 位）。
fn quat_key(q: [f32; 4]) -> [u16; 3] {
    const SCALE: f32 = std::f32::consts::SQRT_2 / 32767.0;
    const OFFSET: f32 = -std::f32::consts::SQRT_2 / 2.0;

    // 归一，避免源数据带微小误差
    let len = (q[0] * q[0] + q[1] * q[1] + q[2] * q[2] + q[3] * q[3]).sqrt();
    let mut v = if len > 0.0 && len.is_finite() {
        [q[0] / len, q[1] / len, q[2] / len, q[3] / len]
    } else {
        [0.0, 0.0, 0.0, 1.0]
    };

    // 最大绝对值分量（读侧 MAPPING 表把 2 和 3 都当 w 位，用 3 表示 w 所在槽）
    let mut largest = 0usize;
    let mut best = v[0].abs();
    for (i, c) in v.iter().enumerate().skip(1) {
        if c.abs() > best {
            best = c.abs();
            largest = i;
        }
    }
    // 最大分量号 + 它的符号（读侧 sign=1 表示最大分量为负）；其余三个分量
    // 按原符号量化，不能整体取反——读侧只按 sign 还原最大分量那一位。
    let sign = v[largest] < 0.0;

    let quant = |c: f32| -> u16 {
        let k = ((c - OFFSET) / SCALE).round();
        k.clamp(0.0, 32767.0) as u16
    };
    let rest: Vec<u16> = (0..4)
        .filter(|&i| i != largest)
        .map(|i| quant(v[i]))
        .collect();

    // 读侧 MAPPING：largest=3（w）时映射 [0,1,2,0]，即 w 槽从第 4 个 key 读，
    // 其余三个依次；largest=0/1 时重复读第 1 个 key（那一格被丢弃）。
    let p0 = rest[0];
    let p1 = rest[1];
    let p2 = rest[2];
    let k2 = (p2 << 1) | ((p1 >> 14) & 1);
    let k1 = ((p0 >> 13) & 0x3) | ((p1 & 0x1FFF) << 2) | (((p1 >> 13) & 0x1) << 15);
    let k0 = ((p0 & 0x1FFF) << 3) | ((sign as u16) << 2) | largest as u16;
    [k0, k1, k2]
}

/// IEEE binary16 → f32（与上游 `math::f16_to_f32` 同语义，测试与自检用）。
pub(crate) fn f16_to_f32(n: u16) -> f32 {
    let sign = (n & 0x8000) as u32;
    let expo = (n & 0x7C00) as u32;
    if expo == 0x7C00 {
        let base = (n & 0x03FF) as u32;
        if base != 0 {
            return f32::NAN;
        }
        return if sign == 0x8000 {
            f32::NEG_INFINITY
        } else {
            f32::INFINITY
        };
    }
    let expmant = (n & 0x7FFF) as u32;
    let magic = f32::from_bits((254 - 15) << 23);
    let shifted = f32::from_bits(expmant << 13);
    let scaled = (shifted * magic).to_bits();
    f32::from_bits((sign << 16) | scaled)
}

/// 16 位量化四元数 → [x, y, z, w]（与上游 `QuaternionKey::decompress` 同语义）。
pub(crate) fn quat_key_decompress(k: [u16; 3]) -> [f32; 4] {
    const SCALE: f32 = std::f32::consts::SQRT_2 / 32767.0;
    const OFFSET: f32 = -std::f32::consts::SQRT_2 / 2.0;

    let packed: u32 = ((k[0] as u32) >> 3) | ((k[1] as u32) << 13) | ((k[2] as u32) << 29);
    let largest = (k[0] & 0x3) as usize;
    let sign = (k[0] >> 2) & 0x1;
    let value = [packed & 0x7FFF, (packed >> 15) & 0x7FFF, (k[2] as u32) >> 1];

    const MAPPING: [[usize; 4]; 4] = [[0, 0, 1, 2], [0, 0, 1, 2], [0, 1, 0, 2], [0, 1, 2, 0]];
    let mask = MAPPING[largest];
    let mut cpnt = [0.0f32; 4];
    for (i, &m) in mask.iter().enumerate() {
        cpnt[i] = SCALE * (value[m] as f32) + OFFSET;
    }
    cpnt[largest] = 0.0;
    let dot: f32 = cpnt.iter().map(|c| c * c).sum();
    let w = (1.0 - dot).max(0.0).sqrt();
    cpnt[largest] = if sign == 0 { w } else { -w };
    cpnt
}

fn push_str0(out: &mut Vec<u8>, s: &str) {    out.extend_from_slice(s.as_bytes());
    out.push(0);
}

fn push_u16(out: &mut Vec<u8>, v: u16) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_i16(out: &mut Vec<u8>, v: i16) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_u32(out: &mut Vec<u8>, v: u32) {
    out.extend_from_slice(&v.to_le_bytes());
}

fn push_f32(out: &mut Vec<u8>, v: f32) {
    out.extend_from_slice(&v.to_le_bytes());
}

/// 关节名去重（ozz 读侧要求名字唯一，重名会 InvalidResource）。
fn unique_names(joints: &[Joint]) -> Vec<String> {
    let mut seen = std::collections::HashSet::new();
    joints
        .iter()
        .enumerate()
        .map(|(i, j)| {
            let base = if j.name.is_empty() {
                format!("joint{i}")
            } else {
                j.name.clone()
            };
            let mut name = base.clone();
            let mut n = 1;
            while !seen.insert(name.clone()) {
                name = format!("{base}_{n}");
                n += 1;
            }
            name
        })
        .collect()
}

/// 写骨架资产（可直接喂 `Skeleton::from_bytes`）。
///
/// 父索引必须是 `Some(p)` 且 `p < 索引`（父在子前），否则返回 None。
#[must_use]
pub fn skeleton_bytes(joints: &[Joint]) -> Option<Vec<u8>> {
    if joints.is_empty() || joints.len() > i16::MAX as usize {
        return None;
    }
    if joints
        .iter()
        .enumerate()
        .any(|(i, j)| j.parent.is_some_and(|p| p >= i || p >= joints.len()))
    {
        return None;
    }

    let names = unique_names(joints);
    let mut out = Vec::with_capacity(4096);
    out.push(1); // 小端
    push_str0(&mut out, "ozz-skeleton");
    push_u32(&mut out, 2);

    push_u32(&mut out, joints.len() as u32);
    let char_count: usize = names.iter().map(|n| n.len() + 1).sum();
    push_u32(&mut out, char_count as u32);
    for n in &names {
        push_str0(&mut out, n);
    }
    for j in joints {
        push_i16(&mut out, j.parent.map_or(-1, |p| p as i16));
    }

    // SoA 变换：每 4 个关节一组，缺位补单位变换
    let soa = joints.len().div_ceil(4);
    for g in 0..soa {
        let at = |k: usize| -> Joint {
            joints
                .get(g * 4 + k)
                .cloned()
                .unwrap_or_default()
        };
        let js: Vec<Joint> = (0..4).map(at).collect();
        for axis in 0..3 {
            for j in &js {
                push_f32(&mut out, j.translation[axis]);
            }
        }
        for axis in 0..4 {
            for j in &js {
                push_f32(&mut out, j.rotation[axis]);
            }
        }
        for axis in 0..3 {
            for j in &js {
                push_f32(&mut out, j.scale[axis]);
            }
        }
    }
    Some(out)
}

/// 写动画资产。`frames[i]` 是第 i 个时间点上、按关节序的局部变换
/// `[tx,ty,tz, rx,ry,rz,rw, sx,sy,sz]`；所有帧关节数必须一致。
#[must_use]
pub fn animation_bytes(name: &str, times: &[f32], frames: &[Vec<[f32; 10]>]) -> Option<Vec<u8>> {
    if times.len() < 2 || times.len() != frames.len() {
        return None;
    }
    let num_joints = frames[0].len();
    if num_joints == 0 || frames.iter().any(|f| f.len() != num_joints) {
        return None;
    }
    if !times.windows(2).all(|w| w[0] <= w[1]) {
        return None;
    }

    // 轨道补到 4 的倍数：ozz 的键缓存按 SoA 四轨一组，键数不足
    // 2 × 对齐轨数时采样断言会挂（小骨架才会碰上，补位代价为零）
    let padded = num_joints.div_ceil(4) * 4;
    let identity = [0.0f32, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0];
    let mut frames: Vec<Vec<[f32; 10]>> = frames
        .iter()
        .map(|f| {
            let mut f = f.clone();
            f.resize(padded, identity);
            f
        })
        .collect();
    let num_joints = padded;

    // 时间点归一化到 0..1：上游 `sampling_job::key_ratio` 直接拿
    // `timepoints[ratios[at]]` 和 `ratio`（0..1）比大小，中间没有乘时长这一步，
    // 所以存档里的 timepoints 必须是比例值。写秒值会让 ratio=1 只走到动画的第
    // 1 秒（播放快一倍 + 卡在中途）。`duration` 字段仍写真实秒数，供上层算进度。
    let t0 = times[0];
    let duration = times[times.len() - 1] - t0;
    if duration <= 0.0 {
        return None;
    }
    let inv_duration = duration.recip();

    // 四元数半球对齐：ozz 插值是 `SoaQuat::nlerp`（纯 lerp + 归一，无最短路径
    // 判断）。同轨相邻两键若 dot < 0（转了半圈的另一半写法），插值会走长弧、
    // 中途穿过近零长度再归一，姿态表现为"拧"一下。只翻符号不改旋转，静止姿态
    // 完全不变，因此可以无条件做。
    for j in 0..num_joints {
        for f in 1..frames.len() {
            let prev = frames[f - 1][j];
            let mut cur = frames[f][j];
            let dot = prev[3] * cur[3] + prev[4] * cur[4] + prev[5] * cur[5] + prev[6] * cur[6];
            if dot < 0.0 {
                for k in 3..7 {
                    cur[k] = -cur[k];
                }
                frames[f][j] = cur;
            }
        }
    }

    let num_tracks = num_joints as u32;
    let num_keys = (num_joints * times.len()) as u32;
    let name_bytes = name.as_bytes();

    let mut out = Vec::with_capacity(64 * frames.len() * num_joints);
    out.push(1); // 小端
    push_str0(&mut out, "ozz-animation");
    push_u32(&mut out, 7);

    push_f32(&mut out, duration);
    push_u32(&mut out, num_tracks);
    push_u32(&mut out, name_bytes.len() as u32);
    push_u32(&mut out, times.len() as u32); // timepoints_count
    push_u32(&mut out, num_keys); // translations_count
    push_u32(&mut out, num_keys); // rotations_count
    push_u32(&mut out, num_keys); // scales_count
    push_u32(&mut out, 0); // t_iframe_entries_count
    push_u32(&mut out, 0); // t_iframe_desc_count
    push_u32(&mut out, 0); // r_iframe_entries_count
    push_u32(&mut out, 0); // r_iframe_desc_count
    push_u32(&mut out, 0); // s_iframe_entries_count
    push_u32(&mut out, 0); // s_iframe_desc_count

    out.extend_from_slice(name_bytes);
    for t in times {
        push_f32(&mut out, (t - t0) * inv_duration);
    }

    let ratio_u8 = times.len() <= u8::MAX as usize;
    let keys = (num_joints * times.len()) as usize;

    // 每属性三段：ratios / previouses / (空 iframe) + interval + 键值
    for prop in 0..3 {
        for i in 0..keys {
            // 键按「帧优先」交错：p = 帧号 * 轨道数 + 轨道号
            let r = (i / num_joints) as u32;
            if ratio_u8 {
                out.push(r as u8);
            } else {
                push_u16(&mut out, r as u16);
            }
        }
        for i in 0..keys {
            // previouses：同轨上一键的槽号差（帧优先排布恒为轨道数）
            push_u16(&mut out, if i < num_joints as usize { 0 } else { num_joints as u16 });
        }
        push_f32(&mut out, 128.0); // iframe_interval（无 iframe 表，值仅占位）

        // 键值：与 ratios 同序（帧优先交错）
        for f in &frames {
            for j in 0..num_joints {
                let v = f[j];
                match prop {
                    0 => {
                        for k in 0..3 {
                            push_u16(&mut out, f32_to_f16(v[k]));
                        }
                    }
                    1 => {
                        for k in quat_key([v[3], v[4], v[5], v[6]]) {
                            push_u16(&mut out, k);
                        }
                    }
                    _ => {
                        for k in 0..3 {
                            push_u16(&mut out, f32_to_f16(v[7 + k]));
                        }
                    }
                }
            }
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::demo_animation_bytes;
    use ozz_animation_rs::{Animation, Skeleton};

    #[test]
    fn f16_round_trips_common_values() {
        for v in [0.0f32, 1.0, -1.0, 0.5, 2.5, -12.75, 100.0] {
            let half = f32_to_f16(v);
            let back = f16_to_f32(half);
            assert!((back - v).abs() < 1e-2, "{v} -> {half:#06x} -> {back}");
        }
    }

    #[test]
    fn quat_key_round_trips() {
        for q in [
            [0.0f32, 0.0, 0.0, 1.0],
            [0.7071068, 0.0, 0.0, 0.7071068],
            [0.0, 0.7071068, 0.0, 0.7071068],
            [0.0, 0.0, 0.7071068, 0.7071068],
            [0.1826, -0.3651, 0.5477, 0.7303],
            [-0.1826, 0.3651, -0.5477, 0.7303],
            // 最大分量为负（符号位真正起作用）的几组
            [-0.7071068, 0.0, 0.0, -0.7071068],
            [0.0, -0.5, 0.0, -0.8660254],
            [-0.3651, 0.1826, -0.5477, -0.7303],
        ] {
            let k = quat_key(q);
            let back = quat_key_decompress(k);
            for i in 0..4 {
                assert!(
                    (back[i] - q[i]).abs() < 2e-3,
                    "{q:?} -> {k:?} -> {back:?}"
                );
            }
        }
    }

    fn chain_joints() -> Vec<Joint> {
        vec![
            Joint {
                name: "root".into(),
                ..Joint::default()
            },
            Joint {
                name: "mid".into(),
                parent: Some(0),
                translation: [0.0, 1.0, 0.0],
                ..Joint::default()
            },
            Joint {
                name: "tip".into(),
                parent: Some(1),
                translation: [0.0, 1.0, 0.0],
                ..Joint::default()
            },
        ]
    }

    #[test]
    fn skeleton_archive_loads_back() {
        let joints = chain_joints();
        let bytes = skeleton_bytes(&joints).expect("写骨架");
        let mut ar = ozz_animation_rs::Archive::from_slice(&bytes).unwrap();
        let skel = Skeleton::from_archive(&mut ar).expect("读回骨架");
        assert_eq!(skel.num_joints(), 3);
        assert_eq!(skel.joint_parents(), &[-1i16, 0, 1]);
        let rest = skel.joint_rest_pose(1);
        assert!((rest.translation.y - 1.0).abs() < 1e-5);
        assert_eq!(skel.name_by_joint(2), Some("tip"));
    }

    #[test]
    fn animation_archive_loads_back() {
        let joints = chain_joints();
        let skel_bytes = skeleton_bytes(&joints).unwrap();

        // 两帧：中间关节转 0 / 90 度
        let frame = |angle: f32| -> Vec<[f32; 10]> {
            let (s, c) = (angle.to_radians() / 2.0).sin_cos();
            vec![
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
                [0.0, 1.0, 0.0, 0.0, 0.0, s, c, 1.0, 1.0, 1.0],
                [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
            ]
        };
        let times = [0.0f32, 0.5, 1.0];
        let frames = vec![frame(0.0), frame(45.0), frame(90.0)];
        let anim_bytes = animation_bytes("wave", &times, &frames).expect("写动画");

        let mut ar = ozz_animation_rs::Archive::from_slice(&anim_bytes).unwrap();
        let anim = Animation::from_archive(&mut ar).expect("读回动画");
        assert_eq!(anim.num_tracks(), 4); // 轨道补到 4 的倍数
        assert!((anim.duration() - 1.0).abs() < 1e-6);

        let skel = crate::Skeleton::from_bytes(&skel_bytes).unwrap();
        let clip = crate::Clip::from_bytes(&anim_bytes, &skel, false).expect("Clip 构建");
        let mut s = clip.sampler();
        let pose = s.pose(0.0).unwrap();
        let m0 = skel.model_matrices(&pose).unwrap();
        // 末端关节世界位置 = (0, 2, 0)
        assert!((m0[2 * 16 + 13] - 2.0).abs() < 1e-4, "{:?}", &m0[32..48]);
        // 递增采样（缓存顺序前进）：0.25 应在 22.5 度附近
        for (r, deg) in [(0.125f32, 11.25f32), (0.25, 22.5), (0.5, 45.0), (0.75, 67.5)] {
            let m = skel.model_matrices(&s.pose(r).unwrap()).unwrap();
            let (s, c) = (deg.to_radians() / 2.0).sin_cos();
            // 末端位置 = R(z, deg) * (0, 1, 0) + (0, 1, 0)
            let want = (-s * c * 2.0, 1.0 + (c * c - s * s));
            assert!((m[2 * 16 + 12] - want.0).abs() < 2e-2, "r={r} x={} want {}", m[32 + 12], want.0);
            assert!((m[2 * 16 + 13] - want.1).abs() < 2e-2, "r={r} y={} want {}", m[32 + 13], want.1);
        }
        let m1 = skel.model_matrices(&s.pose(1.0).unwrap()).unwrap();
        // 90 度后末端绕 Z 转到 (-1, 1, 0)
        assert!((m1[2 * 16 + 12] + 1.0).abs() < 1e-3, "{:?}", &m1[32..48]);
        assert!((m1[2 * 16 + 13] - 1.0).abs() < 1e-3, "{:?}", &m1[32..48]);
    }

    #[test]
    fn timepoints_are_ratios_not_seconds() {
        // 时长 ≠ 1 秒：ratio=0.5 必须正好取到中点姿态。
        // （timepoints 写秒值时，ratio 只走到动画的第 1 秒，这里会直接暴露）
        let joints = chain_joints();
        let skel_bytes = skeleton_bytes(&joints).unwrap();
        let frame = |y: f32| -> Vec<[f32; 10]> {
            vec![
                [0.0, y, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
                [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
                [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
            ]
        };
        // 4 秒、5 帧，根骨 y 从 0 线性走到 4
        let times = [0.0f32, 1.0, 2.0, 3.0, 4.0];
        let frames: Vec<_> = (0..5).map(|i| frame(i as f32)).collect();
        let anim_bytes = animation_bytes("ramp", &times, &frames).expect("写动画");
        let skel = crate::Skeleton::from_bytes(&skel_bytes).unwrap();
        let clip = crate::Clip::from_bytes(&anim_bytes, &skel, false).expect("Clip 构建");
        let mut s = clip.sampler();
        for (r, want) in [
            (0.0f32, 0.0f32),
            (0.125, 0.5),
            (0.25, 1.0),
            (0.5, 2.0),
            (0.75, 3.0),
            (1.0, 4.0),
        ] {
            let y = skel.model_matrices(&s.pose(r).unwrap()).unwrap()[13];
            assert!((y - want).abs() < 2e-2, "ratio={r} y={y} want {want}");
        }
    }

    #[test]
    fn quat_keys_are_hemisphere_aligned() {
        // 同轨相邻两键符号相反（-q 与 q 是同一旋转）：插值必须走短弧。
        // 90 度绕 Z 的四元数 = (0,0,sin45,cos45)；反号写法 = 四分量全翻。
        let joints = chain_joints();
        let skel_bytes = skeleton_bytes(&joints).unwrap();
        let (s, c) = (90.0f32.to_radians() / 2.0).sin_cos();
        let frame = |q: [f32; 4]| -> Vec<[f32; 10]> {
            vec![
                [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
                [0.0, 1.0, 0.0, q[0], q[1], q[2], q[3], 1.0, 1.0, 1.0],
                [0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0],
            ]
        };
        let times = [0.0f32, 1.0, 2.0];
        let frames = vec![
            frame([0.0, 0.0, 0.0, 1.0]),
            frame([0.0, 0.0, s, c]),
            frame([0.0, 0.0, -s, -c]), // 与上一帧是同一个 90 度
        ];
        let anim_bytes = animation_bytes("flip", &times, &frames).expect("写动画");
        let skel = crate::Skeleton::from_bytes(&skel_bytes).unwrap();
        let clip = crate::Clip::from_bytes(&anim_bytes, &skel, false).expect("Clip 构建");
        let mut s = clip.sampler();
        // 0.25 是 0 度 → 90 度的中点：末端应到 (-sin45, 1+cos45)
        let m = skel.model_matrices(&s.pose(0.25).unwrap()).unwrap();
        let r45 = 45.0f32.to_radians();
        let want = (-r45.sin(), 1.0 + r45.cos());
        assert!(
            (m[2 * 16 + 12] - want.0).abs() < 5e-2 && (m[2 * 16 + 13] - want.1).abs() < 5e-2,
            "r=0.25 应接近 45 度：{:?}",
            &m[32..48]
        );
        // 0.75 落在两个等值键之间：必须仍停在 90 度，不能绕反方向弹开
        let m2 = skel.model_matrices(&s.pose(0.75).unwrap()).unwrap();
        assert!(
            (m2[2 * 16 + 12] + 1.0).abs() < 5e-2 && (m2[2 * 16 + 13] - 1.0).abs() < 5e-2,
            "r=0.75 应仍停在 90 度：{:?}",
            &m2[32..48]
        );
    }

    #[test]
    fn demo_assets_still_load() {
        let _ = demo_animation_bytes();
        let mut ar = ozz_animation_rs::Archive::from_slice(crate::demo_skeleton_bytes()).unwrap();
        let skel = Skeleton::from_archive(&mut ar).unwrap();
        assert!(skel.num_joints() > 0);
    }
}
