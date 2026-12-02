# pygame_ozz

pygamest 生态 3D 骨骼动画适配层——[ozz-animation-rs](https://github.com/SlimeYummy/ozz-animation-rs)（MPL-2.0）的薄封装。

v0.2 起不再有 `Player` 会话：采样、混合、过渡各是一个句柄类型，
状态由调用方持有。

| 类型 | 一件事 |
|---|---|
| `Skeleton` | 骨架资产：骨名/父索引/rest pose/mask/世界矩阵出口 |
| `Clip` | 关键帧资产：时长、轨道数、要不要 loop |
| `Sampler` | 播放开关：`pose(phase) -> Pose`（loop 时相位取模） |
| `Pose` | 一帧局部 TRS（不带骨架，带骨数 + 指纹） |
| `Mask` | 每骨权重（可按子骨羽化） |
| `Layer` | 每帧组装的一层（pose + weight + mask + mode） |
| `Transition` | 权重包络（linear / smoothstep，可反解时间） |
| `MotionExtractor` | 有状态根运动提取 |

混合入口只有两个：`blend`（两层）和 `fold`（N 层，每帧栈式组装）。

## 工具链前置（nightly 专属）

上游使用 `std::simd`（portable_simd）——**要求 nightly rustc**。生态
默认 stable 不受影响：pygamest 侧 feature `ozz` 门控（不入 default），
nightly 宿主构建激活（`cargo +nightly build --features ozz`）。

**激活状态（2026-12-02）**：nightly 采样/混合链 `cargo +nightly test`
17/17 绿、rpy 绑定已接 v0.2 全套、桌面 Python 断言 62/62 绿。

## 用法

```rust
let skel = Skeleton::from_bytes(demo_skeleton_bytes())?;
let clip = Clip::from_bytes(demo_animation_bytes(), &skel, true)?;
let rest = skel.rest_pose();

let mut sa = clip.sampler();
let pose = sa.pose(0.5)?;                 // phase 0..1
let mats = skel.model_matrices(&pose)?;   // 每关节 16 f32 列主
let (x0, y0, x1, y1) = skel.joint_bounds_xy(&pose)?;

// 两层：base 打底，pose 按 w 掺进去；缺额由 rest 连续补齐
let mixed = blend(&rest, &pose, 0.3, &rest, None, BlendMode::Override)?;
// N 层：mask 只盖上半身，下半身保持底
let layers = [Layer::new(&a, 0.6), Layer::new(&b, 0.4).mask(&upper)];
let out = fold(&layers, &rest)?;
```

Python 面（nightly 宿主）：

```python
import pygame_ozz
skel = pygame_ozz.demo_skeleton()
clip = pygame_ozz.demo_clip()
rest = skel.rest_pose()
pose = clip.sampler().pose(0.5)
mats = skel.model_matrices(pose)          # f32 Array，每关节 16 f32 列主
b = skel.joint_bounds_xy(pose)            # (minx, miny, maxx, maxy)
```
