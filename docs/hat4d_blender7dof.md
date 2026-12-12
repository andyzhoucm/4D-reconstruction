# 通用 HAT-4D + Blender 7DoF 入口

项目主入口是 `scripts/hat4d_blender7dof.py`。它不包含案例名称、视频路径或固定对象数量。每个案例只需要生成一个 manifest，列出对象的 HAT/SAM3D 对齐网格、固定参考对象、可选接触对和输出目录。

```bash
cd /root/4D_reconstruction
tools/blender/blender -b --python scripts/hat4d_blender7dof.py -- \
  --manifest experiments/<case>/blender7dof.json
```

每个 moving object 使用独立 7DoF：`translation xyz + axis-angle rotation xyz + log uniform scale`。固定对象作为坐标系锚点。优化过程中使用 BVH 和表面采样；结束时重新构造 BVH 并进行密集采样。只有 `triangle_overlap_pairs == 0` 且最大采样穿透低于阈值才写出 `accepted: true`。

输入网格必须已经处于 HAT pose optimization 输出的共同相机/世界坐标。7DoF 是相对于这个 baseline 的增量，不是把对象从原点重新摆放。`initial_params` 可指定当前帧的增量；视频连续处理时用 `warm_start_json` 指向上一帧报告或 warm-start 文件，`temporal_prior_weight` 抑制跨帧跳变。联合目标同时包含 HAT 的二维投影项、碰撞项、接触项和 temporal prior；碰撞改善而二维结果明显变差时会拒绝。

旧的 `shuffle13_*` 脚本是历史诊断和失败复现，不是项目入口。不同视频不应复制脚本，只应建立不同 manifest。这个模块只做几何碰撞和姿态拟合，不声称提供刚体动力学、摩擦或受力仿真。
