# V5 初步实验分析（frame 13）

## 结论

V5 的 `accepted=false` 是正确的，不能进入 L4GM。最终独立 BVH 检查仍发现 `gripper__held_cards` 有 262 个三角形相交；硬阈值是 0。

## 实际结果

- 初始 HAT baseline：`gripper__held_cards = 2972`，`gripper__base_cards = 3452` 个相交三角形。
- V5 最终：`gripper__held_cards = 262`，另外两对为 0。
- 2D mean bbox IoU 从约 0.776 上升到约 0.820，但这不能抵消几何硬失败。
- `base_cards` 原始 HAT 三维几何本身存在层间翘曲、拉伸和侧视不可靠，Blender 7DoF 不能把它修复成真实几何。

## 代码问题

1. 当前 `loss()` 每尝试一个候选 7DoF，就在 `metrics()` 中重新为全部高密度网格建立 BVH。它会让搜索极慢，但不是 262 相交的根本原因。
2. `BVHTree.find_nearest()` 返回非负表面距离；代码把 `hit[3] <= 0` 当作带符号穿透深度，因此 `sample_max_depth_over_D` 实际上不能检测实体穿透。V5 中的 0.0 不能证明无穿透。独立 BVH 的三角形相交数才是当前有效硬证据。
3. 碰撞目标使用离散的 `triangle_overlap_pairs` 计数，没有连续距离或方向梯度。坐标下降只能盲试每个轴的正负步长，容易从 2972 降到 262 却找不到 0。
4. 当前二维项主要是投影包围盒，不是完整 mask/RGB 对齐；它不足以约束纸牌层间姿态。

## 不能采用的“修复”

不能跳过 contact pair 的碰撞、增大允许相交数量、先把物体移开再声称完成 HAT+Blender，或只看程序退出码/文件生成/loss 下降。接触默认仍要求零三角形相交，且 2D 指标与独立 BVH 都必须通过。

## 建议 Astra 优先检查

1. 用连续的 signed distance / triangle separation 代理项给优化提供方向，同时保留最终独立 BVH 硬验收。
2. 缓存固定对象 BVH，并减少候选评估时的高密度重建；优化代理网格，最终用原始网格复验。
3. 重新确认 HAT pose 输出、网格坐标和相机约定（x right, y down, z forward, 49.1 FOV, 640x480）完全一致。
4. 生成原图、HAT baseline、V5 Blender 结果三列同尺寸对比；在几何或画面明显错误时保持 `accepted=false`。
