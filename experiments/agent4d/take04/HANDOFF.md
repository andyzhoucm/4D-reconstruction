继续 Agent4D。先登录现有服务器，读取 /root/agent4d_results/03_scene_composition/take04/LATEST/README.md 和 manifest.json，执行其中的只读校验，核对 /root/projects/4D-reconstruction 的 HEAD 和未提交修改。以服务器当前工作树、缓存和真实结果为准，禁止用 GitHub 旧代码覆盖或重置工作树。不要使用 Agent4D_Next 或 seams01/shuffle.mp4。

优先看 novel01/long02 的完整三组 movie.mp4 和 compare.mp4，逐帧核对原图、正面和两个固定斜视角。香蕉 0080 共 313 帧，检查 F54、F208 切换时是否跳变。文具盒 0078 共 464 帧，检查铰链、遮挡和 F248 参考部件切换。气泵 0103 共 423 帧，区分真实压缩与底座漂移，重点看 F350–405。先列出异常帧与证据，再针对确认的问题改进，保留真实运动。不要循环或减速凑时长。

已有反馈包括 cups 斜视高度差、shuffle 斜视背景残留、cloth 饮料倾斜。保留杯子 F0–31 方块静止、右侧反光牌、独立夹爪和积木堆叠。暂跳过饮料倾倒，不重做已认可的其他样例。所有新实验写入 take04 全新子目录，禁止覆盖 take03/common01、当前结果和 LATEST。保留原始输入、Qwen 决策、metrics、完整视频和同帧 take03 对照。没有历史视频时标明同帧重跑。保持 BVH、扫掠和碰撞验收标准，失败标 rejected，未验收标 diagnostic。把可供检查的完整视频及对照下载到我的桌面新目录。GitHub 只提交源码、说明和文本指标，不提交媒体、缓存、原始日志或凭据。
