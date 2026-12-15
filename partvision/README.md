# PartVision · 虚拟场景与 Qt 工作台

按[项目首页](../README.md)安装环境。以下命令在仓库根目录运行。

```bash
uv run --locked python -m partvision.main
uv run --locked python -m partvision.main --camera 0
uv run --locked python -m partvision.evaluation.evaluate 42
```

Qt 工作台可以自动巡航、手动移动相机、定位到指定桌面区域，也可调节相机高度、倾角、速度和曝光。切换到「算法分析」查看检测过程，「实验评价」页显示与参考框匹配的统计结果。

| 路径 | 职责 |
| --- | --- |
| [main.py](main.py) 和 [gui/](gui/) | Qt 启动入口、工作台、摄像头页面与可视化 |
| [simulation/](simulation/) | 生成零件、桌面材质、相机轨迹和投影参考框 |
| [sources/](sources/README.md) | 读取仿真、摄像头和本地媒体，管理 Qt 采集和识别线程 |
| [configs/default.toml](configs/default.toml) | 仿真种子、分辨率、相机与场景参数 |
| [evaluation/](evaluation/) | 匹配检测框与参考框、汇总指标和离线评测 |
| [assets/samples/](assets/samples/) 和 [tests/](tests/) | 回归样图和自动化测试 |
| [results/](results/) | 原演示视频和本地导出结果 |

## 共用接口

[SimulationCamera](sources/simulation_camera.py) 通过 `read(dt, opt)` 返回 BGR 帧和仿真元数据。Qt 的 [Pipeline](sources/pipeline.py) 调用 [Detector.process](../vision/detector.py) 识别图像，再用元数据中的真值计算评测指标。勾选「显示真值框」可对照检查。

[独立 GUI](../recognition_gui/README.md) 使用同一个仿真相机，单独设置巡检分辨率为 1920×1080。Qt 与离线评测默认保持 1280×720。
