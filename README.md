# PartVision 工业零件视觉实验台

![在木纹区定点观察，彩框来自仿真投影](assets/preview.png)

[43 秒仿真演示](results/PartVision-demo.mp4) · [算法接入](vision/README.md) · [真实摄像头接入](sources/README.md)

默认启动 MuJoCo 完整工作台。真实摄像头模式仅保留来源选择、画面与分类计数。识别算法留空，仿真参考框只用于对照。

## 环境配置

在 Ubuntu 24.04、Python 3.11 和 RTX 4060 Laptop 上开发。依赖版本由 [pyproject.toml](pyproject.toml) 和 [uv.lock](uv.lock) 管理。请先安装 Git 和 [uv](https://docs.astral.sh/uv/getting-started/installation/)，并确保 GitHub 账号已有仓库权限。以下示例使用 GitHub CLI 克隆。若使用其他 Git 客户端，克隆后直接进入目录即可。

```bash
gh auth login
gh repo clone Carl1707/Partvision
cd Partvision
uv python install 3.11
uv sync --locked
```

Ubuntu 图形桌面如缺少 Qt 的 X11 依赖、字体或图形库，可安装以下系统包。仿真还需要与本机 GPU 匹配的 OpenGL/EGL 驱动。

```bash
sudo apt-get update
sudo apt-get install libxcb-cursor0 libxkbcommon-x11-0 libxcb-icccm4 libxcb-keysyms1 libxcb-image0 libxcb-render-util0 libgl1 libegl1 fonts-noto-cjk
```

在项目目录按需选择一种启动方式。关闭当前窗口后再运行另一条。运行时无需手动激活虚拟环境。

```bash
uv run main.py
uv run main.py --camera 0
```

Linux 默认使用 EGL。双显卡可通过 MUJOCO_EGL_DEVICE_ID 设置设备索引，仿真页底栏会显示实际渲染器。若 EGL 初始化失败，可在有图形桌面的环境尝试 `MUJOCO_GL=glfw uv run main.py`。仅调试真实摄像头时可用第二条启动命令跳过仿真初始化。Windows 可使用相同的 uv 命令，跳过 apt 步骤，需在系统中允许桌面应用访问摄像头。Windows 尚未实机验证。

## 操作

- 左上角选择仿真、真实摄像头、图片或视频。摄像头页的来源选择在右上角，可切换设备或返回完整工作台。默认启动仿真，摄像头只在手动选择后打开。视频按源帧率循环。摄像头实际分辨率和帧率取决于设备。
- 自动巡航按真实时间沿三排工作台往返。高度滑块设置基准高度，倾角滑块设置摆动幅度。按 WASD 转入手动，点击地图或拖动画面转为定点，滚轮改变高度。地图描绘的是桌面上的视野和规划路径，接近边缘时自动约束视野。
- 压力测试以双倍速度移动，倾角在 ±25° 范围内变化，同时模拟横向运动模糊、噪声及曝光波动。完整工作台用空格暂停或继续，F11 切换全屏，Esc 退出全屏。
- “随机布置”递增种子。“重置”恢复当前种子的起始姿态和滑块，重新载入或切换输入会清空统计。保存原图只保存输入像素到 results，不包含界面彩框。
- “显示真值框”开启当前仿真帧的参考框。暂停后点击框可查中心和尺寸。识别结果栏中的横线表示检测器还未接入。算法分析页预留四个中间图和结果图。
- 实验评价页能导出最近 3600 个提交帧的 CSV。记录分区、种子、真值数量和耗时。有检测结果后按同类 IoU 从高到低一一匹配，阈值 0.5，精确率、召回率与 F1 采用汇总计数，MAE 先按三类求平均再按帧平均。无结果的数据留空。

## 项目约定

configs/default.toml 控制分辨率、帧率、种子、每区数量和相机参数。simulation/scene_builder.py 直接生成 MJCF、参数化网格和纹理。桌面 3.2 m × 2.4 m，12 个分区，默认每区 72 件。每 24 件中有一对设计为相切的硬币。除这些接触样例外，使用包围圆留出间隙。硬币为虚构面值，螺纹用环形凸棱近似。零件静止，不求解自由落体和碰撞。

列从左到右依次为陶瓷白、拉丝钢、白橡木、炭黑橡胶。方向光产生阴影，头灯提供补光。三排亮度由世界坐标映射出的曝光增益模拟，区域间平滑过渡。亮度未按物理照度标定。地图分区取相机光轴在桌面的交点。

simulation/ground_truth.py 将每个零件的网格顶点按实际相机外参投影。计数条件是二维包围框至少 70% 面积在画面内，不估计被其他物体遮挡的比例。视野真值仅供评价和显示。没有跨帧身份或全局累计功能。

sources/pipeline.py 分离采集线程、视觉线程与 Qt 主线程。图像源的 read(dt, opt) 返回 BGR 图像和独立元数据。采集队列最多一帧，结果队列最多两帧，溢出丢弃最旧帧。界面 FPS 是提交频率，延迟止于界面提交，不包含屏幕扫描。运行状态耗时取最近 100 帧均值。

## 接入算法

只需实现 vision/detector.py 的 Detector.process(bgr)。输入是 H×W×3、uint8 的 BGR 原图，请勿原地修改。图像源、相机参数和真值均不传入检测器。

- 返回 None 表示未接入。实际运行后未发现零件应返回 Result(boxes=[])。
- 每项为 Box(kind, (x, y, w, h))，类别依次为 0 硬币、1 螺母、2 螺钉。坐标取原图左上角为原点，单位为像素。
- Result.stages 可提供 corrected、filtered、binary、separated 四个键，值为 uint8 单通道或 BGR 图像。返回后不要改写这些数组。界面会自动显示结果、分类数量和评价指标。

## 验证

```bash
uv run python -m unittest discover -s tests -v
uv run benchmark.py
uv run benchmark_gui.py
```

第一条检查布局、媒体输入、投影与评测。第二条在预热后不限制速率，统计 600 帧渲染、读回、曝光和真值投影耗时，输出六张样图至 results。第三条在桌面开启真值框，预热后约 12 秒，分别记录界面提交和 Qt 绘制频率、两级队列丢帧和延迟分位数。测量时请保持窗口可见。显示缩放、电源模式、后台负载和后续识别算法都会影响结果。
