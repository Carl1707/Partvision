# PartVision · 零件视觉实验台

用传统图像处理识别硬币、螺母和螺钉，输出当前帧的类别、位置和数量。两套桌面界面共用 [识别算法](vision/README.md) 和 [MuJoCo 虚拟相机](partvision/sources/simulation_camera.py)。检测器只接收 BGR 像素，仿真真值单独用于显示和评价。

## 项目目录

| 目录 | 内容 |
| --- | --- |
| [partvision/](partvision/README.md) | 虚拟场景、Qt 工作台、相机与媒体输入、样图、评测和测试 |
| [recognition_gui/](recognition_gui/README.md) | 独立 Tk 界面，提供宋体显示、高清巡检、抽帧调参和结果导出 |
| [vision/](vision/README.md) | 两个界面共用的传统视觉算法，负责预处理、分割、粘连分离和分类 |
| [要求/](要求/) | [作业课件](要求/编程实践.pptx)、[报告模板](要求/大作业课程作业报告书模板.docx)和[答题卡](要求/答题卡.jpg) |

## 选择入口

| 用途 | 启动命令 | 主要功能 |
| --- | --- | --- |
| Qt 仿真工作台 | `uv run --locked python -m partvision.main` | 自动巡检、手动移动、地图定位、压力测试、真值对照与评测 |
| [Tk 零件识别界面](recognition_gui/README.md) | `uv run --locked python -m recognition_gui` | 单图、视频、摄像头、仿真、抽帧、调参、坐标表和标注图导出 |
| 直接打开摄像头 | `uv run --locked python -m partvision.main --camera 0` | 使用 Qt 相机页，0 可换成设备编号 |
| 批量评测 | `uv run --locked python -m partvision.evaluation.evaluate 42` | 三档布局，每档巡航和压力各 96 帧，分组输出 CSV |

## 安装与首次运行

使用 64 位 Python 3.11 和 [uv](https://docs.astral.sh/uv/getting-started/installation/)。以下命令均在含有 `pyproject.toml` 和 `uv.lock` 的仓库根目录执行。仿真需要支持 OpenGL 的显卡驱动。

```bash
uv python install 3.11
uv sync --locked
uv run --locked python -m partvision.main
```

- **Windows 10 / 11**　安装依赖后，双击 [启动仿真.cmd](启动仿真.cmd) 打开 Qt 工作台，或双击 [启动识别.cmd](启动识别.cmd) 打开 Tk 界面。更新代码后请在仓库目录运行 `uv sync --locked` 同步依赖。Windows 默认使用 GLFW，需安装支持 OpenGL 的显卡驱动。高缩放比例下可滚动工作台或按 F11 全屏。摄像头需要在 Windows 隐私设置中允许桌面应用访问。
- **Ubuntu**　先安装图形库。Tk 界面要求所用 Python 包含 Tkinter。无界面服务器可使用离线评测，Linux 仿真默认使用 EGL。

```bash
sudo apt-get update
sudo apt-get install libxcb-cursor0 libxkbcommon-x11-0 libxcb-icccm4 libxcb-keysyms1 libxcb-image0 libxcb-render-util0 libgl1 libegl1 fonts-noto-cjk python3-tk
```

两个界面共用 [pyproject.toml](pyproject.toml) 和 [uv.lock](uv.lock)。Windows 下也可用 `python app.py` 进入识别界面。识别图、坐标表和评测结果保存在 `partvision/results/`，本地生成文件已从 Git 中排除。

## 验证一次识别

1. 启动任一界面，选择 [课件轮廓样图](partvision/assets/samples/课件轮廓.png)。预期显示硬币 2、螺母 2、螺钉 4，合计 8。
2. 在 Qt 工作台切换至仿真，关闭「显示真值框」查看识别结果，打开后对照 GT。进入「算法分析」查看光照校正、滤波、二值边缘和分离区域，在「实验评价」查看指标。
3. 在 Tk 界面选择「虚拟场景 → PartVision · 轻微粘连」直接使用当前仓库的场景。暂停后调整参数，点击「保存结果」导出标注图和坐标表。

![Qt 仿真工作台布局](partvision/assets/preview.png)

仿真时左侧显示相机飞行姿态、航线和取景范围，右侧显示同一帧的相机画面。Qt 中点击左图可以定位，右侧「工作台」可切换复杂度。真实摄像头只保留一个画面视窗。旧版布局见[原版演示视频](partvision/results/PartVision-demo.mp4)。

修改识别规则时只需修改 `vision/`。同一张图的编号仅在当前帧有效，没有跨帧跟踪或累计去重。严重遮挡、阴影与画面边缘的残件仍可能造成误检或漏检。

## 测试与评测

```bash
uv run --locked python -m unittest discover -s partvision/tests -t . -v
uv run --locked python -m partvision.evaluation.evaluate 42
uv run --locked python -m partvision.evaluation.evaluate 42 2026 73 --levels 1 --normal-only
```

测试使用模拟摄像头，仿真与 Qt 联调需要 OpenGL。Linux 默认 EGL，Windows 默认 GLFW。离线评测读取 [default.toml](partvision/configs/default.toml)，按整条巡航路径等距取样，覆盖 12 区。默认运行三档布局，每档巡航与压力各 96 帧。可用 `--levels 0 1 2` 选择档位，用 `--normal-only` 跳过压力模式。结果按模式、类别、背景、光照和区域写入 `partvision/results/仿真评价_<种子>_L<档位>.csv`，同名文件会更新。

按可见区域框同类 IoU ≥ 0.5 一对一匹配。入镜面积不足 70% 或入镜部分被遮挡至少 50% 的目标不参与计分，详见[仿真说明](partvision/README.md)。同一零件可以出现在多帧中。真实摄像头的效果需另行测量。

### 旧版单一布局的 Windows 记录

以下数据来自旧版 72 帧评测。新场景使用不同的模型、轨迹和真值规则，结果不能直接比较。

| 场景种子 | 正确匹配 | 误检 | 漏检 | 精确率 | 召回率 | F1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 42 · 开发 | 802 | 79 | 216 | 91.0% | 78.8% | 84.5% |
| 2026 · 复测 | 862 | 89 | 155 | 90.6% | 84.8% | 87.6% |
