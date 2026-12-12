# PartVision · 零件视觉实验台

通过 MuJoCo 仿真、真实摄像头、图片或视频观察硬币、螺母和螺钉。[观看 43 秒演示](results/PartVision-demo.mp4)

![仿真巡检界面](assets/preview.png)

## 基本功能

- **仿真巡检**支持自动巡航、手动移动、地图定位和压力测试，可调节相机高度、倾角、速度与曝光。
- **真实摄像头**使用精简界面，显示实时画面、分类数量和合计。右上角可切换来源。
- **分析与评价**支持查看仿真参考框、保存原图和导出 CSV。

识别算法尚未接入。标有 GT 的彩框和仿真计数来自场景真值，识别结果中的横线表示暂无结果。

## Windows 启动

使用 64 位 Windows 10 或 11。先安装 [uv](https://docs.astral.sh/uv/getting-started/installation/)，确保显卡驱动支持 OpenGL。点击仓库页面的 **Code → Download ZIP**，解压后在含有 `main.py` 的目录打开 PowerShell。

```powershell
uv python install 3.11
uv sync --locked
uv run main.py
```

如需直接打开摄像头，请先在 Windows 隐私设置中允许桌面应用访问摄像头，再运行以下命令。可将 0 换成其他设备编号。

```powershell
uv run main.py --camera 0
```

## Ubuntu 启动

安装 [uv](https://docs.astral.sh/uv/getting-started/installation/) 和显卡驱动后，在项目根目录运行以下命令。

```bash
sudo apt-get update
sudo apt-get install libxcb-cursor0 libxkbcommon-x11-0 libxcb-icccm4 libxcb-keysyms1 libxcb-image0 libxcb-render-util0 libgl1 libegl1 fonts-noto-cjk
uv python install 3.11
uv sync --locked
uv run main.py
```

## 仓库结构

| 路径 | 内容 |
| --- | --- |
| `main.py` | 程序入口 |
| `gui/` | 仿真工作台和摄像头界面 |
| `simulation/` | 虚拟场景、相机轨迹与参考标注 |
| [sources/](sources/README.md) | 摄像头、仿真、图片和视频输入 |
| [vision/](vision/README.md) | 识别算法接口 |
| `evaluation/` | 评测指标 |
| `configs/` | 默认参数 |
| `assets/`、`results/` | 界面预览、演示视频及本地输出 |
| `tests/`、`benchmark*.py` | 功能测试与性能测试 |
| `pyproject.toml`、`uv.lock` | 环境依赖与版本 |
