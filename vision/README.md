# 传统视觉识别

[detector.py](detector.py) 定义 `Settings`、`Box`、`Result` 和 `Detector`，并组织逐帧处理流程。[processing.py](processing.py) 实现图像处理、粘连分离和分类。模块只依赖 NumPy 与 OpenCV。

```python
from vision.detector import Detector, NAMES, Settings

detector = Detector(Settings(exposure="自动", sensitivity=100))
result = detector.process(bgr)
for box in result.boxes:
    x, y, w, h = box.xywh
    print(NAMES[box.kind], x + w // 2, y + h // 2)
```

## 输入与生命周期

- [Pipeline.process](../partvision/sources/pipeline.py) 在视觉线程中逐帧调用检测器。切换来源、重载场景或切换「分离轻微粘连」时，按当前开关状态创建 `Detector(Settings(split=...))`。关闭时跳过 `split_contact`，直接对完整轮廓分类。
- 输入是原始分辨率的 NumPy 数组，形状为 `(H, W, 3)`，类型为 `uint8`，通道顺序 BGR。请用 `h, w = bgr.shape[:2]` 获取实际尺寸。原图还要交给前端，绘制或原地修改前请先复制。
- 只使用输入像素。仿真真值、相机姿态和评测数据由外层处理。请勿在检测器中打开设备、调用 Qt 或使用 imshow、waitKey。
- 采集队列可能丢弃旧帧，不能假设相邻调用总是相隔 1/60 秒。算法报错会中止本次输入，修正后重新选择来源即可。

## 返回约定

| 返回值 | 前端行为 |
|---|---|
| `None` | 保留的未接入状态，当前检测器正常运行时始终返回 Result |
| `Result(boxes=[])` | 已运行，未找到目标，三类计数为 0 |
| `Result(boxes=[...], stages={...})` | 绘制框，按类别计数，仿真下同时评测 |

每个检出目标返回一个 `Box(kind, (x, y, w, h))`。类别编号为 **0 硬币、1 螺母、2 螺钉**。坐标原点在原图左上角，向右、向下为正。x、y 是外接矩形左上角，w、h 是宽高，全部使用整数像素。保证宽高为正并裁到图像边界以内。若有缩放或填边，请先撤销这些变换。前端根据框自动计算中心、分类数和合计，不需要返回累计数或目标 ID。

中间图保存在 `result.stages` 中，键名为 `corrected`、`filtered`、`binary` 和 `separated`，均为 uint8 图像。大图的中间图使用处理尺寸，输出框使用原图坐标。

## 图像处理与课程对应

| 环节 | 对应练习 | 用法 |
| --- | --- | --- |
| 输入缩放 | Lec2_Practice_1.py | 等比缩小，处理长边最多 1440 像素，输出时还原坐标 |
| 光照校正 | Lec5_1_Practice_1.py | 基于亮度中位数选择灰度变换。暗场用反向指数曲线提亮，亮场用原公式压暗，中间范围保持原值。三通道使用同一查找表 |
| 去噪与边界 | Lec6_Practice_1.py、Lec9_Practice_2.py | 中值滤波、形态学梯度、Otsu 估计梯度分界 |
| 分割 | Lec10_Practice_1.py、Lec9_Practice_2.py | 彩色 Canny、椭圆核闭运算、提取并填充外轮廓 |
| 内孔验证 | Lec10_Practice_2.py | 优先检查中心闭合内边界。残缺内孔用局部霍夫圆与圆周灰度变化验证 |

### 识别模块的实现

- `otsu_threshold` 通过直方图累计像素数与累计灰度和，对 256 个分界计算类间方差，排除空类后取最大值。测试与 OpenCV 的 Otsu 结果做对照。
- `split_contact` 在非凸区域找凹点对，尝试切开较窄的连接处。切后必须有两个足够大的区域，两侧宽度要超过切口，且均通过分类才接受。当前处理双目标轻微接触，无法可靠拆解多件堆叠。
- `classify` 根据最小外接旋转矩形的长宽比和轮廓面积占凸包面积的比例筛出长条形螺钉。近圆目标先验证中心孔，孔符合条件则判为螺母，其余用圆度判定硬币。证据不足的区域不计数。
- 霍夫圆只检查局部候选。边缘总长过大会跳过霍夫回退，减少硬币纹理造成的误报。沿圆周取 40 处跨边界的灰度剖面，检查有足够对比度的比例。

## 回归测试

在仓库根目录执行 `uv run --locked python -m unittest partvision.tests.test_recognition -v`。三张图片位于 [partvision/assets/samples/](../partvision/assets/samples/)，还会测试缩放、旋转、曝光、轻微粘连、输入源切换所依赖的仿真生命周期及 Qt 流水线的真实检测结果。

| 样图 | 硬币 | 螺母 | 螺钉 | 来源 |
| --- | ---: | ---: | ---: | --- |
| 课程硬币 | 10 | 0 | 0 | Lec10/Coins.png |
| 课件轮廓 | 2 | 2 | 4 | 作业课件第 3 页的识别截图，手工选择 8 个物体区域并二值化去除文字和标注，保留原相对位置。仅作形状回归测试 |
| 木纹仿真 | 4 | 4 | 1 | partvision/assets/camera-preview.png 裁去界面，计数包含边缘可辨认的残件，未使用仿真真值 |
| 合成测试图 | 3 | 2 | 2 | [demo.py](../partvision/tests/demo.py) 生成，左上两枚硬币轻微接触 |


[工作台说明](../partvision/README.md) · [离线评测](../README.md#测试与评测) · [匹配规则](../partvision/evaluation/metrics.py)
