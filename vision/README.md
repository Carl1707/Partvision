# 接入零件识别算法

改动入口为 [detector.py](detector.py) 中的 `Detector.process(bgr)`。仿真、摄像头、图片、视频共用这一处。保留 `Box`、`Result` 和方法签名。可把分割、分类等实现拆到本目录的其他模块。

## 输入与生命周期

- [Pipeline.process](../sources/pipeline.py) 在视觉线程中为每个输入源创建一次无参数的 `Detector()`，逐帧同步调用。切换来源或重载场景会重建实例。缓存卷积核或载入模型可放在构造函数中。
- 输入是原始分辨率的 NumPy 数组，形状为 `(H, W, 3)`，类型为 `uint8`，通道顺序 BGR。请用 `h, w = bgr.shape[:2]` 获取实际尺寸。原图还要交给前端，绘制或原地修改前请先复制。
- 只使用输入像素。仿真真值、相机姿态和评测数据由外层处理。请勿在检测器中打开设备、调用 Qt 或使用 imshow、waitKey。
- 采集队列可能丢弃旧帧，不能假设相邻调用总是相隔 1/60 秒。算法报错会中止本次输入，修正后重新选择来源即可。

## 返回约定

| 返回值 | 前端行为 |
|---|---|
| `None` | 未接入，计数为横线，无评测 |
| `Result(boxes=[])` | 已运行，未找到目标，三类计数为 0 |
| `Result(boxes=[...], stages={...})` | 绘制框，按类别计数，仿真下同时评测 |

每个可见目标只返回一个 `Box(kind, (x, y, w, h))`。类别编号为 **0 硬币、1 螺母、2 螺钉**。坐标原点在原图左上角，向右、向下为正。x、y 是外接矩形左上角，w、h 是宽高，全部使用整数像素。保证宽高为正并裁到图像边界以内。若有缩放或填边，请先撤销这些变换。前端根据框自动计算中心、分类数和合计，不需要返回累计数或目标 ID。

以下是接口联调示例。它只传回灰度中间图和空结果，未实现识别。将方法放进现有 Detector，保留文件内的数据类即可试用。

```python
def process(self, bgr: np.ndarray) -> Result | None:
    import cv2

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    return Result(boxes=[], stages={"filtered": gray})
```

已有检测列表时，可将每项 `(kind, x, y, w, h)` 转换为下列结果。这里假定坐标已还原、裁剪和校验。

```python
boxes = [Box(int(k), tuple(map(int, (x, y, w, h)))) for k, x, y, w, h in detections]
return Result(boxes=boxes, stages={"binary": mask})
```

中间图全部可选，键名依次为 `corrected` 光照校正、`filtered` 滤波、`binary` 二值化、`separated` 粘连分离。图像须为 uint8 灰度二维数组或三通道 BGR。布尔掩模先转换为 0 和 255。返回后不要复用并改写同一块内存。真实摄像头页面只显示原图叠框与计数。

## 联调与验收

从仓库根目录运行以下命令。

```bash
uv run python -m unittest discover -s tests -p 'test_camera.py' -v
uv run main.py
```

1. 在仿真界面关闭“显示真值框”，检查自己输出的框。打开该开关后，主视图改为 GT 参考框，右侧两列仍然分开统计。
2. 固定种子，暂停查看边缘和相切零件。真值以投影包围框至少 70% 入镜为准。评测按同类 IoU ≥ 0.5 一对一匹配，指标实现见 [metrics.py](../evaluation/metrics.py)。
3. 在算法分析页检查中间结果，在实验评价页导出 CSV。再用不同尺寸的本地图片、视频和真实摄像头交叉验证。测试套件使用替身检查显示流程，开发者还应为自己的算法增加带已知输出的样例测试。
4. 增加依赖请用 `uv add 包名`，一并提交 pyproject.toml 和 uv.lock。
