# 接入真实摄像头

设备代码集中在 [usb_camera.py](usb_camera.py)。普通 USB 摄像头已经通过 OpenCV 接入。替换为厂商 SDK 时只需保持下列接口，算法同学继续使用 [Detector](../../vision/README.md)。

## 启动与选设备

完成[根目录环境配置](../../README.md)后，在仓库根目录运行以下命令。将 0 换成实际设备编号。此入口跳过 MuJoCo 场景初始化。

```bash
uv run --locked python -m partvision.main --camera 0
```

也可以从完整界面左上角的来源下拉框选择“手机摄像头”（当前真实的摄像头来源由 [phone_camera.py](phone_camera.py) 提供）。在摄像头页右上角可重新选择设备或切回仿真。下方的「分离轻微粘连」与工作台同步。摄像头模式显示画面、检测框、分类计数与合计。算法未接入时会显示横线。断开后画面和计数会清空，重新连接后再次选择设备。

![摄像头精简界面，示例输入来自仿真图片](../assets/camera-preview.png)

上图使用仿真图片替代硬件输入，仅展示页面布局。

## 数据流和接口

[gui/window.py](../gui/window.py) 选择输入 → [pipeline.py](pipeline.py) 的 capture 线程打开设备 → 视觉线程调用 Detector → [gui/camera.py](../gui/camera.py) 同帧显示。仿真由 simulation_camera.py 提供，图片和视频由 media.py 提供。切换来源时旧流水线关闭，新的流水线独立创建。

| 接口 | 约定 |
|---|---|
| `USBCamera(index, cfg)` | index 是设备编号。cfg 的 width、height、fps 来自 [default.toml](../configs/default.toml)。打开失败先释放资源，再抛出含原因的异常。 |
| `read(dt, opt)` | 返回 `(bgr, {})`。dt 是采集间隔秒数，opt 是本帧参数快照。真实源不提供仿真真值。 |
| `close()` | 关闭视频流并释放设备。采集线程在 finally 中调用。 |

- 默认请求 1280 × 720、60 FPS。设备可能协商为其他模式。以实际返回图像的 shape 和连续采集耗时为准。检查设备支持的格式后再决定是否设置 MJPG 等编码。
- 输出为 C 连续的 `uint8` 数组，形状 `(H, W, 3)`，通道为 BGR。当前适配器会转换灰度和 BGRA。SDK 若输出 RGB，请用 `cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)`。若复用采集缓冲区，在归还 SDK 缓冲区前调用 `.copy()`。
- 若 SDK 可能无限阻塞，请使用有限读超时，确保切换来源和关窗时能退出。读取失败请抛出异常，不要复用上一帧或把错误当作零目标。设备层不做识别、不绘制标记、不启动额外 GUI。
- 若需要不同的设备类，在 pipeline.py 中修改 `self.kind == "camera"` 的构造分支。保留 UI 来源键名 camera。设备需要序列号时，可在适配器中建立编号映射。

## 验证

以下测试模拟设备，不会开启真实镜头。

```bash
uv run --locked python -m unittest partvision.tests.test_camera -v
```

实机验收时，先确认设备未被会议软件占用，并允许应用访问摄像头。Linux 可用 `ls -l /dev/video*` 查看权限，安装 v4l-utils 后可用 `v4l2-ctl --list-devices` 和 `v4l2-ctl -d /dev/video0 --list-formats-ext` 查看设备和模式。一个设备可能暴露多个节点。依次检查画面比例、红蓝通道、切回仿真后设备是否释放、再次打开与断连提示。没有识别结果时请先确认画面正常，再检查 Detector 的返回值。

## 手机摄像头（USB + scrcpy）

[phone_camera.py](phone_camera.py) 通过 scrcpy + Windows 命名管道 + PyAV 把手机摄像头接入同一接口，自动从上级目录或 `SCRCPY_PATH` 查找 `scrcpy.exe`。需要开启手机 USB 调试并保持已解锁（锁屏时 Android 会让相机直出变黑）。参数在 [default.toml](../configs/default.toml) 的 `phone_*` 项。

```bash
python -m partvision.main --phone          # 相机直出，连续自动对焦
python -m partvision.main --phone-screen   # 镜像手机相机 App，点击画面对焦
python -m partvision.sources.phone_camera  # 独立预览（加 --mode screen 切换对焦方式）
```
