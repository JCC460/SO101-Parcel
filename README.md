# SO-ARM101 双臂包裹翻面与推送

Two SO-ARM101 arms handle a parcel in three stages: push in, flip together and push out. The video shows both wrist cameras and the overhead view. This release includes the handoff vision code, offline tests and an earlier teleoperation script. A reconstructed ACT training launcher and offline inference runner are included. Original hardware runtime, data and weights are not included.

右臂将包裹推入交接区，双臂协作翻面，左臂推出包裹。用三路画面观察交接过程，分别训练三项 ACT 模仿学习策略。

[观看三视角演示 · 26 秒](media/demo.mp4) · [下载原视频](https://raw.githubusercontent.com/JCC460/SO101-Parcel/main/media/demo.mp4) · [视觉交接源码](act_handoff_vision.py) · [离线测试](test_handoff.py)

<p align="center"><img width="310" src="media/preview.gif" alt="上方为右腕，中间为全局，下方为左腕的同步视频"></p>

## ACT 训练与离线推理 · 重建版

[训练与推理入口](act/act.py) · [数据维度测试](act/test_act.py)

按 LeRobot 0.4.4 接口整理。push 为右臂推入，flip 为双臂翻面，out 为左臂推出。每个动作使用独立数据目录及模型。脚本检查单臂 6 维或双臂 12 维的状态与动作，以及相机字段和轨迹数量。仅元数据检查经过合成数据测试。以下示例从仓库根目录执行，将路径换为本机数据集和对应检查点。

```bash
python -m unittest discover -s act
python -m pip install "lerobot==0.4.4"
python act/act.py check flip ~/datasets/flip
python act/act.py train flip ~/datasets/flip --device cuda
python act/act.py train flip ~/datasets/flip --device cuda --run
python act/act.py infer flip ~/datasets/flip --checkpoint outputs/flip/checkpoints/last/pretrained_model --frames 30
```

训练默认仅打印命令，添加 --run 后执行。默认 batch size 4、学习率 1e-5、10,000 步，关闭自动上传。可通过 --repo-id 指定原数据集 ID。离线推理加载模型及预处理、后处理配置，逐帧输出动作预测，切换轨迹时重置策略。该脚本不连接舵机，视频为原项目真机记录，未使用重建版复现。

## 设备与数据

| 环节 | 项目记录 |
| --- | --- |
| 硬件 | 两套 SO-ARM101 主从臂，4 路串口，左右从臂共 12 维关节状态。 |
| 采集 | 全局 MaixCAM2 通过 RTSP 取流，OpenCV 解码后由 ZeroMQ 转发，左右腕部相机提供近景。 |
| 同步 | 10 FPS 下的 7 条推送测试轨迹中，三路图像平均同步偏差约 4 ms。 |
| 训练 | Ubuntu 24.04 / WSL2，LeRobot 0.4.4。25 条示教轨迹分为 9 条推入、8 条翻面、8 条推出。 |

## 如何判定交接

[视觉程序](act_handoff_vision.py)在独立线程运行检测。只有交接区附近恰好一个置信度达到 0.50 的候选包裹，才进入位置判断。对包裹四角分别计算到交接区边界的有符号距离，要求四角都在区域内且余量至少 5 像素。最近 5 次有效检测的各边坐标极差均不超过 4 像素时，显示交接通过。可选条码模式检查翻面后是否持续读到同一码值。

## 快速检查

使用 Python 3.12，以下命令在仓库根目录运行。几何和稳定性测试不依赖机械臂或权重。

```bash
python -m pip install numpy opencv-python pyzmq
python -m unittest -v test_handoff
```

### 可选的视觉预览

需要桌面显示环境，并自行提供包含 parcel 类的 Ultralytics 检测权重，放在 outputs/parcel-yolo-round3-200/refined/weights/best.pt。只使用可信的权重文件。先运行下面的命令，再在另一终端启动视频输入。

```bash
python -m pip install -r requirements.txt
python act_handoff_vision.py
```

```bash
python publish_frames.py media/demo.mp4 --triptych
```

按顺时针或逆时针点选四个交接区顶点，按 Enter 确认，R 重新标定，Q 退出。演示视频是拼接画面，中间三分之一仅供预览。使用原始全局相机时，将视频路径替换为 RTSP 地址并移除 --triptych，重新标定。条码选项 --barcode 另需安装 zxing-cpp。

## 代码范围

- 原项目保留了视觉交接脚本和 [早期主从调试代码](legacy/test_leader_link.py)。后者仅供追溯，包含真实电机操作，不能直接套用其他设备的串口与标定。
- 本次整理补写了 [视频输入](publish_frames.py)、[检测适配器](parcel_yolo_offline.py) 和测试。预览只显示判定结果，不发送动作指令。
- 当前公开包不含原机最终版 ACT 脚本、数据集、权重及设备标定文件。视频记录的是原项目真机效果。

## 参考项目

[TheRobotStudio / SO-ARM100（SO-101 硬件）](https://github.com/TheRobotStudio/SO-ARM100) · [Hugging Face / LeRobot](https://github.com/huggingface/lerobot)
