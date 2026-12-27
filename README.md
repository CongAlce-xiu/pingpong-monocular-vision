# 乒乓球检测、计数与单目测距

面向捡球机器人的视觉方案先行验证。用一台 USB 摄像头对比 OpenCV 霍夫圆与 HSV 筛选、YOLOv8n 两条检测路线。在单球画面中，两种测距方法共用同一个 YOLO 检测框，分别利用球心位置和成像宽度计算桌面水平距离。

![白球和相似物体同框的自采样本](datasets/white_ball_finetune/images/val/webcam_20261206_204803_948356.png)

## 自采数据

原图尺寸为 640 × 480，拍摄物包括白球、耳机盒、鼠标及印有白球的包装。单类别为 `ping_pong_ball`。空标签表示没有目标，训练和验证按拍摄场景分开。

| 子集 | 照片 | 球框 | 无球照片 | 路径 |
| --- | ---: | ---: | ---: | --- |
| 训练 | 53 | 50 | 8 | [YOLO 训练集](datasets/white_ball_finetune/images/train) |
| 验证 | 16 | 15 | 5 | [YOLO 验证集](datasets/white_ball_finetune/images/val) |
| 早期拍摄的额外对照 | 10 | 10 | 0 | [原图](captures) 和 [像素标注](traditional_vision/early_capture_boxes.csv) |

前两组的 [YOLO 标注](datasets/white_ball_finetune/labels) 每行依次是类别 0、中心点横纵坐标、宽、高，坐标及宽高归一化。第三组标注为原图像素坐标 x1、y1、x2、y2。共 79 张照片、75 个球框。

## 运行

在仓库根目录使用 Python 3.12。演示界面使用 Windows 的微软雅黑字体。

```powershell
python -m pip install -r requirements.txt
python traditional_vision/evaluate.py --out work/checked
python -m unittest discover -s .
python -m unittest discover -s traditional_vision
```

评估脚本用 26 张实拍照片重新运行传统方法，并读取已保存的 YOLO 逐图结果作比较，无需摄像头或权重。运行实时传统检测可用 `python traditional_vision/preview.py --camera 0`。

## YOLO 训练和摄像头演示

仓库未打包模型权重。下面的基线示例从 YOLOv8n 预训练权重开始，只用本仓库的自采训练集。首次使用需要获取基础权重。有 CUDA 设备时可将 cpu 改为 0。训练后以终端打印的实际 best.pt 路径为准。

```powershell
python pingpong.py train --data datasets/white_ball_finetune/data.yaml --weights yolov8n.pt --device cpu --epochs 40 --batch 16 --project work --name ball
python demo.py --weights work/ball/weights/best.pt --replay
python demo.py --weights work/ball/weights/best.pt --camera 0 --calibrate --height-cm 9.33 --plane work/my_plane.json
```

回放按 A、D 切换早期图片，仅用于检测。接入摄像头时将高度和编号改为本机实测值。按 1 对比检测，按 2 比较距离，按 P 重标定，按 S 保存，按 Q 退出。相机位置、角度或分辨率变化后需要重新标定。

原实验从上一轮白球权重继续训练，另用了 [Spheres 2027 v1.1](https://www.kaggle.com/datasets/dimaby/spheres-2027) 的 73 张补充训练图（CC BY-NC 4.0），使用 AdamW、初始学习率 0.001、批大小 16、输入参数 640、早停 10 轮。单独使用自采图从通用权重训练会有不同结果。按数据来源的许可获取补充图后可单独构建混合数据集。

```powershell
python prepare_white_data.py
python prepare_white_finetune.py --out datasets/mixed
```

## 测距与实验记录

标定使用直径 40 mm 的白球，以镜头在桌面的投影为原点。两列为 X = ±5 cm，四排为 Y = 20、30、40、50 cm。透视法由八个球心拟合单应矩阵，超出标定区不外推。直径法由框宽和有效焦距估算斜距，再结合镜头与球心的高度差换算水平距离。本次有效焦距由标记间距粗估，两种方法共享部分标定信息。

- [训练记录与两档置信度的逐图结果](runs/pingpong_white_webcam_autodl)。
- [传统算法优化前后对照](traditional_vision/results)。匹配阈值 IoU ≥ 0.50。
- [同帧检测耗时](experiments/timing.csv)。30 对样本的平均耗时分别为 23.08 ms、43.23 ms，未包含采集、绘图和写盘。
- [五个位置的代表帧读数](experiments/distance.csv)。空值表示超出标定范围，参考距离由手动摆放的标记坐标计算。

## 参考与授权

传统视觉流程参考 [pixutian 的 OpenMV H7 收球车脚本](https://github.com/pixutian/openmv-stm32-pingpong-collector/blob/main/openmv/main_circle_pos.py)，在电脑端加入宽高校正、边缘和阴影检查。检测网络使用 [Ultralytics YOLOv8](https://docs.ultralytics.com/models/yolov8/)。另见 OpenCV 的[霍夫圆](https://docs.opencv.org/4.x/d4/d70/tutorial_hough_circle.html)和[单应矩阵](https://docs.opencv.org/4.x/d9/dab/tutorial_homography.html)说明。

本项目原创代码由 CongAlce-xiu 按 [AGPL-3.0-only](LICENSE) 授权，自采图像和标注按 [CC BY 4.0](DATA-LICENSE.md) 授权。第三方数据、依赖及模型遵循各自的许可。
