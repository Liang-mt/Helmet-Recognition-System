# 🏍️ 头盔识别系统 (Helmet Recognition System)

基于 YOLOv5 的电动车/摩托车骑乘人员头盔佩戴检测与车牌识别系统。通过双管线架构，实时检测未佩戴头盔的违法行为，自动关联车牌号码，经过多帧确认与截图去重后保存违规证据。

<div align="center">
  <img src="imgs/detection_example.jpg" alt="检测示例" width="400"/>
  <br/>
  <em>检测示例：未佩戴头盔（nohatcar 0.65）+ 车牌识别（浙J·E0S87）</em>
</div>

## 功能特性

- **头盔佩戴检测** — 基于 YOLOv5s训练模型，检测未佩戴头盔的骑乘人员（`nohatcar` / `hatcar` 两类）
- **车牌识别** — 基于改进 YOLOv5 的车牌检测 + 自定义 CNN 的字符识别，支持单层/双层车牌，覆盖全国省份简称
- **车牌颜色识别** — 支持黑、蓝、绿、白、黄五种车牌颜色分类
- **多帧确认** — 同一车牌需在连续多帧中被识别（默认 3 帧），降低误检率
- **截图去重** — 基于 OpenCV 模板匹配的图像相似度检测，避免重复保存相同违规截图
- **违规证据保存** — 自动保存违规截图至 `save_result/` 目录，文件名包含时间戳与车牌号
- **多输入源** — 支持视频文件、摄像头实时采集、单张图片检测
- **串口通信**（可选） — 支持通过串口将车牌信息发送至 Arduino 等外部设备

## 项目结构

```
Helmet Recognition System/
├── main_cam.py              # 主程序入口：实时视频/摄像头检测
├── main_img.py              # 测试入口：单张图片检测
├── maintest.py              # 定时截图测试
├── tools.py                 # 核心调度：HelmetPlateSystem 类（多帧确认、去重、持久化）
├── detect_plate.py          # 车牌检测 + 识别管线
├── detect_test.py           # 头盔检测管线
│
├── weights/                 # 模型权重
│   ├── best_yolov5s.pt      # 头盔检测模型（2 类：nohatcar / hatcar）
│   ├── plate_detect.pt      # 车牌检测模型（含关键点定位）
│   ├── plate_rec_color.pth  # 车牌字符识别 + 颜色分类模型
│   └── *.onnx               # ONNX 格式部署权重
│
├── models/                  # 模型定义
│   ├── yolo.py              # YOLOv5 Model 类、Detect 检测头
│   ├── common.py            # 网络模块：Conv、C3、SPP、ShuffleV2、BlazeBlock 等
│   ├── experimental.py      # 模型加载与集成
│   └── *.yaml               # 各种 YOLOv5 架构配置
│
├── plate_recognition/       # 车牌识别模块
│   ├── plate_rec.py         # 识别入口：init_model、get_plate_result、decodePlate
│   ├── plateNet.py          # 网络结构：myNet_ocr、myNet_ocr_color、MyNet_color
│   └── double_plate_split_merge.py  # 双层车牌拼接处理
│
├── utils/                   # 工具函数
│   ├── cv_puttext.py        # 中文文字渲染（基于 PIL）
│   ├── general.py           # NMS、坐标变换、IoU
│   ├── datasets.py          # 图像预处理：letterbox、数据加载器
│   ├── torch_utils.py       # 设备选择、模型工具
│   └── plots.py             # 绘图工具
│
├── fonts/platech.ttf        # 中文字体（用于车牌文字渲染）
├── imgs/                    # 测试图片（1.png ~ 24.png）
├── 1.mp4                    # 示例输入视频
└── save_result/             # 违规截图输出目录
```

## 环境依赖

### Python 版本

Python 3.7 ~ 3.9

### 安装依赖

```bash
pip install torch torchvision
pip install opencv-python
pip install numpy
pip install Pillow
pip install pyyaml
pip install pyserial        # 可选，用于串口通信
pip install thop            # 可选，用于 FLOPs 计算
```

## 使用方法

### 1. 实时视频检测（主程序）

```bash
python main_cam.py
```

- 默认读取 `1.mp4` 视频文件进行检测
- 如需使用摄像头，将 `cv2.VideoCapture` 参数改为摄像头编号（如 `0`）
- 检测结果与违规截图保存在 `save_result/` 目录

### 2. 单张图片测试

```bash
python main_img.py
```

- 默认检测 `./imgs/23.png`，可在代码中修改图片路径
- 检测结果通过 OpenCV 窗口显示

### 3. 定时截图测试

```bash
python maintest.py
```

- 每隔 5 秒自动截取违规画面并保存

## 系统架构

系统采用双管线并行架构：

```
输入帧
  ├──→ 车牌检测管线 ──→ 透视变换 ──→ 字符识别 ──→ 车牌号码
  │     (plate_detect)              (plate_rec)
  │
  └──→ 头盔检测管线 ──→ 未佩戴头盔检测
        (best_yolov5s)

  ┌─────────────────────────────────────────┐
  │         HelmetPlateSystem (tools.py)     │
  │  1. 区域重叠匹配（车牌 ↔ 违规区域）       │
  │  2. 多帧确认（连续 N 帧识别同一车牌）      │
  │  3. 截图去重（模板匹配相似度 > 0.8 则跳过） │
  │  4. 保存证据 → save_result/              │
  │  5. 串口发送（可选）                      │
  └─────────────────────────────────────────┘
```

### 车牌识别流程

1. 输入帧预处理（缩放至 640px、letterbox、归一化）
2. YOLOv5 检测车牌位置，输出边框 + 4 个角点关键点
3. NMS 过滤
4. 透视变换矫正车牌图像
5. 双层车牌自动拼接为单行
6. 送入识别网络（输入 48×168），输出字符序列 + 车牌颜色

### 头盔检测流程

1. 输入帧预处理（同上）
2. YOLOv5s 检测，标签为 `nohatcar`（未佩戴，class 0）和 `hatcar`（已佩戴，class 1）
3. NMS 过滤，仅保留 `nohatcar` 检测结果

## 模型说明

| 模型文件 | 用途 | 输入尺寸 | 类别 |
|---------|------|---------|------|
| `best_yolov5s.pt` | 头盔检测 | 640×640 | 2（nohatcar, hatcar） |
| `plate_detect.pt` | 车牌定位 | 640×640 | 2（单层、双层车牌） |
| `plate_rec_color.pth` | 车牌识别 | 48×168 | 78 字符 + 5 颜色 |

车牌识别支持的字符集包括：全国各省简称（京、沪、津、渝、冀、豫、云、辽、黑、湘、皖、鲁、新、苏、浙、赣、鄂、桂、甘、晋、蒙、陕、吉、闽、贵、粤、川、青、藏、琼、宁）、数字 0-9、字母 A-Z，以及学、警、港、澳、挂、使、领、民、航、危、险、品等特殊标识。

## 配置参数

在 `tools.py` 的 `HelmetPlateSystem` 类中可调整以下参数：

| 参数 | 默认值 | 说明 |
|------|-------|------|
| `confirm_frames` | 3 | 多帧确认所需连续帧数 |
| `timeout_sec` | 2.0 | 确认超时时间（秒） |
| `similarity_threshold` | 0.8 | 截图去重相似度阈值 |
| `enable_persist` | True | 是否持久化车牌列表至 JSON |

## 输出示例

违规截图保存格式：

```
save_result/2026-06-08-14-26-45-沪A58888.jpg
```

文件名格式：`YYYY-MM-DD-HH-MM-SS-<车牌号码>.jpg`

## License

MIT License
