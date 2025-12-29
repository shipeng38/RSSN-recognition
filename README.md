# RSSN-Recognition：基于高度图像的低可辨识度铁路轨枕序列号增强识别

[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.8+-green.svg)](https://www.python.org/)
[![PaddlePaddle](https://img.shields.io/badge/PaddlePaddle-2.5+-orange.svg)](https://www.paddlepaddle.org.cn/)

[English](README.md) | 简体中文

---

## 📋 项目简介

本仓库提供了论文《Enhanced Recognition of Low-Discernibility Railway Sleeper Serial Numbers via Dual-Stage Adaptive Image Enhancement and Position Prior-Guided Detection》的官方实现代码。
作者: shipeng


**重要说明：** 本项目基于 [PaddleOCR v3](https://github.com/PaddlePaddle/PaddleOCR) 进行定制化改进，专门针对工业场景下的低对比度字符识别任务。


## 🚀 快速开始

### 环境要求
```bash
# 系统要求
Python >= 3.8
PaddlePaddle >= 2.5.2
CUDA >= 11.6（GPU推理）
```

## 📂 项目结构
```
RSSN-Recognition/
├── configs/                    # 配置文件
│   ├── det/
│   │   └── ch_PP-OCRv3
│   │         └── RSSN_detection.yml   # 检测配置
│   └── rec/
│   │   └── PP-OCRv3
│   │         └── RSSN_detection.yml   # 检测配置
├── ppocr/                      # 核心模块
│   ├── modeling/
│   │      └── necks/
│   │          └── ppsa_fpn.py    # 🔴 PPSA-FPN实现
│   │          └── __init__.py     
├── DAIE/                      # 训练&推理脚本
│   └── DAIE.py                # 🔴 DAIE策略
│   └── demo.png                # demo 图像
├── tools/                      # 训练&推理脚本
│   ├── train.py
│   └── eval.py
├── pretrained_models/          # 预训练权重
│   ├── det_train
│   │       └── MobileNetV3_large_x0_5_pretrained.pdparams 
│   └── det_train
│           └── best_accuracy.pdparams 
├── requirements.txt            # Python依赖
├── README.md                   # 说明文档
└── LICENSE                     # Apache 2.0 开源协议
```


## 📦 预训练模型

### 检测模型（PPSA-FPN）
- **下载链接**：
  - https://paddleocr.bj.bcebos.com/pretrained/MobileNetV3_large_x0_5_pretrained.pdparams

### 识别模型（SVTR_LCNet + DAIE）
- **下载链接**：
  - https://www.paddleocr.ai/v2.10.0/ppocr/model_list.html#21

**下载后**，将模型放置在 `pretrained_models/` 目录：
```

**如果本工作对您的研究有帮助，请引用PaddleOCR**，本项目基于其优秀框架开发：
```bibtex
@misc{cui2025paddleocr30technicalreport,
      title={PaddleOCR 3.0 Technical Report}, 
      author={Cheng Cui and Ting Sun and Manhui Lin and Tingquan Gao and Yubo Zhang and Jiaxuan Liu and Xueqing Wang and Zelun Zhang and Changda Zhou and Hongen Liu and Yue Zhang and Wenyu Lv and Kui Huang and Yichao Zhang and Jing Zhang and Jun Zhang and Yi Liu and Dianhai Yu and Yanjun Ma},
      year={2025},
      eprint={2507.05595},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2507.05595}, 
}

@misc{cui2025paddleocrvlboostingmultilingualdocument,
      title={PaddleOCR-VL: Boosting Multilingual Document Parsing via a 0.9B Ultra-Compact Vision-Language Model}, 
      author={Cheng Cui and Ting Sun and Suyin Liang and Tingquan Gao and Zelun Zhang and Jiaxuan Liu and Xueqing Wang and Changda Zhou and Hongen Liu and Manhui Lin and Yue Zhang and Yubo Zhang and Handong Zheng and Jing Zhang and Jun Zhang and Yi Liu and Dianhai Yu and Yanjun Ma},
      year={2025},
      eprint={2510.14528},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2510.14528}, 
}
```


## 📄 开源协议

本项目采用 **Apache License 2.0** 开源协议 - 详见 [LICENSE](LICENSE) 文件。

**注意：** 本工作基于 [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) 开发，后者同样采用Apache 2.0协议。我们衷心感谢PaddlePaddle团队对开源社区的贡献。

---

## 🙏 致谢

- [PaddleOCR](https://github.com/PaddlePaddle/PaddleOCR) 提供优秀的OCR框架
- [PaddlePaddle](https://www.paddlepaddle.org.cn/) 提供深度学习平台
- 广东省合作轨枕生产工厂
- *Engineering Applications of Artificial Intelligence* 期刊编辑及审稿人

---

<p align="center">
  <b>⭐ 如果本项目对您有帮助，请点个Star！⭐</b>
</p>