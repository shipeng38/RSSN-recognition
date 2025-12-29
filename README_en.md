# RSSN-Recognition: Enhanced Recognition of Low-Discernibility Railway Sleeper Serial Numbers

[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)
[![Python](https://img.shields.io/badge/python-3.8+-green.svg)](https://www.python.org/)
[![PaddlePaddle](https://img.shields.io/badge/PaddlePaddle-2.5+-orange.svg)](https://www.paddlepaddle.org.cn/)

English | [简体中文](README_CN.md)

---

## 📋 Overview

This repository provides the official implementation code for the paper **"Enhanced Recognition of Low-Discernibility Railway Sleeper Serial Numbers via Dual-Stage Adaptive Image Enhancement and Position Prior-Guided Detection"**.
Author: shipeng


**Important Note:** This project is built upon [PaddleOCR v3](https://github.com/PaddlePaddle/PaddleOCR) with custom modifications specifically designed for low-contrast character recognition in industrial scenarios.


## 🚀 Quick Start

### Prerequisites
```bash
# System Requirements
Python >= 3.8
PaddlePaddle >= 2.5.2
CUDA >= 11.6 (for GPU inference)
```

## 📂 Project Structure
```
RSSN-Recognition/
├── configs/                    # Configuration files
│   ├── det/
│   │   └── ch_PP-OCRv3
│   │         └── RSSN_detection.yml   # Detection config
│   └── rec/
│   │   └── PP-OCRv3
│   │         └── RSSN_detection.yml   # Recognition config
├── ppocr/                      # Core modules
│   ├── modeling/
│   │      └── necks/
│   │          └── ppsa_fpn.py    # 🔴 PPSA-FPN implementation
│   │          └── __init__.py     
├── DAIE/                       # Training & inference scripts
│   └── DAIE.py                 # 🔴 DAIE strategy
│   └── demo.png                # Demo image
├── tools/                      # Training & inference scripts
│   ├── train.py
│   └── eval.py
├── pretrained_models/          # Pretrained weights
│   ├── det_train
│   │       └── MobileNetV3_large_x0_5_pretrained.pdparams 
│   └── rec_train
│           └── best_accuracy.pdparams 
├── requirements.txt            # Python dependencies
├── README.md                   # Documentation
└── LICENSE                     # Apache 2.0 License
```


## 📦 Pretrained Models

### Detection Model (PPSA-FPN)
- **Download Link**:
  - https://paddleocr.bj.bcebos.com/pretrained/MobileNetV3_large_x0_5_pretrained.pdparams

### Recognition Model (SVTR_LCNet + DAIE)
- **Download Link**:
  - https://www.paddleocr.ai/v2.10.0/ppocr/model_list.html#21

**After downloading**, place models in the `pretrained_models/` directory: