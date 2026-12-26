# LiDAR Single-Tree Segmentation | 激光雷达点云单木分割

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.8+](https://img.shields.io/badge/Python-3.8%2B-green.svg)](https://www.python.org/)

[中文说明](#中文说明) | [English](#english)

---

<a id="中文说明"></a>

## 中文说明

### 项目简介

本项目基于三维激光雷达（LiDAR）点云数据，实现**树木点 / 非树木点二分类提取**与**单木分割（Individual Tree Segmentation）**全流程，结合随机森林（Random Forest）、DBSCAN 密度聚类与基于树干质心的树冠归类算法，完成复杂场景下的单木实例提取。

### 目录结构

```text
Single-Tree-Segmentation/
├── README.md
├── LICENSE
├── requirements.txt
├── randomForest.py             # Step 1: 特征提取与随机森林树木点二分类
├── DBSCAN.py                   # Step 2: DBSCAN 密度聚类去噪后处理
└── SingleTreeSegmentation.py   # Step 3: 树干树冠分离、树干聚类与树冠归类
```

### 环境依赖与运行方式

```bash
# 1. 安装依赖
pip install -r requirements.txt

# 2. 树木点与非树木点二分类
python randomForest.py
python DBSCAN.py

# 3. 树木点单木分割
python SingleTreeSegmentation.py
```

> **提示**：运行前请按需将脚本中的点云输入/输出文件路径修改为本地数据路径。

---

### 方法流程与结果展示

#### 1. 树木点提取（Random Forest + DBSCAN 后处理）

![树木点提取流程](https://github.com/user-attachments/assets/a5629963-a558-4ae3-8869-bc97c957a358)

1. **数据预处理**：可先对原始点云进行去噪、降采样与地面滤波（本项目未包含预处理脚本）。
2. **多维特征提取**：提取**高差**、**Z 坐标值**、**局部点云密度**与**回波强度** 4 维特征。
3. **随机森林二分类**：采用 `RandomForestClassifier`（`n_estimators=100`，`max_depth=30`，`min_samples_split=2`）区分树木点与非树木点。
4. **DBSCAN 聚类后处理**：针对建筑边缘存在少量稀疏误分类点的现象，利用 DBSCAN 剔除点数过小的离散噪声簇，显著提升树木点云完整性。

![随机森林初步分类结果](https://github.com/user-attachments/assets/d6cc4a92-4336-4e8c-b02c-52cace83e981)

![DBSCAN后处理效果](https://github.com/user-attachments/assets/7a75c77b-afe0-4ea8-9b71-f0c11f3d7ad8)
![最终二分类结果](https://github.com/user-attachments/assets/aefd0ac4-2ca3-47d4-aa04-679b76aace18)

#### 2. 单木分割（树干分离 → 树干聚类 → 树冠归类）

![单木分割流程](https://github.com/user-attachments/assets/b15ca7f3-56a0-4d06-be9f-9e5ba8eb4dba)

1. **树冠与树干分离**：绘制树木点 Z 坐标高度分布直方图，识别高度分布拐点作为最优分割阈值，实现树干与树冠分离。
2. **基于 DBSCAN 的树干聚类**：对树干点云执行 DBSCAN（`eps=0.5`，`min_samples=15`），识别各单木树干并剔除破碎噪声点：

![树干聚类分离效果](https://github.com/user-attachments/assets/d947cfbb-fe33-4572-84c2-9c9cffeb3735)

3. **基于绝对值距离的树冠归类**：计算各树干簇质心，采用 L1 绝对值距离将树冠点云匹配归类到对应树干，生成最终单木分割结果：

![单木分割结果1](https://github.com/user-attachments/assets/44b08262-081e-459c-8d62-5155393f45f4)
![单木分割结果2](https://github.com/user-attachments/assets/4576b33f-2f80-4687-b782-14fdcfc891f7)

### 适用性说明与改进方向

- **适用场景**：二分类参数依赖点云分布密度；基于高度阈值的单木分割更适用于树种与树高较一致的林区/行道树场景。
- **噪声敏感性**：需在分割前做好离群噪声点滤波，避免树木点误分。
- **后续改进**：可引入点云深度学习模型（如 RandLA-Net / PointNet++）替代随机森林完成树木提取，并结合几何/拓扑特征进一步提升树干质心定位精度。

---

<a id="english"></a>

## English

### Overview

A 3D LiDAR point cloud pipeline for **tree vs. non-tree binary classification** and **individual tree segmentation**:

1. **Tree Extraction (`randomForest.py` → `DBSCAN.py`)**: Extracts geometric & intensity features (height difference, Z coordinate, local density, intensity), classifies tree points with a Random Forest classifier (`n_estimators=100, max_depth=30, min_samples_split=2`), and removes sparse false positives along building edges via DBSCAN post-processing.
2. **Individual Tree Segmentation (`SingleTreeSegmentation.py`)**: Separates trunks and crowns via height-histogram thresholding, clusters individual trunks with DBSCAN (`eps=0.5, min_samples=15`), and assigns crown points to the nearest trunk centroid using L1 distance.

### Quick Start

```bash
pip install -r requirements.txt
python randomForest.py
python DBSCAN.py
python SingleTreeSegmentation.py
```

### License

Licensed under the [MIT License](LICENSE).
