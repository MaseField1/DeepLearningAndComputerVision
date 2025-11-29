# PlantDoc植物病害识别项目

## 项目简介

本项目基于PlantDoc数据集，实现了多种机器学习方法进行植物病害识别与分类，包括：
- 深度特征提取 + SVM分类器
- 预训练Transformer模型
- 数据增强 + 超参数优化

## 环境配置

### 依赖安装

```bash
pip install -r requirements.txt
```

### 主要依赖

- PyTorch >= 1.9.0
- TensorFlow >= 2.13.0
- torchvision >= 0.10.0
- scikit-learn >= 0.24.0
- matplotlib, seaborn, numpy, tqdm

## 数据集准备

1. 下载PlantDoc数据集
2. 确保数据集结构如下：
```
PlantDoc/
├── TRAIN/
│   ├── Apple leaf/
│   ├── Apple rust leaf/
│   └── ...
└── TEST/
    ├── Apple leaf/
    ├── Apple rust leaf/
    └── ...
```

## 代码文件说明

### 1. 特征提取+SVM.py
- **功能**: 使用MobileNetV2提取特征，然后用SVM分类
- **运行**: `python 特征提取+SVM.py`
- **输出**: 混淆矩阵、分类报告、测试集准确率

### 2. 特征提取+SVM+超参数对比.py
- **功能**: 对比不同MobileNetV2深度(alpha)和SVM参数(C值)
- **运行**: `python 特征提取+SVM+超参数对比.py`
- **输出**: 超参数对比曲线图

### 3. 预训练+transformer.py
- **功能**: 使用预训练ViT-B/16模型进行端到端训练
- **运行**: `python 预训练+transformer.py`
- **输出**: 训练过程日志、最佳模型权重、混淆矩阵

### 4. 数据增强+预训练+transformer+超参数对比.py
- **功能**: 使用强化数据增强和超参数网格搜索
- **运行**: `python 数据增强+预训练+transformer+超参数对比.py`
- **输出**: 学习率对比曲线、最佳模型权重、详细评估结果

## 运行流程

### 方法一：特征提取 + SVM

```bash
# 基础版本
python 特征提取+SVM.py

# 超参数对比版本
python 特征提取+SVM+超参数对比.py
```

### 方法二：Transformer模型

```bash
# 基础Transformer训练
python 预训练+transformer.py

# 数据增强 + 超参数优化
python 数据增强+预训练+transformer+超参数对比.py
```

## 实验结果

实验结果将保存在以下位置：
- 模型权重: `best_vit_*.pth`
- 混淆矩阵图片: `transform-Confusion-Matrix.jpg`
- 学习率对比图: `loss & lr & ACC.png`

## 注意事项

1. **GPU要求**: Transformer模型训练建议使用GPU，CPU训练会非常慢
2. **内存要求**: 建议至少8GB内存
3. **训练时间**: 
   - SVM方法: 约10-30分钟
   - Transformer方法: 约1-3小时(取决于GPU)
4. **Windows用户**: 代码中已设置`num_workers=0`以避免Windows下的多进程问题

## 项目结构

```
源码/
├── 特征提取+SVM.py
├── 特征提取+SVM+超参数对比.py
├── 预训练+transformer.py
├── 数据增强+预训练+transformer+超参数对比.py
├── requirements.txt
├── README.md
└── 实验报告.md
```

## 引用

如果使用本项目，请引用PlantDoc数据集原始论文：

```
Singh, D., Jain, N., Jain, P., Kayal, P., Kumawat, S., & Batra, N. (2020). 
PlantDoc: A Dataset for Visual Plant Disease Detection. 
In Proceedings of the 35th AAAI Conference on Artificial Intelligence.
```

## 联系方式

如有问题，请提交Issue或联系项目维护者。


