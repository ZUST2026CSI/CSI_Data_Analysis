# CSI Data Analysis

基于深度学习的 WiFi CSI（Channel State Information）数据分析与动作识别项目。本项目承接 `Esp32_csi_Employ` 采集到的原始数据，进行离线的数据预处理、特征提取、高级标注以及模型训练。

## 目录结构

*   `advanced_annotator.py`：高级 CSI 数据交互式标注与滑动窗口切片提取工具。支持批量处理 CSV，并包含基于 PCA 和 STFT 的降维与特征提取。支持对静止、躺下、跌倒、行走四类动作进行标注并导出为 NumPy 格式的数据集。
*   `generate_dataset.py`：数据集生成脚本，用于将原始/标注数据转换为模型可用的格式（如 1D CNN 需要的特征矩阵，或用于 SIFNet 的原始 192 子载波数据）。
*   `split_dataset.py`：数据集划分工具，用于将生成的数据集按比例划分为训练集、验证集和测试集。
*   `train_sifnet.py`：SIFNet1D（Scale-Invariant Fluctuation Network）核心训练脚本。该网络是一个抗幅值衰减、专注无量纲相对波动特征的多尺度融合模型，用于高精度的 3 分类动作识别（静止、跌倒、行走）。
*   `train_pytorch.py`：基础的 1D CNN 深度学习训练脚本。基于 PCA+STFT 提取的 4 维特征，用于 4 分类动作识别的基础训练与验证。
*   `DataNpy/`：用于存储转换后的 `.npy` 格式数据集以及模型输出产物（如 `best_sifnet_model.pth`，损失曲线图）。
*   `__pycache__/`，`.vscode/`，`.git/` 等：环境与版本控制相关目录。

## 核心模型 (SIFNet) 亮点

SIFNet (`train_sifnet.py`) 是本项目的核心模型：
- **多维度特征融合**：结合了无量纲相对幅值、相对一阶变化率、变异系数能量标量、跌倒专属短时陡峭冲击峰值等特征。
- **双流架构**：采用 CNN 瞬时爆发特征与 LSTM 时序记忆特征双流融合策略。
- **数据增强**：引入全局增益与频域选择性增益扰动数据增强，有效提升了不同测试距离及多径环境下的泛化能力。

## 工作流

1.  **数据标注与提取**: 运行 `advanced_annotator.py` 加载采集阶段生成的 `.csv` 序列数据，进行滑动窗口波形的截取、专家打标并保存特征。
2.  **数据清洗与划分**: 使用 `generate_dataset.py` 与 `split_dataset.py` 构建并划分最终的训练/验证/测试 NumPy 数据集。
3.  **模型训练**: 运行 `train_sifnet.py` (推荐) 或 `train_pytorch.py` 开始模型迭代，训练完成后最佳权重模型及指标曲线将保存在对应输出目录中。
