import numpy as np
from sklearn.model_selection import train_test_split
import os

# 设置数据集目录 (指向最新合并数据集目录 20260722)
data_dir = r"F:\CSI_Data_Analysis\DataNpy\CSI1DCNN\20260722"

# 定义文件路径
x_path = os.path.join(data_dir, "X_train.npy")
x_raw_path = os.path.join(data_dir, "X_raw_train.npy")
y_path = os.path.join(data_dir, "y_train.npy")

# 备份文件路径 (如果已经备份过，则直接优先加载备份的全量数据)
x_all_path = os.path.join(data_dir, "X_all.npy")
x_raw_all_path = os.path.join(data_dir, "X_raw_all.npy")
y_all_path = os.path.join(data_dir, "y_all.npy")

# 1. 优先从 _all 读取全量数据集，避免多次划分导致数据损坏
if os.path.exists(x_all_path) and os.path.exists(y_all_path):
    print("检测到全量备份数据，正在读取全量数据进行划分...")
    X = np.load(x_all_path)
    y = np.load(y_all_path)
    X_raw = np.load(x_raw_all_path) if os.path.exists(x_raw_all_path) else None
else:
    print("读取原始数据集并创建全量备份...")
    X = np.load(x_path)
    y = np.load(y_path)
    X_raw = np.load(x_raw_path) if os.path.exists(x_raw_path) else None
    
    # 备份全量数据
    np.save(x_all_path, X)
    np.save(y_all_path, y)
    if X_raw is not None:
        np.save(x_raw_all_path, X_raw)

print(f"全量数据集 Shapes: X={X.shape}, y={y.shape}" + (f", X_raw={X_raw.shape}" if X_raw is not None else ""))

# 验证数据量
if len(X) < 10:
    print("错误: 数据集样本量少于 10 个，无法进行有效划分。")
    exit(1)

# 2. 生成索引划分 (确保 X, X_raw, y 三者按同一索引切片，绝对无偏差)
indices = np.arange(len(X))

# 第一步切分：70% 训练集，30% 临时集 (验证+测试)
idx_train, idx_temp, y_train, y_temp = train_test_split(
    indices, y, test_size=0.3, stratify=y, random_state=42
)

# 第二步切分：临时集各 50% 分给验证集 (15%) 和 测试集 (15%)
idx_val, idx_test, y_val, y_test = train_test_split(
    idx_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42
)

# 3. 切割 X 和 X_raw 数据
X_train, X_val, X_test = X[idx_train], X[idx_val], X[idx_test]

if X_raw is not None:
    X_raw_train, X_raw_val, X_raw_test = X_raw[idx_train], X_raw[idx_val], X_raw[idx_test]

# 4. 保存划分子集
np.save(os.path.join(data_dir, "X_train.npy"), X_train)
np.save(os.path.join(data_dir, "y_train.npy"), y_train)

np.save(os.path.join(data_dir, "X_val.npy"), X_val)
np.save(os.path.join(data_dir, "y_val.npy"), y_val)

np.save(os.path.join(data_dir, "X_test.npy"), X_test)
np.save(os.path.join(data_dir, "y_test.npy"), y_test)

if X_raw is not None:
    np.save(os.path.join(data_dir, "X_raw_train.npy"), X_raw_train)
    np.save(os.path.join(data_dir, "X_raw_val.npy"), X_raw_val)
    np.save(os.path.join(data_dir, "X_raw_test.npy"), X_raw_test)

print("\n" + "="*50)
print("数据集划分成功！统计结果如下：")
print(f"  - 总样本数: {len(X)}")
print(f"  - 训练集 (Train): {len(X_train)} 样本 | X Shape: {X_train.shape}" + (f" | X_raw Shape: {X_raw_train.shape}" if X_raw is not None else ""))
print(f"  - 验证集 (Val)  : {len(X_val)} 样本 | X Shape: {X_val.shape}" + (f" | X_raw Shape: {X_raw_val.shape}" if X_raw is not None else ""))
print(f"  - 测试集 (Test) : {len(X_test)} 样本 | X Shape: {X_test.shape}" + (f" | X_raw Shape: {X_raw_test.shape}" if X_raw is not None else ""))
print("="*50)
