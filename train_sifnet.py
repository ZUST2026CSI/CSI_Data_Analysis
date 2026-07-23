import os
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import classification_report, confusion_matrix

# 防止 Matplotlib 中文显示乱码
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'Arial Unicode MS']
plt.rcParams['axes.unicode_minus'] = False

# ================= Configuration =================
DATA_DIR = r"F:\CSI_Data_Analysis\DataNpy\SIFNet1D\20260722"
MODEL_NAME = "SIFNet1D"
OUTPUT_DIR = os.path.join(r"F:\CSI_Data_Analysis\DataNpy", MODEL_NAME)

BATCH_SIZE = 32
EPOCHS = 100
LEARNING_RATE = 1e-3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLASSES = 3  # 已移除“躺下”标签，保留 3 类动作：0:静止/日常, 1:跌倒, 2:行走
IN_CHANNELS = 166  # 剔除了 26 个恒为 0 的空子载波

# ================= 1. PyTorch Dataset =================
class CSIRawDataset(Dataset):
    """
    针对方式 1 (X_raw) 的专用 Dataset。
    输入数据 X_raw 形状为 (N, 150, 192)，在内部转为 (N, 192, 150) 适配 PyTorch 1D CNN。
    训练时开启 augment=True 可进行全局与频域选择性随机增益扰动，极大地增强对不同测试距离和天线转角多径的泛化能力。
    """
    def __init__(self, X, y, augment=False):
        # 转换维度: (N, 150, 192) -> (N, 192, 150)
        self.X = torch.tensor(X, dtype=torch.float32).transpose(1, 2)
        
        # 剔除恒为 0 的空子载波 (26个)
        null_subcarriers = [0, 1, 2, 3, 4, 5, 32, 59, 60, 61, 62, 63, 64, 65, 
                            123, 124, 125, 126, 127, 128, 129, 130, 131, 132, 133, 191]
        valid_subcarriers = [i for i in range(192) if i not in null_subcarriers]
        self.X = self.X[:, valid_subcarriers, :]
        
        self.y = torch.tensor(y, dtype=torch.long)
        self.augment = augment

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        x_item = self.X[idx].clone()
        if self.augment:
            # 1. 全局增益缩放 (模拟不同测试距离与衰减 [0.5, 2.0])
            gain = torch.empty(1, 1).uniform_(0.5, 2.0)
            # 2. 频域选择性增益缩放 (模拟天线角度旋转与多径衰落对各子载波的差异化影响 [0.8, 1.2])
            channel_gain = torch.empty(self.X.shape[1], 1).uniform_(0.8, 1.2)
            x_item = x_item * gain * channel_gain
        return x_item, self.y[idx]


# ================= 2. SIFNet1D Architecture =================
class MultiScaleFluctuationBlock(nn.Module):
    """
    多尺度波动提取模块：同时捕捉快、中、慢三种时间尺度的动作波形起伏
    """
    def __init__(self, in_channels, out_channels):
        super().__init__()
        branch_channels = out_channels // 4
        
        # 1. 快速陡峭波动 (如跌倒冲击)
        self.b1 = nn.Conv1d(in_channels, branch_channels, kernel_size=3, padding=1)
        # 2. 中速平滑波动 (捕捉行走节奏多普勒起伏)
        self.b2 = nn.Conv1d(in_channels, branch_channels, kernel_size=7, padding=3)
        # 3. 慢速长包络波动
        self.b3 = nn.Conv1d(in_channels, branch_channels, kernel_size=15, padding=14, dilation=2)
        # 4. 全局特征分支
        self.b4 = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Conv1d(in_channels, branch_channels, kernel_size=1)
        )
        
        # 单样本实例归一化
        self.norm = nn.InstanceNorm1d(out_channels, affine=True)
        self.act = nn.ReLU()

    def forward(self, x):
        T = x.size(2)
        out1 = self.b1(x)
        out2 = self.b2(x)
        out3 = self.b3(x)
        out4 = F.interpolate(self.b4(x), size=T, mode='nearest')
        
        out = torch.cat([out1, out2, out3, out4], dim=1)
        out = self.norm(out)
        return self.act(out)


class SIFNet1D(nn.Module):
    """
    抗幅值衰减、专注无量纲相对波动特征的网络 (Scale-Invariant Fluctuation Network)
    3 类别硬核版：静止/日常(0)、跌倒(1)、行走(2)
    """
    def __init__(self, in_channels=192, num_classes=3):
        super().__init__()
        
        # 融合层：结合无量纲相对幅值 (192) + 相对一阶变化率 (192) + 变异系数 (1) + 持续能量 (1) + 姿态偏移 (1) + 尾部比率 (1) + 跌倒冲击峰值 (1) = 389 通道
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels * 2 + 5, 128, kernel_size=5, padding=2),
            nn.InstanceNorm1d(128, affine=True),
            nn.ReLU()
        )
        
        # 多尺度波动特征提取骨干
        self.layer1 = MultiScaleFluctuationBlock(128, 256)
        self.pool1 = nn.MaxPool1d(kernel_size=2) # 150 -> 75
        
        self.layer2 = MultiScaleFluctuationBlock(256, 256)
        
        # 1. CNN 瞬时特征流
        self.global_pool = nn.AdaptiveAvgPool1d(1) # 池化为 256 维
        
        # 2. LSTM 时序特征流
        self.lstm = nn.LSTM(
            input_size=256, 
            hidden_size=128, 
            num_layers=1, 
            batch_first=True, 
            bidirectional=True
        )
        
        # 动作分类器 (3 分类) - 双流融合 (256 CNN + 256 RNN = 512)
        self.classifier = nn.Sequential(
            nn.Linear(512, 128),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )

    def forward(self, x):
        # x 形状: (B, 192, 150)
        # Step A: 静态多径幅值基线 (时间中位数 median)
        x_base = torch.median(x, dim=2, keepdim=True).values # (B, 192, 1)
        x_base_stable = torch.clamp(x_base, min=1e-2)
        
        # Step B: 无量纲相对幅值波动率 (x - x_base) / x_base_stable
        x_rel = (x - x_base) / x_base_stable # (B, 192, 150)
        
        # Step C: 无量纲相对一阶时间差分率
        diff_rel = torch.diff(x_rel, dim=2)
        diff_rel = F.pad(diff_rel, (1, 0), mode='replicate') # 时序长度保持 150
        
        # Step D: 无量纲变异系数能量标量
        cv = torch.std(x, dim=2, keepdim=True) / x_base_stable # (B, 192, 1)
        cv_mean = torch.mean(cv, dim=1, keepdim=True).expand(-1, 1, x.size(2)) # (B, 1, 150)
        
        # Step E: 步频高频动态能量 (行走关键特征)
        diff_energy = torch.mean(torch.abs(diff_rel), dim=1, keepdim=True) # (B, 1, 150)
        
        # Step F: 姿态转换前后基线偏移标量
        start_level = torch.mean(x_rel[:, :, :30], dim=2, keepdim=True)
        end_level = torch.mean(x_rel[:, :, 120:], dim=2, keepdim=True)
        level_shift = torch.abs(end_level - start_level)
        shift_mean = torch.mean(level_shift, dim=1, keepdim=True).expand(-1, 1, x.size(2)) # (B, 1, 150)
        
        # Step G: 尾部静止能量衰减率
        head_std = torch.std(x_rel[:, :, :60], dim=2, keepdim=True)
        tail_std = torch.std(x_rel[:, :, 90:], dim=2, keepdim=True)
        tail_ratio = tail_std / (head_std + 1e-4)
        tail_ratio_mean = torch.mean(tail_ratio, dim=1, keepdim=True).expand(-1, 1, x.size(2)) # (B, 1, 150)
        
        # Step H: 跌倒专属短时陡峭冲击峰值标志 (跌倒极度敏感判据)
        impact_peak = torch.max(torch.abs(diff_rel), dim=2, keepdim=True).values
        impact_peak_mean = torch.mean(impact_peak, dim=1, keepdim=True).expand(-1, 1, x.size(2)) # (B, 1, 150)
        
        # Step I: 拼接全维度特征 (B, 389, 150)
        feat = torch.cat([x_rel, diff_rel, cv_mean, diff_energy, shift_mean, tail_ratio_mean, impact_peak_mean], dim=1)
        
        # Step J: 多尺度波形卷积提取
        out = self.stem(feat)
        out = self.layer1(out)
        out = self.pool1(out)
        out = self.layer2(out)
        
        # 分流 1: CNN 瞬时爆发特征
        feat_cnn = self.global_pool(out).squeeze(-1) # (B, 256)
        
        # 分流 2: LSTM 时序记忆特征
        out_lstm = out.transpose(1, 2) # (B, 75, 256)
        lstm_out, _ = self.lstm(out_lstm)
        feat_rnn = lstm_out.mean(dim=1) # (B, 256)
        
        # 双流特征融合 (拼接)
        feat_fused = torch.cat([feat_cnn, feat_rnn], dim=1) # (B, 512)
        
        # Step K: 3 分类决策
        return self.classifier(feat_fused)


# ================= 3. Main Training Script =================
def main():
    print("=" * 60)
    print(f"        CSI {MODEL_NAME} (3 分类模型: 静止, 跌倒, 行走) 训练程序")
    print("=" * 60)
    print(f"当前训练运行设备: {DEVICE}")
    print(f"模型保存目标文件夹: {OUTPUT_DIR}")
    
    # 确保输出目录存在
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    
    # 1. 加载原始数据集并剔除 Class 1 (躺下)
    print("\n正在加载原始数据集并剔除 '躺下 (Class 1)' 标签...")
    try:
        X_raw_train_all = np.load(os.path.join(DATA_DIR, "X_raw_train.npy"))
        y_train_raw = np.load(os.path.join(DATA_DIR, "y_train.npy"))
        X_raw_val_all = np.load(os.path.join(DATA_DIR, "X_raw_val.npy"))
        y_val_raw = np.load(os.path.join(DATA_DIR, "y_val.npy"))
        X_raw_test_all = np.load(os.path.join(DATA_DIR, "X_raw_test.npy"))
        y_test_raw = np.load(os.path.join(DATA_DIR, "y_test.npy"))
    except FileNotFoundError as e:
        print(f"[错误] 未能找到原始数据文件: {e}")
        return

    def filter_and_remap(X, y):
        mask = (y != 1) # 过滤掉 1 (躺下)
        X_filtered = X[mask]
        y_filtered = y[mask]
        # 重映射: 0 -> 0 (静止/日常), 2 -> 1 (跌倒), 3 -> 2 (行走)
        y_remapped = np.where(y_filtered == 2, 1, np.where(y_filtered == 3, 2, y_filtered))
        return X_filtered, y_remapped

    X_raw_train, y_train = filter_and_remap(X_raw_train_all, y_train_raw)
    X_raw_val, y_val = filter_and_remap(X_raw_val_all, y_val_raw)
    X_raw_test, y_test = filter_and_remap(X_raw_test_all, y_test_raw)

    print(f"  - 训练集 3 分类形状: {X_raw_train.shape} | 标签: {y_train.shape}")
    print(f"  - 验证集 3 分类形状: {X_raw_val.shape}   | 标签: {y_val.shape}")
    print(f"  - 测试集 3 分类形状: {X_raw_test.shape}  | 标签: {y_test.shape}")
    
    # 2. 构建 DataLoader (训练集开启增益扰动数据增强)
    train_dataset = CSIRawDataset(X_raw_train, y_train, augment=True)
    val_dataset = CSIRawDataset(X_raw_val, y_val, augment=False)
    test_dataset = CSIRawDataset(X_raw_test, y_test, augment=False)
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    # 3. 初始化模型、损失函数与优化器 (对于 3 分类：强化跌倒[类 1]权重至 1.4)
    class_weights = torch.tensor([1.0, 1.4, 1.1], dtype=torch.float32).to(DEVICE)
    model = SIFNet1D(in_channels=IN_CHANNELS, num_classes=NUM_CLASSES).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=class_weights)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=1e-4)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=0.5, patience=10)
    
    # 4. 训练循环
    best_val_acc = 0.0
    model_save_path = os.path.join(OUTPUT_DIR, "best_sifnet_model.pth")
    
    train_losses, val_losses = [], []
    train_accs, val_accs = [], []
    
    print("\n开始模型训练...")
    for epoch in range(1, EPOCHS + 1):
        # 训练阶段
        model.train()
        running_loss, correct_train, total_train = 0.0, 0, 0
        
        for inputs, targets in train_loader:
            inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
            
            optimizer.zero_grad()
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            loss.backward()
            optimizer.step()
            
            running_loss += loss.item() * inputs.size(0)
            _, predicted = outputs.max(1)
            total_train += targets.size(0)
            correct_train += predicted.eq(targets).sum().item()
            
        epoch_loss = running_loss / total_train
        epoch_acc = correct_train / total_train
        train_losses.append(epoch_loss)
        train_accs.append(epoch_acc)
        
        # 验证阶段
        model.eval()
        val_running_loss, correct_val, total_val = 0.0, 0, 0
        
        with torch.no_grad():
            for inputs, targets in val_loader:
                inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
                outputs = model(inputs)
                loss = criterion(outputs, targets)
                
                val_running_loss += loss.item() * inputs.size(0)
                _, predicted = outputs.max(1)
                total_val += targets.size(0)
                correct_val += predicted.eq(targets).sum().item()
                
        val_loss = val_running_loss / total_val
        val_acc = correct_val / total_val
        val_losses.append(val_loss)
        val_accs.append(val_acc)
        
        # 学习率调整
        scheduler.step(val_acc)
        
        print(f"Epoch [{epoch:02d}/{EPOCHS}] | Train Loss: {epoch_loss:.4f} | Train Acc: {epoch_acc*100:.2f}% | Val Loss: {val_loss:.4f} | Val Acc: {val_acc*100:.2f}%")
        
        # 保存最佳模型
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), model_save_path)
            print(f"  --> [Saved Checkpoint] 保存最佳验证模型至: {model_save_path} (Acc: {val_acc*100:.2f}%)")
            
    print("\n训练过程完成！")
    print(f"最佳验证集准确率: {best_val_acc*100:.2f}%")
    
    # 5. 加载最佳模型并进行测试集评估
    print(f"\n正在加载最佳模型权重评估测试集: {model_save_path}")
    model.load_state_dict(torch.load(model_save_path))
    model.eval()
    
    correct_test, total_test = 0, 0
    test_preds, test_targets = [], []
    
    with torch.no_grad():
        for inputs, targets in test_loader:
            inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            
            total_test += targets.size(0)
            correct_test += predicted.eq(targets).sum().item()
            test_preds.extend(predicted.cpu().numpy())
            test_targets.extend(targets.cpu().numpy())
            
    test_acc = correct_test / total_test
    print(f"\n" + "=" * 60)
    print(f"          [测试集 3 分类最终评估] 准确率: {test_acc*100:.2f}%")
    print("=" * 60)
    print("\n详细 3 分类评估报告 (Classification Report):")
    print(classification_report(test_targets, test_preds, target_names=["0: 静止/日常", "1: 跌倒 (Falling)", "2: 行走 (Walking)"], digits=4))
    
    # 5.5 全量数据集 (All Data) 回测评估
    print("\n" + "=" * 60)
    print("        [全量 3 分类数据集 (共240样本) 回测评估报告]")
    print("=" * 60)
    X_all_raw = np.concatenate([X_raw_train, X_raw_val, X_raw_test], axis=0)
    y_all = np.concatenate([y_train, y_val, y_test], axis=0)
    all_dataset = CSIRawDataset(X_all_raw, y_all, augment=False)
    all_loader = DataLoader(all_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    correct_all, total_all = 0, 0
    all_preds, all_targets = [], []
    
    with torch.no_grad():
        for inputs, targets in all_loader:
            inputs, targets = inputs.to(DEVICE), targets.to(DEVICE)
            outputs = model(inputs)
            _, predicted = outputs.max(1)
            
            total_all += targets.size(0)
            correct_all += predicted.eq(targets).sum().item()
            all_preds.extend(predicted.cpu().numpy())
            all_targets.extend(targets.cpu().numpy())
            
    all_acc = correct_all / total_all
    print(f"全量 3 分类数据集准确率: {all_acc*100:.2f}% (正确识别 {correct_all}/{total_all} 样本)")
    print("\n全量 3 分类评估报告 (All-Data 3-Class Classification Report):")
    print(classification_report(all_targets, all_preds, target_names=["0: 静止/日常", "1: 跌倒 (Falling)", "2: 行走 (Walking)"], digits=4))
    
    # 6. 绘制 Loss & Accuracy 训练曲线并保存
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    ax1.plot(train_losses, label="Train Loss", color="#1f77b4", linewidth=2)
    ax1.plot(val_losses, label="Val Loss", color="#d62728", linewidth=2)
    ax1.set_title(f"{MODEL_NAME} 损失曲线 (Loss Curve)", fontsize=12, fontweight='bold')
    ax1.set_xlabel("Epoch")
    ax1.set_ylabel("Loss")
    ax1.grid(True, alpha=0.3)
    ax1.legend()
    
    ax2.plot(train_accs, label="Train Acc", color="#2ca02c", linewidth=2)
    ax2.plot(val_accs, label="Val Acc", color="#ff7f0e", linewidth=2)
    ax2.set_title(f"{MODEL_NAME} 准确率曲线 (Accuracy Curve)", fontsize=12, fontweight='bold')
    ax2.set_xlabel("Epoch")
    ax2.set_ylabel("Accuracy")
    ax2.grid(True, alpha=0.3)
    ax2.legend()
    
    curve_path = os.path.join(OUTPUT_DIR, "sifnet_training_curves.png")
    plt.tight_layout()
    plt.savefig(curve_path, dpi=150)
    plt.close()
    print(f"训练曲线图已保存至: {curve_path}")

if __name__ == "__main__":
    main()
