import numpy as np
import matplotlib.pyplot as plt
import os

def look_npy(file_path):
    if not os.path.exists(file_path):
        print(f"错误: 文件 {file_path} 不存在")
        return

    # 1. 加载数据
    data = np.load(file_path, allow_pickle=True)
    
    print("=" * 30)
    print(f"文件名: {os.path.basename(file_path)}")
    print(f"数据形状 (Shape): {data.shape}")
    print(f"数据类型 (Dtype): {data.dtype}")
    print(f"最小值 (Min): {np.min(data)}")
    print(f"最大值 (Max): {np.max(data)}")
    print("=" * 30)
    
    # 2. 打印部分内容
    print("前几个样本/数据点:")
    print(data[:2]) # 打印前两个
    
    # 3. 可视化 (如果是 2D 或 3D 数据)
    if len(data.shape) >= 2:
        plt.figure(figsize=(10, 5))
        
        if len(data.shape) == 2:
            # 假设是 (Samples, Features) 或 (Time, Subcarriers)
            plt.imshow(data.T, aspect='auto', cmap='jet')
            plt.title(f"2D Heatmap: {os.path.basename(file_path)}")
            plt.colorbar(label="Amplitude")
        elif len(data.shape) == 3:
            # 假设是 (Samples, Time, Features)
            # 画出第一个样本
            sample_data = data[0]
            plt.imshow(sample_data.T, aspect='auto', cmap='jet')
            plt.title(f"Sample 0 Heatmap: {os.path.basename(file_path)}")
            plt.colorbar(label="Amplitude")
            print("\n注: 检测到 3D 数据，已绘制第 0 个样本的热力图。")
            
        plt.xlabel("Time/Samples")
        plt.ylabel("Subcarriers/Features")
        plt.show()
    else:
        # 如果是一维标签数据
        plt.figure(figsize=(8, 4))
        plt.plot(data, 'o-')
        plt.title(f"1D Plot: {os.path.basename(file_path)}")
        plt.grid(True)
        plt.show()

if __name__ == "__main__":
    # 在这里输入你想查看的文件名
    file_to_check = "./self/X_dataset.npy" 
    
    # 也可以检查标签文件
    # file_to_check = "y_dataset.npy"
    
    look_npy(file_to_check)
