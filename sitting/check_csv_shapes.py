import os
import pandas as pd

# 配置路径
base_dir = os.path.dirname(os.path.abspath(__file__))
csv_dir = os.path.join(base_dir, 'csv_python')
output_file = os.path.join(base_dir, 'csv_shapes.txt')

if not os.path.exists(csv_dir):
    print(f"错误: 目录不存在 -> {csv_dir}")
else:
    # 获取所有 csv 文件
    csv_files = [f for f in os.listdir(csv_dir) if f.endswith('.csv')]
    
    with open(output_file, 'w', encoding='utf-8') as f:
        f.write(f"{'文件名':<50} | {'形状 (行, 列)':<20}\n")
        f.write("-" * 75 + "\n")
        
        for csv_file in csv_files:
            file_path = os.path.join(csv_dir, csv_file)
            try:
                # 读取并获取形状
                df = pd.read_csv(file_path, header=None)
                shape_str = str(df.shape)
                f.write(f"{csv_file:<50} | {shape_str:<20}\n")
                print(f"已记录: {csv_file} -> {shape_str}")
            except Exception as e:
                f.write(f"{csv_file:<50} | 出错: {e}\n")
                print(f"处理失败: {csv_file}")

    print(f"\n任务完成！形状信息已保存至: {output_file}")
