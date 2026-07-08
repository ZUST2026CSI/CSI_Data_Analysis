import os
import glob
import numpy as np
import pandas as pd
from scipy import signal
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import csiread

# ================= 参数配置 =================
CSI_SAMPLE_RATE = 1000   # 采样率 (Hz)
HIGHPASS_CUTOFF = 0.5    # 高通截止频率 (Hz)，去除静态分量
STFT_NPERSEG = 256       # STFT 窗口大小
STFT_NOVERLAP = 240      # STFT 重叠大小
STFT_NFFT = 1024         # FFT 点数

# ================= 核心处理函数 =================

def get_csi_ratio_complex(csidata):
    """
    提取天线间的 CSI Ratio (复数形式)，消除 CFO/SFO 相位噪声
    """
    csi_matrix = csidata.get_scaled_csi()[:, :, 0:3, 0] 
    ant1 = csi_matrix[:, :, 0]
    ant2 = csi_matrix[:, :, 1]
    csi_ratio = ant1 * np.conj(ant2)
    return csi_ratio

def apply_highpass_filter_complex(data, fs=CSI_SAMPLE_RATE, cutoff=HIGHPASS_CUTOFF, order=4):
    """
    对复数信号做 Butterworth 高通滤波，去除静态分量
    """
    nyq = 0.5 * fs
    wn = cutoff / nyq
    b, a = signal.butter(order, wn, btype='high', analog=False)
    filtered = np.zeros_like(data, dtype=complex)
    for i in range(data.shape[1]):
        r = signal.filtfilt(b, a, data[:, i].real.astype(float))
        img = signal.filtfilt(b, a, data[:, i].imag.astype(float))
        filtered[:, i] = r + 1j * img
    return filtered

def compute_spectrogram(f_path):
    """
    计算单个文件的多子载波累加时频图
    """
    csidata = csiread.Intel(f_path)
    csidata.read()
    if hasattr(csidata, 'get_total_rss'):
        csidata.get_total_rss()
        
    csi_ratio = get_csi_ratio_complex(csidata)
    hp_csi_ratio = apply_highpass_filter_complex(csi_ratio)
    
    averaged_spec = None
    f_shifted = None
    t_arr = None
    
    for i in range(hp_csi_ratio.shape[1]):
        f, t, Zxx = signal.stft(
            hp_csi_ratio[:, i], 
            fs=CSI_SAMPLE_RATE, 
            nperseg=STFT_NPERSEG, 
            noverlap=STFT_NOVERLAP, 
            nfft=STFT_NFFT, 
            return_onesided=False
        )
        Zxx_shifted = np.fft.fftshift(Zxx, axes=0)
        f_shifted = np.fft.fftshift(f)
        spec = np.abs(Zxx_shifted)
        
        if averaged_spec is None:
            averaged_spec = spec
            t_arr = t
        else:
            averaged_spec += spec
            
    averaged_spec /= hp_csi_ratio.shape[1]
    return f_shifted, t_arr, averaged_spec, csidata

# ================= 主分析程序 =================

def main():
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    
    workspace_dir = os.path.dirname(os.path.abspath(__file__))
    dir0 = os.path.join(workspace_dir, "反射频移", "reflect0")
    dir1 = os.path.join(workspace_dir, "反射频移", "reflect1")
    
    files0 = sorted(glob.glob(os.path.join(dir0, "*.dat")))
    files1 = sorted(glob.glob(os.path.join(dir1, "*.dat")))
    
    if not files0 or not files1:
        print("错误: 未找到 reflect0 或 reflect1 数据文件。")
        return
        
    print(f"检测到 reflect0 (环境平静) 总文件数: {len(files0)}")
    print(f"检测到 reflect1 (小球单摆) 总文件数: {len(files1)}")
    
    # 1. 使用全部 reflect0 文件计算平均环境底噪
    print("\n正在从全部 reflect0 文件中提取高精度基准噪声底...")
    noise_specs = []
    f_shifted = None
    for idx, f_path in enumerate(files0):
        f_shifted, _, spec, _ = compute_spectrogram(f_path)
        noise_specs.append(spec)
        if (idx + 1) % 4 == 0 or (idx + 1) == len(files0):
            print(f"  已处理 reflect0: {idx + 1}/{len(files0)}")
            
    mean_noise_spec = np.mean(noise_specs, axis=(0, 2))
    
    # 常数定义 (工作频段固定为 2.4 GHz)
    g = 9.80665
    c = 3e8
    lambda_24 = c / 2.4e9  # 波长 = 12.50 cm
    
    # 门限设为 2.0 dB
    db_threshold_margin = 2.0 
    
    # 只关注 3 Hz 到 100 Hz
    pos_mask = (f_shifted >= 3) & (f_shifted <= 100)
    f_pos = f_shifted[pos_mask]
    noise_pos = mean_noise_spec[pos_mask]
    noise_db = 10 * np.log10(noise_pos + 1e-12)
    
    # 2. 遍历分析全部 reflect1 文件
    print("\n正在对全部 reflect1 文件进行单摆与多普勒速度解算...")
    results_list = []
    
    # 为代表性分段保留画图数据
    rep_file = files1[0]
    rep_spec = None
    rep_t = None
    rep_envelope = None
    rep_smoothed_envelope = None
    
    for idx, f_path in enumerate(files1):
        try:
            filename = os.path.basename(f_path)
            f_s, t, spec, csidata = compute_spectrogram(f_path)
            
            # (A) 计算当前段的最大 SNR，判断信号是否过弱
            spec_pos = spec[pos_mask, :]
            spec_db = 10 * np.log10(spec_pos + 1e-12)
            snr_matrix = spec_db - noise_db[:, None]
            max_snr = np.max(snr_matrix)
            
            f_max_hz = np.nan
            v_max_24 = np.nan
            status = "正常"
            
            envelope = []
            if max_snr >= db_threshold_margin:
                # 信号足够强，提取包络线
                for col_idx in range(spec_pos.shape[1]):
                    col_db = spec_db[:, col_idx]
                    valid_idx = np.where(col_db > noise_db + db_threshold_margin)[0]
                    if len(valid_idx) > 0:
                        envelope.append(f_pos[valid_idx[-1]])
                    else:
                        envelope.append(0.0)
                envelope = np.array(envelope)
                smoothed_envelope = signal.medfilt(envelope, kernel_size=5)
                
                non_zeros = smoothed_envelope[smoothed_envelope > 0]
                if len(non_zeros) > 0:
                    f_max_hz = np.percentile(non_zeros, 95)
                    v_max_24 = f_max_hz * lambda_24 / 2
            else:
                status = "信号过弱"
                envelope = np.zeros(spec_pos.shape[1])
                smoothed_envelope = np.zeros(spec_pos.shape[1])
                
            # 保存代表性数据用于绘图
            if f_path == rep_file:
                rep_spec = spec
                rep_t = t
                rep_envelope = envelope
                rep_smoothed_envelope = smoothed_envelope
                
            # (B) 相位 FFT 提取摆动周期
            csi_ratio = get_csi_ratio_complex(csidata)
            phase = np.unwrap(np.angle(csi_ratio), axis=0)
            hp_phase = np.zeros_like(phase)
            nyq = 0.5 * CSI_SAMPLE_RATE
            b, a = signal.butter(4, HIGHPASS_CUTOFF / nyq, btype='high')
            for i in range(phase.shape[1]):
                hp_phase[:, i] = signal.filtfilt(b, a, phase[:, i])
            pca_phase = PCA(n_components=1).fit_transform(hp_phase).flatten()
            
            # FFT
            n_pts = len(pca_phase)
            pca_win = pca_phase * signal.windows.hann(n_pts)
            fft_vals = np.fft.rfft(pca_win, n=4096)
            fft_freqs = np.fft.rfftfreq(4096, d=1.0/CSI_SAMPLE_RATE)
            fft_mag = np.abs(fft_vals)
            
            mask = (fft_freqs >= 0.6) & (fft_freqs <= 5.0)
            fft_freqs_masked = fft_freqs[mask]
            fft_mag_masked = fft_mag[mask]
            
            peak_idx = np.argmax(fft_mag_masked)
            f_pendulum = fft_freqs_masked[peak_idx]
            T_pendulum = 1.0 / f_pendulum
            L_est = g * (T_pendulum / (2 * np.pi))**2
            
            results_list.append({
                '文件名': filename,
                '状态': status,
                '最大SNR_dB': max_snr,
                '摆动频率_Hz': f_pendulum,
                '摆动周期_s': T_pendulum,
                '理论摆长_m': L_est,
                '最大多普勒频移_Hz': f_max_hz,
                '速度_2.4GHz_ms': v_max_24
            })
            
        except Exception as e:
            print(f"  处理文件 {filename} 时出错: {e}")
            
        if (idx + 1) % 4 == 0 or (idx + 1) == len(files1):
            print(f"  已处理 reflect1: {idx + 1}/{len(files1)}")
            
    # 3. 将结果导出到 DataFrame 并保存为 CSV
    df = pd.DataFrame(results_list)
    csv_output = os.path.join(workspace_dir, "反射频移_全部文件分析结果.csv")
    df.to_csv(csv_output, index=False, encoding='utf-8-sig')
    print(f"\n[数据导出] 成功将全部 {len(df)} 个文件的分析结果导出至: {csv_output}")
    
    # 4. 计算全局统计信息（过滤掉信号过弱的段）
    valid_df = df[df['状态'] == '正常']
    print("\n" + "="*60)
    print("                 CSI 全样本多普勒分析统计报告 (@ 2.4 GHz)")
    print("="*60)
    print(f"总文件数: {len(df)} | 正常解析文件数: {len(valid_df)} | 信号过弱文件数: {len(df) - len(valid_df)}")
    
    print(f"1. 摆动周期统计 (T, 基于全部 24 个文件):")
    print(f"   - 均值: {df['摆动周期_s'].mean():.3f} 秒 (Std: {df['摆动周期_s'].std():.3f})")
    print(f"   - 范围: {df['摆动周期_s'].min():.3f} - {df['摆动周期_s'].max():.3f} 秒")
    print(f"   - 理论摆长均值: {df['理论摆长_m'].mean():.3f} 米")
    
    if len(valid_df) > 0:
        print(f"2. 最大多普勒频移统计 (fd_max, 基于 {len(valid_df)} 个正常文件):")
        print(f"   - 均值: {valid_df['最大多普勒频移_Hz'].mean():.2f} Hz (Std: {valid_df['最大多普勒频移_Hz'].std():.2f})")
        print(f"   - 范围: {valid_df['最大多普勒频移_Hz'].min():.2f} - {valid_df['最大多普勒频移_Hz'].max():.2f} Hz")
        print(f"3. 速度反推统计 (v_max, 基于正常文件, @ 2.4 GHz):")
        print(f"   - 均值最大速度: {valid_df['速度_2.4GHz_ms'].mean():.3f} m/s (范围: {valid_df['速度_2.4GHz_ms'].min():.3f} - {valid_df['速度_2.4GHz_ms'].max():.3f} m/s)")
    else:
        print("\n[警告] 没有文件信号强度超过 2.0 dB 门限，无法进行速度统计。")
    print("="*60)
    
    # ================= 绘图可视化 (4子图) =================
    fig, axes = plt.subplots(2, 2, figsize=(16, 12))
    
    # Subplot 1: PSD 噪声底与摆动信号对比
    psd_noise = mean_noise_spec
    psd_signal = np.mean(rep_spec, axis=1)
    axes[0, 0].plot(f_shifted, 10 * np.log10(psd_noise + 1e-12), 'r-', label='reflect0 (环境噪声底)')
    axes[0, 0].plot(f_shifted, 10 * np.log10(psd_signal + 1e-12), 'b-', label='reflect1 (代表性信号)')
    axes[0, 0].set_title("功率谱密度 (PSD) 全局对比")
    axes[0, 0].set_xlabel("频率 (Hz)")
    axes[0, 0].set_ylabel("功率 (dB)")
    axes[0, 0].set_xlim(-100, 100)
    axes[0, 0].grid(True, alpha=0.3)
    axes[0, 0].legend()
    
    # Subplot 2: 单摆摆动周期的直方图分布
    axes[0, 1].hist(df['摆动周期_s'], bins=10, color='skyblue', edgecolor='black', alpha=0.7)
    axes[0, 1].axvline(df['摆动周期_s'].mean(), color='red', linestyle='--', linewidth=2, label=f"均值: {df['摆动周期_s'].mean():.3f}s")
    axes[0, 1].set_title("全部文件：单摆周期 (T) 分布直方图")
    axes[0, 1].set_xlabel("周期 (秒)")
    axes[0, 1].set_ylabel("样本个数")
    axes[0, 1].legend()
    axes[0, 1].grid(True, alpha=0.3)
    
    # Subplot 3: 2.4 GHz 下小球最大速度的直方图分布 (仅统计正常段)
    if len(valid_df) > 0:
        axes[1, 0].hist(valid_df['速度_2.4GHz_ms'], bins=10, color='lightgreen', edgecolor='black', alpha=0.7)
        axes[1, 0].axvline(valid_df['速度_2.4GHz_ms'].mean(), color='red', linestyle='--', linewidth=2, label=f"均值: {valid_df['速度_2.4GHz_ms'].mean():.3f} m/s")
        axes[1, 0].set_title("全部文件：最大速度 (v_max @ 2.4 GHz) 分布")
        axes[1, 0].set_xlabel("最大速度 (m/s)")
        axes[1, 0].set_ylabel("样本个数")
        axes[1, 0].legend()
    else:
        axes[1, 0].text(0.5, 0.5, "无可用的正常速度数据", ha='center', va='center')
    axes[1, 0].grid(True, alpha=0.3)
    
    # Subplot 4: 代表性时频图与多普勒包络线
    extent = [0, rep_t[-1], f_shifted[0], f_shifted[-1]]
    im = axes[1, 1].imshow(10 * np.log10(rep_spec + 1e-12), aspect='auto', origin='lower', cmap='jet', extent=extent, alpha=0.8)
    axes[1, 1].axhline(0, color='white', linestyle='--', alpha=0.5)
    if len(rep_envelope[rep_envelope > 0]) > 0:
        axes[1, 1].plot(rep_t, rep_envelope, 'w.', markersize=2, label='门限检测点')
        axes[1, 1].plot(rep_t, rep_smoothed_envelope, 'm-', linewidth=2, label='平滑包络线')
        
    # 添加速度右 Y 轴
    ax1 = axes[1, 1]
    ax2 = ax1.twinx()
    ax2.set_ylim(-40 * lambda_24 / 2, 40 * lambda_24 / 2)
    ax2.set_ylabel("反推速度 (m/s, @ 2.4 GHz)", color='magenta')
    
    ax1.set_title(f"代表性分段时频图与包络线 ({os.path.basename(rep_file)})")
    ax1.set_xlabel("时间 (秒)")
    ax1.set_ylabel("多普勒频移 (Hz)")
    ax1.set_ylim(-40, 40)
    fig.colorbar(im, ax=ax1, label="能量功率 (dB)")
    ax1.legend(loc='upper left')
    ax1.grid(True, alpha=0.3)
    
    plt.tight_layout()
    output_img = os.path.join(workspace_dir, "反射频移_分析结果.png")
    plt.savefig(output_img, dpi=150)
    plt.close()
    print(f"\n[可视化] 成功生成全局统计对比图并保存至: {output_img}")

if __name__ == "__main__":
    main()
