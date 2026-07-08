import os
import glob
import numpy as np
from scipy import signal
from scipy.optimize import curve_fit
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
import csiread

# ================= 参数配置 =================
CSI_SAMPLE_RATE = 1000   # 采样率 (Hz)
HIGHPASS_CUTOFF = 0.5    # 高通截止频率 (Hz)，去除静态分量
STFT_NPERSEG = 256       # STFT 窗口大小
STFT_NOVERLAP = 240      # STFT 重叠大小
STFT_NFFT = 1024         # FFT 点数

def get_csi_ratio_complex(csidata):
    """
    提取复数 CSI Ratio
    """
    csi_matrix = csidata.get_scaled_csi()[:, :, 0:3, 0] 
    ant1 = csi_matrix[:, :, 0]
    ant2 = csi_matrix[:, :, 1]
    return ant1 * np.conj(ant2)

def apply_highpass_filter_complex(data, fs=CSI_SAMPLE_RATE, cutoff=HIGHPASS_CUTOFF, order=4):
    """
    Butterworth 复数高通滤波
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

def process_trial(files_list, mean_noise_spec):
    """
    将 4 个分段拼接成一个 4 秒的连续数据流，计算时频图并提取多普勒包络
    """
    csi_list = []
    for f in files_list:
        csidata = csiread.Intel(f)
        csidata.read()
        csi_list.append(get_csi_ratio_complex(csidata))
        
    csi_concat = np.concatenate(csi_list, axis=0)  # 拼接成 4000 个数据包
    hp_csi = apply_highpass_filter_complex(csi_concat)
    
    # 逐子载波计算 STFT 并求平均
    averaged_spec = None
    f_shifted = None
    t_arr = None
    
    for i in range(hp_csi.shape[1]):
        f, t, Zxx = signal.stft(
            hp_csi[:, i], 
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
    averaged_spec /= hp_csi.shape[1]
    
    # 提取多普勒包络 (门限法)
    db_threshold_margin = 2.0
    pos_mask = (f_shifted >= 3) & (f_shifted <= 100)
    f_pos = f_shifted[pos_mask]
    noise_pos = mean_noise_spec[pos_mask]
    noise_db = 10 * np.log10(noise_pos + 1e-12)
    
    spec_pos = averaged_spec[pos_mask, :]
    spec_db = 10 * np.log10(spec_pos + 1e-12)
    
    envelope = []
    for col_idx in range(spec_pos.shape[1]):
        col_db = spec_db[:, col_idx]
        valid_idx = np.where(col_db > noise_db + db_threshold_margin)[0]
        if len(valid_idx) > 0:
            envelope.append(f_pos[valid_idx[-1]])
        else:
            envelope.append(0.0)
            
    envelope = np.array(envelope)
    smoothed_envelope = signal.medfilt(envelope, kernel_size=5)
    return t_arr, smoothed_envelope

def rectified_cosine(t, f_max, f_p, phase, offset):
    """
    单摆运动速度的绝对值模型：整流余弦波
    """
    return f_max * np.abs(np.cos(2 * np.pi * f_p * t + phase)) + offset

def main():
    plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False
    
    workspace_dir = os.path.dirname(os.path.abspath(__file__))
    dir0 = os.path.join(workspace_dir, "反射频移", "reflect0")
    dir1 = os.path.join(workspace_dir, "反射频移", "reflect1")
    
    files0 = sorted(glob.glob(os.path.join(dir0, "*.dat")))
    files1 = sorted(glob.glob(os.path.join(dir1, "*.dat")))
    
    if not files0 or not files1:
        print("错误: 未找到数据文件。")
        return
        
    # 1. 计算背景噪声
    noise_specs = []
    f_shifted = None
    for f_path in files0:
        csidata = csiread.Intel(f_path)
        csidata.read()
        csi_ratio = get_csi_ratio_complex(csidata)
        hp_csi_ratio = apply_highpass_filter_complex(csi_ratio)
        averaged_spec = None
        for i in range(hp_csi_ratio.shape[1]):
            f, t, Zxx = signal.stft(hp_csi_ratio[:, i], fs=CSI_SAMPLE_RATE, nperseg=STFT_NPERSEG, noverlap=STFT_NOVERLAP, nfft=STFT_NFFT, return_onesided=False)
            Zxx_shifted = np.fft.fftshift(Zxx, axes=0)
            f_shifted = np.fft.fftshift(f)
            spec = np.abs(Zxx_shifted)
            if averaged_spec is None:
                averaged_spec = spec
            else:
                averaged_spec += spec
        averaged_spec /= hp_csi_ratio.shape[1]
        noise_specs.append(averaged_spec)
    mean_noise_spec = np.mean(noise_specs, axis=(0, 2))
    
    # 2. 按 Trial (每 4 秒一段) 组合 reflect1 文件
    trials_files = {}
    for f in files1:
        basename = os.path.basename(f)
        parts = basename.split("_")
        trial_id = parts[0] + "_" + parts[1] + "_" + parts[2]
        if trial_id not in trials_files:
            trials_files[trial_id] = []
        trials_files[trial_id].append(f)
        
    t_grid = None
    envelopes = []
    trial_keys = sorted(trials_files.keys())
    
    for tid in trial_keys:
        t, env = process_trial(sorted(trials_files[tid]), mean_noise_spec)
        envelopes.append(env)
        if t_grid is None:
            t_grid = t
            
    # 3. 对各个 Trial 的包络线进行整流余弦波拟合，提取相位与幅值
    f_p_est = 0.732   # 单摆固有频率
    T_p = 1.365       # 周期
    
    aligned_envelopes = []
    
    print("\n各组 Trial 的拟合参数结果:")
    for idx, env in enumerate(envelopes):
        # 排除无信号的超弱 Trial
        if np.max(env) < 5:
            continue
            
        try:
            # 拟合参数范围限制
            popt, _ = curve_fit(
                rectified_cosine, t_grid, env, 
                p0=[18.0, f_p_est, 0.0, 1.0],
                bounds=([5.0, 0.6, -np.pi, 0.0], [50.0, 1.0, np.pi, 10.0])
            )
            f_max_fit, f_p_fit, phase_fit, offset_fit = popt
            
            # 如果拟合出的 f_max 极小（说明其实没拟合上），则忽略
            if f_max_fit < 6.0:
                continue
                
            print(f"  组 {idx+1} ({trial_keys[idx]}): fd_max = {f_max_fit:.2f} Hz | f_p = {f_p_fit:.3f} Hz")
            
            # 计算平移量，将相位对齐到 0
            t_shift = -phase_fit / (2 * np.pi * f_p_fit)
            # 在一个周期内重采样 200 个点
            t_std = np.linspace(0, T_p, 200)
            t_shifted = (t_grid - t_shift) % T_p
            
            # 排序后插值对齐
            sort_idx = np.argsort(t_shifted)
            env_std = np.interp(t_std, t_shifted[sort_idx], env[sort_idx])
            aligned_envelopes.append(env_std)
            
        except Exception as e:
            pass
            
    # 4. 对齐后进行综合平均 (求均值包络) 并二次拟合
    if len(aligned_envelopes) > 0:
        t_std = np.linspace(0, T_p, 200)
        mean_envelope = np.mean(aligned_envelopes, axis=0)
        
        # 二次拟合平均包络
        popt_mean, _ = curve_fit(
            rectified_cosine, t_std, mean_envelope, 
            p0=[18.0, f_p_est, 0.0, 1.0],
            bounds=([5.0, 0.6, -0.2, 0.0], [40.0, 0.9, 0.2, 5.0])
        )
        f_max_mean, f_p_mean, phase_mean, offset_mean = popt_mean
        
        # 5. 反推物理速度 (工作频段 2.4 GHz)
        c = 3e8
        lambda_24 = c / 2.4e9  # 波长 = 12.50 cm
        
        # 最大速度 (fd_max)
        v_max_24 = f_max_mean * lambda_24 / 2
        
        # 周期内平均速度 (fd_mean)
        # 整流余弦波在一个周期内的均值为 2/pi * f_max + offset
        f_mean_val = f_max_mean * 2 / np.pi + offset_mean
        v_mean_24 = f_mean_val * lambda_24 / 2
        
        print("\n" + "="*60)
        print("          综合所有 reflect1 信号拟合的均值多普勒包络结果")
        print("="*60)
        print(f"1. 综合拟合多普勒参数:")
        print(f"   - 拟合最大频移 (f_d_max): {f_max_mean:.2f} Hz")
        print(f"   - 拟合平均频移 (f_d_mean): {f_mean_val:.2f} Hz")
        print(f"   - 固有摆动频率 (f_p):      {f_p_mean:.3f} Hz (周期 T = {1.0/f_p_mean:.3f} 秒)")
        print(f"\n2. 反推小球运动速度 (载波频率 = 2.4 GHz, 波长 = 12.50 cm):")
        print(f"     - 小球最大速度 v_max:      {v_max_24:.3f} m/s")
        print(f"     - 小球周期内平均速度 v_mean: {v_mean_24:.3f} m/s")
        print("="*60)
        
        # 6. 画图展示
        plt.figure(figsize=(10, 6))
        # 画出各组对齐后的包络（浅色）
        for i, env_std in enumerate(aligned_envelopes):
            plt.plot(t_std, env_std, color='gray', alpha=0.3, linestyle='--', label='单组 Trial 对齐包络' if i==0 else "")
            
        # 画出平均包络和拟合模型
        plt.plot(t_std, mean_envelope, 'b-', linewidth=3, label='综合平均包络 (均值)')
        plt.plot(t_std, rectified_cosine(t_std, *popt_mean), 'r--', linewidth=2.5, 
                 label=f'拟合单摆运动模型: {f_max_mean:.2f}|cos(2pi*{f_p_mean:.3f}t)|')
        
        # 添加速度右 Y 轴
        ax1 = plt.gca()
        ax2 = ax1.twinx()
        ax2.set_ylim(0, (plt.ylim()[1]) * lambda_24 / 2)
        ax2.set_ylabel("反推小球瞬时速度 (m/s, @ 2.4 GHz)", color='red')
        
        ax1.set_title("综合 reflect1 信号相位对齐平均与单摆模型拟合图 (2.4 GHz)")
        ax1.set_xlabel("周期内时间 (秒)")
        ax1.set_ylabel("多普勒频移 (Hz)")
        ax1.set_xlim(0, T_p)
        ax1.grid(True, alpha=0.3)
        ax1.legend(loc='upper right')
        
        output_plot = os.path.join(workspace_dir, "反射频移_拟合包络线.png")
        plt.savefig(output_plot, dpi=150)
        plt.close()
        print(f"\n[可视化] 成功生成综合拟合曲线并保存至: {output_plot}")
        
    else:
        print("错误: 没有可用的强信号段进行相位对齐。")

if __name__ == "__main__":
    main()
