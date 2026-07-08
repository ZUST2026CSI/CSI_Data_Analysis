import os
import numpy as np
import pandas as pd
import csiread
from scipy import signal
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from matplotlib.widgets import RectangleSelector
import tkinter as tk
from tkinter import ttk, filedialog, messagebox
plt.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "SimSun", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False
# ================= Processing Parameters =================
CSI_SAMPLE_RATE = 1000   # Intel CSI 典型包率 (Hz)
HIGHPASS_CUTOFF = 0.5    # 高通截止频率 (Hz)，去除静态分量
STFT_NPERSEG = 100
STFT_NOVERLAP = 50
STFT_FREQ_BINS = 25      # 幅度 STFT 保留频段

# ================= 1. CSI Data Parsing Utilities =================
class Bfee:
    @staticmethod
    def from_file(filename):
        csidata = csiread.Intel(filename)
        csidata.read()
        return csidata

def get_scaled_csi_amplitude(csidata):
    """Extracts scaled amplitude from Intel CSI data."""
    csi_matrix = csidata.get_scaled_csi()[:, :, 0:3, 0] 
    true_amplitude = np.abs(csi_matrix)
    data_90 = np.transpose(true_amplitude, (0, 2, 1)).reshape(true_amplitude.shape[0], 90)
    return data_90

def get_csi_ratio_phase(csidata):
    """
    【核心新增】提取天线间 CSI-Ratio 相位，消除硬件时钟噪声 (SFO/CFO)
    """
    csi_matrix = csidata.get_scaled_csi()[:, :, 0:3, 0] 
    
    # 提取天线 1 和 天线 2 的复数数据
    ant1 = csi_matrix[:, :, 0]
    ant2 = csi_matrix[:, :, 1]
    
    # 共轭相乘消除独立噪声
    csi_ratio = ant1 * np.conj(ant2)
    
    # 获取相位并沿时间轴解卷绕 (Unwrap) 避免 2π 跳变
    phase = np.angle(csi_ratio)
    unwrapped_phase = np.unwrap(phase, axis=0)
    
    return unwrapped_phase

def apply_filtering(data, window_size=3):
    """Applies median filter to each subcarrier."""
    filtered = np.zeros_like(data)
    for i in range(data.shape[1]):
        filtered[:, i] = signal.medfilt(data[:, i], kernel_size=window_size)
    return filtered

def apply_highpass_filter(data, fs=CSI_SAMPLE_RATE, cutoff=HIGHPASS_CUTOFF, order=4):
    """Butterworth 高通滤波，逐子载波去除低频漂移。"""
    nyq = 0.5 * fs
    wn = cutoff / nyq
    if wn >= 1.0 or len(data) < 3 * order:
        return data.astype(float)
    b, a = signal.butter(order, wn, btype='high', analog=False)
    filtered = np.zeros_like(data, dtype=float)
    for i in range(data.shape[1]):
        filtered[:, i] = signal.filtfilt(b, a, data[:, i].astype(float))
    return filtered

def compute_stft_spectrogram(signal_1d, fs=CSI_SAMPLE_RATE,
                             nperseg=STFT_NPERSEG, noverlap=STFT_NOVERLAP,
                             n_freq_bins=STFT_FREQ_BINS):
    """(传统幅度专用) 单边幅度谱"""
    n = len(signal_1d)
    nperseg = min(nperseg, n)
    if nperseg < 4: return None
    noverlap = min(noverlap, nperseg - 1)
    _, _, Zxx = signal.stft(signal_1d.astype(float), fs=fs,
                            nperseg=nperseg, noverlap=noverlap)
    return np.abs(Zxx[:n_freq_bins, :])

def compute_doppler_spectrogram(signal_1d, fs=CSI_SAMPLE_RATE, nperseg=256, noverlap=200):
    """
    【核心新增】(多普勒相位专用) 计算包含正负频率的全双边 STFT 谱
    以便清晰观察到“靠近”与“远离”的正负频移特征。
    """
    n = len(signal_1d)
    nperseg = min(nperseg, n)
    if nperseg < 4: return None, None
    noverlap = min(noverlap, nperseg - 1)
    
    # return_onesided=False 强制返回完整频率范围 [-fs/2, fs/2]
    f, _, Zxx = signal.stft(signal_1d.astype(float), fs=fs,
                            nperseg=nperseg, noverlap=noverlap, return_onesided=False)
    
    # 将零频 (0Hz) 移到矩阵中间
    Zxx_shifted = np.fft.fftshift(Zxx, axes=0)
    f_shifted = np.fft.fftshift(f)
    
    return np.abs(Zxx_shifted), f_shifted

def compute_stft_waveform(signal_1d, fs=CSI_SAMPLE_RATE,
                          nperseg=STFT_NPERSEG, noverlap=STFT_NOVERLAP,
                          n_freq_bins=STFT_FREQ_BINS):
    """将 STFT 前 n 频段幅度均值插值到包序号，得到一维波形。"""
    spec = compute_stft_spectrogram(signal_1d, fs, nperseg, noverlap, n_freq_bins)
    if spec is None:
        return None
    energy = np.mean(spec, axis=0)
    n_packets = len(signal_1d)
    x_in = np.linspace(0, n_packets - 1, len(energy))
    return np.interp(np.arange(n_packets), x_in, energy)

def extract_stft_features(chunk_2d):
    """对片段 (packets, subcarriers) 做 PCA + STFT，得到时频特征。"""
    if len(chunk_2d) < 10: return None
    pc1 = PCA(n_components=1).fit_transform(chunk_2d).flatten()
    return compute_stft_spectrogram(pc1)


# ================= 2. UI Application =================
class CSILabeler:
    def __init__(self, root):
        self.root = root
        self.root.title("CSI 多普勒多文件标注工具")
        self.root.geometry("1400x900")
        
        # State
        self.files = []           
        self.current_file_idx = -1
        self.labeled_segments = [] 
        self.current_selection = None 
        self.view_mode = tk.StringVar(value="PCA")
        self.fixed_length_var = tk.StringVar(value="") 
        
        self.label_config = [
            (0, "Walking (走)", "#4caf50"),
            (1, "Sitting (坐下)", "#2196f3"),
            (2, "Standing (站起)", "#ff9800"),
            (3, "Falling (跌倒)", "#f44336"),
            (4, "Other (其他)", "#9e9e9e")
        ]
        
        self.setup_ui()

    def setup_ui(self):
        # Left Panel
        left_panel = ttk.Frame(self.root, width=300, padding=10)
        left_panel.pack(side=tk.LEFT, fill=tk.Y)
        
        ttk.Label(left_panel, text="已加载文件:", font=("Arial", 10, "bold")).pack(anchor=tk.W)
        self.file_listbox = tk.Listbox(left_panel, height=10)
        self.file_listbox.pack(fill=tk.X, pady=5)
        self.file_listbox.bind('<<ListboxSelect>>', self.on_file_select)
        
        ttk.Button(left_panel, text="添加 .dat 文件", command=self.open_files).pack(fill=tk.X, pady=2)
        ttk.Separator(left_panel, orient='horizontal').pack(fill=tk.X, pady=10)
        
        ttk.Label(left_panel, text="已标注片段:", font=("Arial", 10, "bold")).pack(anchor=tk.W)
        self.segment_listbox = tk.Listbox(left_panel, height=15)
        self.segment_listbox.pack(fill=tk.X, pady=5)
        ttk.Button(left_panel, text="删除选中片段", command=self.delete_segment).pack(fill=tk.X)

        # Right Panel
        right_panel = ttk.Frame(self.root, padding=10)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        # Top Controls (Updated View Modes)
        top_ctrl = ttk.Frame(right_panel)
        top_ctrl.pack(fill=tk.X)
        
        ttk.Label(top_ctrl, text="可视化模式:").pack(side=tk.LEFT, padx=5)
        view_options = [
            ("Raw", "原始振幅"), 
            ("Highpass", "高通振幅"), 
            ("PCA", "幅度PCA"), 
            ("Phase_PCA", "相位PCA"), 
            ("Doppler", "多普勒热力图(相)"),
            ("STFT", "STFT波形(幅)")
        ]
        for m, label in view_options:
            ttk.Radiobutton(top_ctrl, text=label, variable=self.view_mode, value=m, command=self.refresh_plot).pack(side=tk.LEFT, padx=3)
        
        ttk.Separator(top_ctrl, orient='vertical').pack(side=tk.LEFT, fill=tk.Y, padx=10)
        ttk.Label(top_ctrl, text="固定选取长度:").pack(side=tk.LEFT, padx=5)
        self.len_entry = ttk.Entry(top_ctrl, textvariable=self.fixed_length_var, width=8)
        self.len_entry.pack(side=tk.LEFT, padx=5)
        ttk.Label(top_ctrl, text="(空为自由)").pack(side=tk.LEFT, padx=2)

        self.info_label = ttk.Label(top_ctrl, text="提示: 在图上拖动鼠标选择区域", foreground="blue")
        self.info_label.pack(side=tk.RIGHT, padx=10)

        # Plot Area
        self.fig = Figure(figsize=(10, 6), dpi=100)
        self.ax = self.fig.add_subplot(111)
        self.canvas = FigureCanvasTkAgg(self.fig, right_panel)
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)
        
        self.toolbar = NavigationToolbar2Tk(self.canvas, right_panel)
        self.toolbar.update()
        
        self.selector = RectangleSelector(self.ax, self.on_select, useblit=True, interactive=True,
                                          props=dict(facecolor='red', edgecolor='black', alpha=0.4, fill=True))
        
        self.ghost_span = None
        self.canvas.mpl_connect('motion_notify_event', self.on_mouse_move)
        self.canvas.mpl_connect('button_press_event', self.on_mouse_click)

        # Bottom Controls
        bottom_ctrl = ttk.Frame(right_panel, padding=10)
        bottom_ctrl.pack(fill=tk.X)
        
        ttk.Label(bottom_ctrl, text="标注选区为:", font=("Arial", 11, "bold")).pack(side=tk.LEFT, padx=10)
        for lid, name, color in self.label_config:
            btn = tk.Button(bottom_ctrl, text=name, bg=color, fg="white", 
                            command=lambda l=lid: self.add_label(l))
            btn.pack(side=tk.LEFT, padx=5)
            
        ttk.Button(bottom_ctrl, text="导出全量数据集 (.npy)", command=self.save_dataset).pack(side=tk.RIGHT, padx=10)

    def open_files(self):
        file_paths = filedialog.askopenfilenames(filetypes=[("CSI Data", "*.dat")])
        if not file_paths: return
        
        for path in file_paths:
            try:
                if any(f['path'] == path for f in self.files): continue
                    
                csidata = Bfee.from_file(path)
                if hasattr(csidata, 'get_total_rss'):
                    csidata.get_total_rss()
                    
                # 1. 传统幅度处理
                raw_amp = get_scaled_csi_amplitude(csidata)
                filtered_amp = apply_filtering(raw_amp)
                hp_amp = apply_highpass_filter(filtered_amp)
                pca_amp = PCA(n_components=1).fit_transform(hp_amp).flatten()
                stft_wave = compute_stft_waveform(pca_amp)
                
                # 2. CSI-Ratio 多普勒相位处理
                raw_phase = get_csi_ratio_phase(csidata)
                hp_phase = apply_highpass_filter(raw_phase)
                pca_phase = PCA(n_components=1).fit_transform(hp_phase).flatten()
                
                # 计算多普勒全频带谱
                doppler_spec, doppler_f = compute_doppler_spectrogram(pca_phase, fs=CSI_SAMPLE_RATE, nperseg=256, noverlap=220)
                
                self.files.append({
                    'name': os.path.basename(path),
                    'path': path,
                    'raw': filtered_amp,
                    'data': hp_amp,        # 用于导出的基础数据 (保持你原本的逻辑)
                    'pca': pca_amp,        # 幅度 PCA
                    'stft_wave': stft_wave,
                    'pca_phase': pca_phase,       # 相位 PCA
                    'doppler_spec': doppler_spec, # 多普勒谱矩阵
                    'doppler_f': doppler_f        # 多普勒频率轴映射
                })
                self.file_listbox.insert(tk.END, os.path.basename(path))
                
            except Exception as e:
                messagebox.showerror("加载错误", f"文件 {os.path.basename(path)} 加载失败: {e}")

        if self.current_file_idx == -1 and self.files:
            self.file_listbox.selection_set(0)
            self.on_file_select(None)

    def on_file_select(self, event):
        selection = self.file_listbox.curselection()
        if not selection: return
        self.current_file_idx = selection[0]
        self.refresh_plot()
        self.update_segment_listbox()

    def on_select(self, eclick, erelease):
        xmin, xmax = eclick.xdata, erelease.xdata
        if xmin > xmax: xmin, xmax = xmax, xmin
        
        fixed_len_str = self.fixed_length_var.get().strip()
        if fixed_len_str:
            try:
                flen = int(fixed_len_str)
                xmax = xmin + flen
            except ValueError: pass
                
        self.current_selection = (int(xmin), int(xmax))
        self.info_label.config(text=f"当前选区: {self.current_selection[0]} 到 {self.current_selection[1]} (长度: {self.current_selection[1]-self.current_selection[0]})")

    def add_label(self, label_id):
        if self.current_file_idx == -1 or self.current_selection is None:
            messagebox.showwarning("警告", "请先选择一个文件并在图上拖动选择区域！")
            return
        
        start, end = self.current_selection
        if end - start < 10:
            messagebox.showwarning("警告", "选区太短！")
            return
            
        self.labeled_segments.append({
            'file_idx': self.current_file_idx,
            'start': start, 'end': end, 'label_id': label_id
        })
        self.current_selection = None
        self.refresh_plot()
        self.update_segment_listbox()

    def update_segment_listbox(self):
        self.segment_listbox.delete(0, tk.END)
        for i, seg in enumerate(self.labeled_segments):
            file_name = self.files[seg['file_idx']]['name']
            label_name = next(n for lid, n, c in self.label_config if lid == seg['label_id'])
            self.segment_listbox.insert(tk.END, f"[{i}] {file_name}: {seg['start']}-{seg['end']} ({label_name})")

    def delete_segment(self):
        selection = self.segment_listbox.curselection()
        if not selection: return
        idx = selection[0]
        del self.labeled_segments[idx]
        self.update_segment_listbox()
        self.refresh_plot()

    def refresh_plot(self):
        if self.current_file_idx == -1: return
        
        file_data = self.files[self.current_file_idx]
        self.ax.clear()
        
        self.selector = RectangleSelector(self.ax, self.on_select, useblit=True, interactive=True,
                                          props=dict(facecolor='red', edgecolor='black', alpha=0.4, fill=True))
        
        mode = self.view_mode.get()
        n_packets = len(file_data['pca'])
        
        if mode == "Raw":
            self.ax.plot(file_data['raw'][:, :10], alpha=0.5, lw=0.5)
            self.ax.set_title(f"原始振幅 - {file_data['name']}")
        elif mode == "Highpass":
            self.ax.plot(file_data['data'][:, :10], alpha=0.5, lw=0.5)
            self.ax.set_title(f"高通滤波振幅 - {file_data['name']}")
        elif mode == "PCA":
            self.ax.plot(file_data['pca'], color='blue', lw=1)
            self.ax.set_title(f"PCA 幅度主成分 - {file_data['name']}")
        elif mode == "Phase_PCA":
            self.ax.plot(file_data['pca_phase'], color='green', lw=1)
            self.ax.set_title(f"CSI-Ratio 相位主成分 - {file_data['name']}")
            self.ax.set_ylabel("相位波动 (Rad)")
        elif mode == "Doppler":
            spec = file_data.get('doppler_spec')
            f_arr = file_data.get('doppler_f')
            if spec is not None and f_arr is not None:
                # 渲染二维热力图，映射实际物理时间和多普勒频移轴
                extent = [0, n_packets, f_arr[0], f_arr[-1]]
                im = self.ax.imshow(10 * np.log10(spec + 1e-10), 
                                    aspect='auto', origin='lower', cmap='jet',
                                    extent=extent)
                self.ax.set_title(f"多普勒效应 STFT 时频图 (正负频移) - {file_data['name']}")
                self.ax.set_ylabel("多普勒频移 (Hz)")
                
                # 画一条 0Hz 的基准辅助线
                self.ax.axhline(0, color='white', linestyle='--', alpha=0.5)
            else:
                self.ax.text(0.5, 0.5, "数据过短，无法计算多普勒谱", ha='center', va='center')
        elif mode == "STFT":
            stft_wave = file_data.get('stft_wave')
            if stft_wave is not None:
                self.ax.plot(stft_wave, color='purple', lw=1)
                self.ax.set_title(f"STFT 幅度能量波形 - {file_data['name']}")
            
        for seg in self.labeled_segments:
            if seg['file_idx'] == self.current_file_idx:
                _, _, color = next(c for c in self.label_config if c[0] == seg['label_id'])
                self.ax.axvspan(seg['start'], seg['end'], color=color, alpha=0.3)
        
        self.ax.set_xlabel("Packets")
        self.canvas.draw()

    def save_dataset(self):
        if not self.labeled_segments:
            messagebox.showwarning("警告", "没有标注任何数据！")
            return
            
        X, y = [], []
        lengths = [seg['end'] - seg['start'] for seg in self.labeled_segments]
        unique_lengths = set(lengths)
        
        target_len = 250 
        if len(unique_lengths) > 1:
            res = messagebox.askyesnocancel("长度不一致", "是否统一强制切分补零对齐为 250 包？")
            if res is True: force_fixed = True
            elif res is False: force_fixed = False
            else: return
        else:
            force_fixed = False

        skipped = 0
        for seg in self.labeled_segments:
            data = self.files[seg['file_idx']]['data']
            s, e = seg['start'], seg['end']
            s = max(0, s)
            e = min(len(data), e)
            chunk = data[s:e]
            
            if force_fixed:
                if len(chunk) >= target_len:
                    chunk = chunk[:target_len]
                else:
                    pad_width = ((0, target_len - len(chunk)), (0, 0))
                    chunk = np.pad(chunk, pad_width, mode='constant')
            
            stft_feat = extract_stft_features(chunk)
            if stft_feat is None:
                skipped += 1
                continue
            X.append(stft_feat)
            y.append(seg['label_id'])
        
        if not X: return
        
        try:
            X = np.array(X)
            y = np.array(y)
            save_path_X = filedialog.asksaveasfilename(defaultextension=".npy", initialfile="X_dataset.npy", title="保存 STFT 特征数据")
            if not save_path_X: return
            save_path_y = save_path_X.replace("X_dataset", "y_dataset")
            np.save(save_path_X, X)
            np.save(save_path_y, y)
            messagebox.showinfo("成功", f"数据导出成功！\n形状: {X.shape} (片段×频段×时间)")
        except Exception as e:
            messagebox.showerror("保存失败", f"错误: {e}")

    def on_mouse_move(self, event):
        if event.inaxes != self.ax:
            if self.ghost_span:
                self.ghost_span.remove()
                self.ghost_span = None
                self.canvas.draw_idle()
            return
            
        fixed_len_str = self.fixed_length_var.get().strip()
        if not fixed_len_str:
            if self.ghost_span:
                self.ghost_span.remove()
                self.ghost_span = None
                self.canvas.draw_idle()
            return
            
        try:
            flen = int(fixed_len_str)
            xmin = event.xdata
            xmax = xmin + flen
            if self.ghost_span:
                self.ghost_span.remove()
            self.ghost_span = self.ax.axvspan(xmin, xmax, color='red', alpha=0.2)
            self.canvas.draw_idle()
        except: pass

    def on_mouse_click(self, event):
        if event.inaxes != self.ax or event.button != 1 or self.toolbar.mode != "":
            return
        fixed_len_str = self.fixed_length_var.get().strip()
        if fixed_len_str:
            try:
                flen = int(fixed_len_str)
                xmin = int(event.xdata)
                xmax = xmin + flen
                self.current_selection = (xmin, xmax)
                self.info_label.config(text=f"已选定区域: {xmin} 到 {xmax} (长度: {flen})")
            except: pass

if __name__ == "__main__":
    root = tk.Tk()
    app = CSILabeler(root)
    root.mainloop()