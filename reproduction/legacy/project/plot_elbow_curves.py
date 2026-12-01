import os
import json
import argparse
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np

# ==========================================
# 1. 全局字体与样式设置 (参考代码1)
# ==========================================
available_fonts = {f.name for f in fm.fontManager.ttflist}
if 'Times New Roman' in available_fonts:
    plt.rcParams["font.family"] = ["Times New Roman", "serif"]
else:
    plt.rcParams["font.family"] = ["DejaVu Serif", "serif"]

plt.rcParams["axes.unicode_minus"] = False
plt.rcParams['font.size'] = 12
plt.rcParams['axes.labelsize'] = 13
plt.rcParams['xtick.labelsize'] = 11
plt.rcParams['ytick.labelsize'] = 11
plt.rcParams['legend.fontsize'] = 12


def plot_class_elbow(class_id, distances, n_keep, save_dir):
    """绘制单条曲线和拐点"""
    n = len(distances)
    if n < 3:
        return
        
    y = np.asarray(distances, dtype=np.float64)
    x = np.arange(n, dtype=np.float64)
    
    # 弦的坐标 (起点到终点的连线)
    x_chord = [0, n - 1]
    y_chord = [y[0], y[-1]]
    
    plt.figure(figsize=(5.5, 4), facecolor='white')
    ax = plt.gca()
    ax.set_facecolor('white')
    
    # 浅灰色网格细线 (参考代码1)
    ax.grid(True, which='major', linestyle='-', linewidth=0.5,
            color='#D0D0D0', alpha=1.0, zorder=0)
    ax.set_axisbelow(True)
    
    # 1. 绘制平滑的实际距离曲线 (修改为参考图中的青绿色)
    ax.plot(x, y, color='#2BA89E', linestyle='-', linewidth=2, zorder=3, label='Intra-class distances')
    
    # 2. 绘制弦 (修改为参考图中的珊瑚红色)
    ax.plot(x_chord, y_chord, color='#E45A5A', linestyle='--', linewidth=2, alpha=0.7, zorder=3, label='Chord')
    
    # 3. 标记算法找到的拐点 (修改为参考图中的暖黄色)
    elbow_idx = n_keep - 1
    elbow_idx = max(0, min(elbow_idx, n - 1)) 
    
    ax.plot(elbow_idx, y[elbow_idx], marker='o', color='#F0B860', linestyle='None', markersize=8, zorder=4, label=f'Detected Elbow (idx={elbow_idx})')
    
    # 4. 画垂线 (修改为参考图中的暖黄色)
    y_chord_at_elbow = y[0] + (y[-1] - y[0]) * (elbow_idx / (n - 1))
    ax.vlines(x=elbow_idx, ymin=y_chord_at_elbow, ymax=y[elbow_idx], colors='#F0B860', 
               linestyles='dotted', zorder=3, label='Max dist to chord')
    
    # 标题和标签 (加入粗体与间距设置，参考代码1)
    ax.set_title(f'Intra-class Distance Curve - Class {class_id}', 
                 fontsize=14, pad=8, fontweight='bold')
    ax.set_xlabel('Sample Index', 
                  fontsize=13, fontweight='bold', labelpad=4)
    ax.set_ylabel('Correlation Distance', 
                  fontsize=13, fontweight='bold', labelpad=4)
    
    # 四周边框细黑线与刻度样式 (参考代码1)
    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.8)
        spine.set_color('#333333')
        
    ax.tick_params(axis='both', which='both', length=3, width=0.8,
                   color='#333333', pad=4, direction='out')
    
    # 图例样式
    legend = ax.legend(loc='upper left', frameon=True, edgecolor='#333333', facecolor='white')
    legend.get_frame().set_linewidth(0.8)
    
    plt.tight_layout()
    
    save_path = os.path.join(save_dir, f"elbow_curve_class_{class_id}.png")
    plt.savefig(save_path, dpi=300, bbox_inches='tight', facecolor='white')
    plt.close()
    print(f"  -> Saved {save_path}")

def main():
    parser = argparse.ArgumentParser(description="Plot elbow curves from JSON stats.")
    parser.add_argument('--stats_file', type=str, required=True, help="Path to the stats_*.json file.")
    parser.add_argument('--save_dir', type=str, default='./elbow_plots', help="Directory to save plots.")
    parser.add_argument('--num_classes_to_plot', type=int, default=5, help="How many classes to plot (to avoid 100 images). Set to -1 for all.")
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    
    print(f"Loading data from {args.stats_file}...")
    with open(args.stats_file, 'r') as f:
        data = json.load(f)
        
    elbow_data = data.get('results', {}).get('elbow_plot_data', {})
    
    if not elbow_data:
        print("Error: No 'elbow_plot_data' found in the JSON file. Make sure you ran with --per_class_alpha elbow.")
        return

    # 按类 ID 排序
    sorted_classes = sorted(elbow_data.keys(), key=lambda x: int(x))
    
    if args.num_classes_to_plot != -1:
        sorted_classes = sorted_classes[:args.num_classes_to_plot]
        print(f"Plotting for the first {args.num_classes_to_plot} classes...")
    else:
        print(f"Plotting for all {len(sorted_classes)} classes...")

    for cls_id in sorted_classes:
        info = elbow_data[cls_id]
        plot_class_elbow(
            class_id=cls_id, 
            distances=info['distances'], 
            n_keep=info['n_keep'], 
            save_dir=args.save_dir
        )
        
    print("All plotting finished!")

if __name__ == "__main__":
    main()