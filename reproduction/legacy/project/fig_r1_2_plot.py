"""Re-plot R1.2 figure with clearer encoding."""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
import numpy as np

# ==========================================
# 1. 全局字体与样式设置 (与之前的代码保持一致)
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

# Real data from your experiment
data = [
    # (dataset, ratio, coverage_pct, gain_pp)
    ('CIFAR-10',  0.4,  0.00,  0.5),
    ('CIFAR-10',  0.6, 50.61, 51.8),
    ('CIFAR-10',  0.8, 80.30, 91.7),
    ('CIFAR-100', 0.4,  0.00,  3.3),
    ('CIFAR-100', 0.6, 34.42, 27.7),
    ('CIFAR-100', 0.8, 84.83, 76.8),
]

fig, ax = plt.subplots(figsize=(6, 5), dpi=300)

# One marker shape per dataset; size+color encode noise ratio
shapes = {'CIFAR-10': 'o', 'CIFAR-100': 's'}
# 统一的配色系：青绿(低噪) -> 暖黄(中噪) -> 珊瑚红(高噪)
ratio_color = {0.4: '#2BA89E', 0.6: '#F0B860', 0.8: '#E45A5A'}
ratio_size  = {0.4: 130,        0.6: 200,       0.8: 300}

# Plot points
for ds, r, cov, gain in data:
    ax.scatter(cov, gain,
               marker=shapes[ds], s=ratio_size[r],
               facecolor=ratio_color[r], edgecolor='black',
               linewidth=1.0, alpha=0.95, zorder=3)

# Smarter label placement: avoid overlap at (0, …)
labels = [
    ('CIFAR-10',  0.4,  0.00,  0.5,  ( 6, -10)),    # right-down
    ('CIFAR-10',  0.6, 50.61, 51.8,  ( 9,  -2)),    # right
    ('CIFAR-10',  0.8, 80.30, 91.7,  (-50,  4)),    # left (avoid overflow)
    ('CIFAR-100', 0.4,  0.00,  3.3,  ( 6,   8)),    # right-up
    ('CIFAR-100', 0.6, 34.42, 27.7,  ( 9,  -2)),    # right
    ('CIFAR-100', 0.8, 84.83, 76.8,  (-58,  -1)),   # left
]
for ds, r, cov, gain, (dx, dy) in labels:
    ds_short = ds.replace('CIFAR-', 'C')   # e.g. C10, C100
    txt = f"{ds_short}, IDN-{int(r*100)}%"
    ax.annotate(txt, (cov, gain),
                xytext=(dx, dy), textcoords='offset points',
                fontsize=10, color='#333333') # 略微调小标注字号防重叠，但字体会应用 Times New Roman

# Linear fit
xs = np.array([d[2] for d in data])
ys = np.array([d[3] for d in data])
m, b = np.polyfit(xs, ys, 1)
xfit = np.linspace(-3, 90, 100)
ax.plot(xfit, m*xfit + b, '--', color='#888888', linewidth=1.2, zorder=1,
        label=f'Linear fit  (Pearson  ρ = +0.982)')

# Aesthetics (去掉原硬编码字号，应用全局粗体样式)
ax.set_xlabel('NDC coverage (% of training samples)', fontweight='bold')
ax.set_ylabel('TNDC gain over DLD (percentage points)', fontweight='bold')
# ax.set_title('Fig. R1.2  TNDC gain scales with NDC prevalence', fontsize=12)
ax.set_xlim(-5, 95)
ax.set_ylim(-7, 100)
ax.grid(True, alpha=0.3, linestyle='-', linewidth=0.5)
ax.set_axisbelow(True)

# Single legend with both axes' meanings
from matplotlib.lines import Line2D
legend_elems = [
    Line2D([0], [0], linestyle='--', color='#888888', label='Linear fit  (ρ = +0.982)'),
    Line2D([0], [0], marker='o', linestyle='None', label='CIFAR-10',
           markerfacecolor='lightgray', markeredgecolor='black', markersize=9),
    Line2D([0], [0], marker='s', linestyle='None', label='CIFAR-100',
           markerfacecolor='lightgray', markeredgecolor='black', markersize=8),
    Line2D([0], [0], marker='o', linestyle='None', label='IDN  40%',
           markerfacecolor=ratio_color[0.4], markeredgecolor='black', markersize=7),
    Line2D([0], [0], marker='o', linestyle='None', label='IDN  60%',
           markerfacecolor=ratio_color[0.6], markeredgecolor='black', markersize=8.5),
    Line2D([0], [0], marker='o', linestyle='None', label='IDN  80%',
           markerfacecolor=ratio_color[0.8], markeredgecolor='black', markersize=10),
]

# 图例样式更新（应用全局字号和一致的边框颜色）
ax.legend(handles=legend_elems, loc='upper left', 
          framealpha=0.95, ncol=1, edgecolor='#333333')

fig.tight_layout()
fig.savefig('/mnt/zfj/projects/paper1/TNDC-main/results/figure_R1_2_v2.pdf', bbox_inches='tight')
fig.savefig('/mnt/zfj/projects/paper1/TNDC-main/results/figure_R1_2_v2.png', bbox_inches='tight', dpi=300)
print("Saved.")