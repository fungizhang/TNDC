import matplotlib.pyplot as plt

# 1. 设置全局字体为衬线字体 (Serif)，以呈现学术排版效果
plt.rcParams['font.family'] = 'serif'
plt.rcParams['font.serif'] = ['Times New Roman', 'DejaVu Serif'] # 优先使用 Times New Roman
plt.rcParams['font.size'] = 12 # 适当调大基础字号

# 浮世绘配色方案
fugui_colors = ['#1C3144', '#A93226', '#2ECC71']

# 数据定义
noise_ratios = ['40%', '47%', '50%', '55%', '60%', '90%']
cifar10_sym = [0, 0, 0, 0, 0, 0]
cifar10_asym = [0, 0, 0, 6, 6, 6]
cifar10_idn = [0, 0, 1, 3, 3, 6]
cifar100_sym = [0, 0, 0, 0, 0, 0]
cifar100_asym = [0, 2, 29, 50, 50, 50]
cifar100_idn = [0, 0, 0, 7, 25, 85]

# 创建图形和子图
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8, 3.5)) # 稍微调整画幅比例让图看起来不拥挤

# --- CIFAR-10 子图 ---
# 增加 linewidth 和 markersize 使线条和散点更饱满
ax1.plot(noise_ratios, cifar10_sym, label='Sym', marker='o', color=fugui_colors[0], linewidth=2, markersize=8)
ax1.plot(noise_ratios, cifar10_asym, label='Asym', marker='s', color=fugui_colors[1], linewidth=2, markersize=8)
ax1.plot(noise_ratios, cifar10_idn, label='IDN', marker='^', color=fugui_colors[2], linewidth=2, markersize=8)

# 2. 恢复标题，并设置稍大一点的字号
ax1.set_title('CIFAR-10', fontsize=14)

# 3. 坐标轴标签加粗 (fontweight='bold')
ax1.set_xlabel('Noise Ratio', fontweight='bold')
ax1.set_ylabel('Number of NDCs', fontweight='bold')

# 4. 强制左图 Y 轴刻度最高到达 7
ax1.set_yticks([0, 1, 2, 3, 4, 5, 6, 7])
ax1.set_ylim(-0.3, 7.3) # 留出一点边距，避免点被切掉

ax1.legend(loc='upper left')
ax1.grid(True)

# --- CIFAR-100 子图 ---
ax2.plot(noise_ratios, cifar100_sym, label='Sym', marker='o', color=fugui_colors[0], linewidth=2, markersize=8)
ax2.plot(noise_ratios, cifar100_asym, label='Asym', marker='s', color=fugui_colors[1], linewidth=2, markersize=8)
ax2.plot(noise_ratios, cifar100_idn, label='IDN', marker='^', color=fugui_colors[2], linewidth=2, markersize=8)

# 2. 恢复标题，并设置字号
ax2.set_title('CIFAR-100', fontsize=14)

# 3. 坐标轴标签加粗 (fontweight='bold')
ax2.set_xlabel('Noise Ratio', fontweight='bold')
ax2.set_ylabel('Number of NDCs', fontweight='bold')

ax2.legend(loc='upper left')
ax2.grid(True)

# 显示图表
plt.tight_layout()

# 5. 保存图表为 PNG 格式
plt.savefig('./ndc.png', format='png', dpi=300, bbox_inches='tight', facecolor='white')
print("Saved successfully")