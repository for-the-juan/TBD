import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# ====== 配置区 ======
file_path  = "edp.csv"        # CSV 文件路径
kernel_col = "Kernel"          # 基准（X 轴）列名

# 需要画的三台机器（必须与 CSV 的列名一致）
machines   = ["Baseline", "TC", "CC", "CC-E"]

folder_times = {
    'GEMV': 6000000,
    'GEMM': 500,
    'SpMV': 1000000,
    'SpGEMM': 5000,
    'FFT': 400,
    'Stencil': 5000,
    'Reduction': 50000,
    'Scan': 25000,
    'BFS': 2000,
    'PiC': 60
}

# 分区设置：[(start_idx, end_idx, label)]，按行索引（含 start，不含 end）
sections = [(0, 4, "Q-I"), (4, 5, "Q-II"), (5, 6, "Q-III"), (6, 10, "Q-IV")]
section_colors = ['#FFDDC1', '#C1EFFF', '#FFFAC1', '#C1FFD6']  # 每段的底色
# ===================

# 读取 CSV 文件
df = pd.read_csv(file_path)

# 如果首列不是 "Kernel"，尝试把首列重命名
if kernel_col not in df.columns:
    df = df.rename(columns={df.columns[0]: kernel_col})

# 仅保留需要的列
need_cols = [kernel_col] + machines
missing = [c for c in need_cols if c not in df.columns]
if missing:
    raise ValueError(f"CSV 缺少列：{missing}")

df = df[need_cols].copy()

# 数值列转为 float
for col in machines:
    df[col] = pd.to_numeric(df[col], errors='coerce')

# 以下绘图部分保持不变……
num_clusters = len(df)
num_groups   = len(machines)
x = np.arange(num_clusters)
width = min(0.8 / num_groups, 0.24)

fig, ax = plt.subplots(figsize=(20, 2.8))
colors = ["#7fabd1", "#d4562e", "#84BA42", '#f7ac53']
labels = machines

ymax_data = float(np.nanmax(df[machines].values))
if not np.isfinite(ymax_data):
    ymax_data = 1.0

for i, col in enumerate(machines):
    offsets = (i - (num_groups - 1) / 2) * width

    # 当前列的数据
    yvals = df[col].values

    # 掩码：只画非 NaN 的柱子
    mask = np.isfinite(yvals)
    x_valid = x[mask] + offsets
    y_valid = yvals[mask]

    # 绘制非 NaN 的柱子
    bars = ax.bar(
        x_valid,
        y_valid,
        width,
        edgecolor='black',
        linewidth=0.8,
        label=labels[i],
        color=colors[i % len(colors)],
        alpha=0.8
    )

    # 标注文字（也只给非 NaN 的柱子加）
    for xv, yv, b in zip(x_valid, y_valid, bars):
        h = yv
        if h > 100:
            y_text = h - 85
        else:
            y_text = h + 0.02 * ymax_data

        ax.text(
            b.get_x() + b.get_width() / 2 + 0.01,
            y_text,
            f'{h:.1f}',
            rotation=90,
            ha='center',
            va='bottom',
            fontsize=23
        )

boundary_indices = [e for (_, e, _) in sections if e is not None and 0 < e < num_clusters]
for b in boundary_indices:
    ax.axvline(x=b - 0.5, color='#888', linewidth=1.2, alpha=0.9)

label_y = ymax_data * 1.23
for (s, e, lab) in sections:
    if e is None:
        e = num_clusters
    center = (s + e - 1) / 2.0
    ax.text(center, label_y, lab, fontsize=23, fontweight='bold',
            ha='center', va='bottom', color='black')

ax.set_ylabel("EDP (KJ·s)", fontsize=23, fontweight='bold', labelpad=2)
ax.set_xticks(x)
ax.set_xticklabels(df[kernel_col],  ha="center", fontsize=23)
ax.tick_params(axis='y', labelsize=23)

ax.set_axisbelow(True)
ax.yaxis.grid(True, linestyle='--', alpha=0.6)
ax.set_ylim(0, ymax_data * 1.5)
ax.set_xlim(-0.5 - width, num_clusters - 0.5 + width)

ax.legend(loc='upper center', ncol=4, fontsize=23, bbox_to_anchor=(0.5, 1.41))

plt.tight_layout()
fig.subplots_adjust(left=0.053, right=0.998, top=0.79, bottom=0.15)

for spine in ax.spines.values():
    spine.set_linewidth(1.2)

out_pdf = "Figure6_edp.pdf"
plt.savefig(out_pdf, dpi=300, transparent=False)
plt.show()
print(f"Saved to: {out_pdf}")
