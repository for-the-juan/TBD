import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# ====== 配置区 ======
file_path  = "speedup.csv"  # CSV 文件路径
sheet_name = "CCvsTC"       # 要读取的区块名
kernel_col = "Kernel"       # 基准（X 轴）列名
machines   = ["Ampere", "Hopper", "Blackwel"]

sections = [(0, 4, "Q-I"), (4, 5, "Q-II"), (5, 6, "Q-III"), (6, None, "Q-IV")]
section_colors = ['#FFDDC1', '#C1EFFF', '#FFFAC1', '#C1FFD6']
# ===================

# 读取 CSV 文件并找到目标区块
with open(file_path, 'r') as f:
    lines = f.readlines()

# 找到区块起始行
try:
    start_idx = next(i for i, line in enumerate(lines) if line.strip() == sheet_name)
except StopIteration:
    raise ValueError(f"No section named '{sheet_name}' found in {file_path}!")

# 区块列名在下一行
col_line = lines[start_idx + 1].strip()
col_names = [kernel_col] + col_line.split(',')  # 加 Kernel 列名

# 数据从 start_idx+2 开始，直到下一空行或文件末尾或下一个区块
data_lines = []
for line in lines[start_idx + 2:]:
    if line.strip() == "" or any(line.startswith(s) for s in ["TCvsBaseline","CCvsTC","CCEvsTC"]):
        break
    data_lines.append(line.strip())

# 检查数据是否存在
if len(data_lines) == 0:
    raise ValueError(f"No data found under section '{sheet_name}' in {file_path}!")

# 转为 DataFrame
df = pd.DataFrame([l.split(',') for l in data_lines], columns=col_names)

# 将数值列转换为 float，缺失的用 NaN
for col in machines:
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    else:
        df[col] = np.nan

# 检查至少有一列机器有数据
if df[machines].dropna(how='all').shape[1] == 0:
    raise ValueError(f"All machine data missing in section '{sheet_name}'!")

# ===== 绘图逻辑（完全保留原参数） =====
num_clusters = len(df)
num_groups   = len(machines)
x = np.arange(num_clusters)
width = min(0.8 / num_groups, 0.24)

fig, ax = plt.subplots(figsize=(7.5, 3.2))

colors = ["#7fabd1", "#d4562e", "#84BA42"]
labels = machines

ymax_data = float(np.nanmax(df[machines].values))
if not np.isfinite(ymax_data):
    ymax_data = 1.0

for i, col in enumerate(machines):
    offsets = (i - (num_groups - 1) / 2) * width
    bars = ax.bar(x + offsets, df[col], width,
                  edgecolor='black', linewidth=0.8,
                  label=labels[i], color=colors[i % len(colors)], alpha=0.8)

    for b in bars:
        h = b.get_height()
        if np.isfinite(h):  # 柱子为空白时不显示数字
            ax.text(b.get_x() + b.get_width()/2,
                    h + 0.02*ymax_data,
                    f'{h:.1f}',
                    rotation=90, ha='center', va='bottom', fontsize=14)

ax.axhline(y=1, color='red', linestyle='--', linewidth=1.2)

boundary_indices = [e for (_, e, _) in sections if e is not None and 0 < e < num_clusters]
for b in boundary_indices:
    ax.axvline(x=b - 0.5, color='#888', linewidth=1.2, alpha=0.9)

label_y = ymax_data * 1.2
for (s, e, lab) in sections:
    if e is None:
        e = num_clusters
    center = (s + e - 1) / 2.0
    ax.text(center, label_y, lab, fontsize=18, fontweight='bold',
            ha='center', va='bottom', color='black')

ax.set_ylabel("Speedups", fontsize=18, fontweight='bold', labelpad=2)
ax.set_xticks(x)
ax.set_xticklabels(df[kernel_col], rotation=27, ha="right", fontsize=18)
ax.tick_params(axis='y', labelsize=18)
ax.set_axisbelow(True)
ax.yaxis.grid(True, linestyle='--', alpha=0.6)
ax.set_ylim(0, ymax_data * 1.40)
ax.set_xlim(-0.5 - width, num_clusters - 0.5 + width)
ax.legend(loc='upper center', ncol=3, fontsize=18, bbox_to_anchor=(0.5, 1.3))

plt.tight_layout()
fig.subplots_adjust(left=0.105, right=0.995, top=0.85, bottom=0.25)

for spine in ax.spines.values():
    spine.set_linewidth(1.2)

out_pdf = f"Figure4_{sheet_name}.pdf"
plt.savefig(out_pdf, dpi=300, transparent=False)
plt.show()
print(f"Saved to: {out_pdf}")
