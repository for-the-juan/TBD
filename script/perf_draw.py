import os
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.ticker import MaxNLocator, FuncFormatter
# ========== 配置 ==========
files = {
    "Blackwel": "Blackwel_perf.csv",
    "Hopper": "Hopper_perf.csv",
    "Ampere": "Ampere_perf.csv",
}

versions = ["Baseline", "TC", "CC", "CCE"]
legends = ["Baseline", "TC", "CC", "CC-E"]
machines = ["Blackwel", "Hopper", "Ampere"]
colors = ["#7fabd1", "#d4562e", "#84BA42", "#f7ac53"]
mks = ["o", "*", "^", "s"]
operators_order = ["GEMM", "PiC", "FFT", "Stencil", "Scan", "Reduction", "BFS", "GEMV", "SpMV", "SpGEMM"]
y_labels = [
    "Perf. (Tflop/s)", "Perf. (Tflop/s)", "Perf. (Tflop/s)", "Perf. (TStencil/s)",
    "Perf. (Trillion/s)", "Perf. (Trillion/s)",
    "Perf. (GTEP/s)", "Perf. (Tflop/s)", "Perf. (Tflop/s)", "Perf. (Tflop/s)"
]

# ========== Step1: 读取CSV文件 ==========
df_all_list = []

any_file_exist = False
for machine, file in files.items():
    if os.path.exists(file):
        any_file_exist = True
        df = pd.read_csv(file)
        # 转成长表
        long_df = df.melt(id_vars="Kernel", var_name="Version", value_name="Performance")
        long_df["Machine"] = machine
        long_df.rename(columns={"Kernel": "Operator"}, inplace=True)
        df_all_list.append(long_df)
if not any_file_exist:
    raise FileNotFoundError("至少需要存在 Blackwel_perf.csv、Hopper_perf.csv、Ampere_perf.csv 中的一个文件，否则无法作图。")

df_all = pd.concat(df_all_list, ignore_index=True)

# ========== Step2: 画图 ==========
fig = plt.figure(figsize=(20, 6.3))
outer = gridspec.GridSpec(2, 5, wspace=0.45, hspace=0.35)  # 2行5列

def y_formatter(x, pos):
    """纵轴刻度格式化函数"""
    if abs(x) < 10:
        return f'{x:.1f}'
    else:
        return f'{int(x)}'

for i, op_name in enumerate(operators_order):
    inner = gridspec.GridSpecFromSubplotSpec(3, 1, subplot_spec=outer[i], hspace=0.17)
    op_df = df_all[df_all["Operator"] == op_name]

    sub_axes = []
    all_perf_values = []

    for m, machine in enumerate(machines):
        ax = plt.Subplot(fig, inner[m])
        subdf = op_df[op_df["Machine"] == machine]

        if not subdf.empty:
            for v, color, mk in zip(versions, colors, mks):
                d = subdf[subdf["Version"] == v].reset_index()
                if not d.empty:
                    ax.plot(d.index + 1, d["Performance"], marker=mk, markersize=8, color=color, label=v)
                    all_perf_values.extend(d["Performance"].values)

        # 横轴刻度设置
        x = [1, 2, 3, 4, 5]
        ax.set_xticks(x)
        
        # 横轴范围留空（左右空白）
        ax.set_xlim(0.5, 5.5)
        
        # 第一行和第二行不显示刻度数字
        if m < 2:
            ax.tick_params(axis="x", labelbottom=False)  # 不显示横轴数字
        else:
            ax.tick_params(axis="x", labelsize=20)  # 第三行显示数字

        ax.tick_params(axis="y", labelsize=20)
        
        if m == 0:
            ax.set_title(op_name, fontsize=23, pad=2)
        if m == 1:
            ax.set_ylabel(y_labels[i], fontsize=23)
        ax.grid(True, alpha=0.4, linestyle="--", linewidth=0.5)
        fig.add_subplot(ax)
        sub_axes.append(ax)


    # 统一纵轴
    if all_perf_values:
        ymin = min(all_perf_values)
        ymax = max(all_perf_values)
        
        # 判断当前小图（算子）是否存在小数
        has_fraction = any(abs(val - round(val)) > 1e-8 for val in all_perf_values)

        for ax in sub_axes:
            ax.set_ylim(ymin, ymax)
            ax.yaxis.set_major_locator(MaxNLocator(nbins='auto'))
            
            # 定义格式化函数
            def y_formatter_cond(x, pos):
                if has_fraction:
                    # 有小数则显示一位小数，但5.0显示成5
                    if abs(x - round(x)) < 1e-8:
                        return f'{int(round(x))}'
                    else:
                        return f'{x:.1f}'
                else:
                    return f'{int(round(x))}'  # 都是整数显示整数

            ax.yaxis.set_major_formatter(FuncFormatter(y_formatter_cond))



# 添加机器标签
fig.text(0.953, 0.78, "B", fontsize=23)
fig.text(0.953, 0.66, "H", fontsize=23)
fig.text(0.953, 0.54, "A", fontsize=23)
fig.text(0.953, 0.33, "B", fontsize=23)
fig.text(0.953, 0.21, "H", fontsize=23)
fig.text(0.953, 0.09, "A", fontsize=23)

# 全局图例
fig.legend(legends, loc="upper center", ncol=4, fontsize=23, bbox_to_anchor=(0.5, 1.02))

plt.subplots_adjust(left=0.05, right=0.95, top=0.85, bottom=0.055, wspace=0.1, hspace=0.5)
plt.savefig("Figure2_perf.pdf", dpi=300)
plt.show()
