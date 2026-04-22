import os
import re
import matplotlib.pyplot as plt
import numpy as np

#####################
# 可调参数区域
#####################

# 需要绘制的文件夹顺序（10个）
# FOLDER_ORDER = ['GEMV', 'GEMM', 'SpMV', 'SpGEMM', 'FFT', 'Stencil', 'Reduction', 'Scan', 'BFS', 'PiC']
FOLDER_ORDER = ['GEMM', 'PiC', 'FFT', 'Stencil', 'Scan', 'Reduction', 'BFS', 'GEMV', 'SpMV', 'SpGEMM']

# 如果是3大组，标签依次为 Baseline, TC, CC
# 如果是4大组，标签依次为 Baseline, TC, CC, CCE
# 颜色对应表
color_map = {
    'Baseline': '#7fabd1',
    'Tensor Core (TC)': '#d4562e',
    'CUDA Core (CC)': '#84BA42',
    'CUDA Core Essential (CC-E)': '#f7ac53'
}

LINE_STYLE = "-"  # 实线样式
MARKER_STYLE = None  # 无标记符号
LINE_WIDTH = 1.8

# 字体大小参数（单独设置）
LABEL_TITLE_FONT_SIZE = 24  # 用于 "Power (W)"、"Runtime (s)" 以及子图标题
TICK_FONT_SIZE = 24  # 横轴和纵轴刻度数字的字体大小
LEGEND_FONT_SIZE = 24  # 图例文本字体大小

# 图像大小（英寸）
FIG_WIDTH = 13
FIG_HEIGHT = 6

# 子图间距调节
WSPACE = 0.4
HSPACE = 0.8
TOP_MARGIN = 0.80  # 留出顶部空间给图例


#####################
# 函数定义
#####################

def parse_power_file(filepath):
    """
    解析 power.txt 文件，返回一个列表 groups，每个元素为一小组数据 [(time, power), ...]。
    文件中时间单位为 us，功率单位为 mW。转换时将功率除以 1000 转为 W。
    小组间以 "end" 分隔。
    """
    groups = []
    current_group = []
    time_power_pattern = re.compile(r'\[(.*?)\]\s*([\d\.]+)')

    with open(filepath, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.lower() == "end":
                if current_group:
                    groups.append(current_group)
                    current_group = []
                continue
            m = time_power_pattern.match(line)
            if m:
                try:
                    t = float(m.group(1))
                    power = float(m.group(2)) / 1000.0  # mW -> W
                    current_group.append((t, power))
                except ValueError:
                    continue
    if current_group:
        groups.append(current_group)
    return groups


def get_last_region_data(groups):
    """
    假定 power.txt 文件中只包含我们需要的那部分数据（每个大组中的最终数据），
    即只存在 3 组或 4 组数据。
    如果组数为 3，则对应标签为 [ "Baseline", "TC", "CC" ]；
    如果组数为 4，则对应标签为 [ "Baseline", "TC", "CC", "CCE" ]。
    时间单位转换为秒（us -> s）。
    返回一个列表 (labels, data_list)，其中:
      - labels: 对应标签列表；
      - data_list: [(rel_times, powers), ...]，为各大组数据，其中 rel_times 为相对于组首时间的秒数。
    """
    total = len(groups)
    if total == 3:
        big_labels = ["Baseline", "Tensor Core (TC)", "CUDA Core (CC)"]
    elif total == 4:
        big_labels = ["Baseline", "Tensor Core (TC)", "CUDA Core (CC)",
                      "CUDA Core Essential (CC-E)"]
    else:
        return [], []

    result_data = []
    for subgroup in groups:
        if not subgroup:
            result_data.append(None)
        else:
            t0 = subgroup[0][0]
            rel_times = [(t - t0) / 1e6 for t, _ in subgroup]
            powers = [p for _, p in subgroup]
            result_data.append((rel_times, powers))
    return big_labels, result_data

def plot_all_folders_in_grid(output_pdf="last_region_all_folders.pdf"):
    """
    在同一张图中，2 行 5 列，按 FOLDER_ORDER 顺序绘制子图。
    每个子图显示该文件夹下 power.txt 文件中数据的折线图（离散点连接）。
    如果无数据或无 power.txt，则该子图留空，仅显示标题和坐标轴。
    每个子图下方均显示横轴标签 "Runtime (s)"。
    每一行仅第一个子图显示纵轴标签 "Power (W)"，其他子图共享该纵轴，不显示刻度数字。
    图的顶部放置全局图例，图例使用灰色边框、无背景填充，且图例中线条粗细与绘图一致。

    为了使曲线与纵轴之间留出间隙，我们将横轴的范围向左扩展，
    扩展量约为子图横轴长度的 1/20（即：左边界设为 - (right - 0) / 20）。
    同时去掉 y 轴原点处的 0（(0,0)位置的0不显示），而 x 轴上的 0 保留。

    在子图背景中加上平行于横轴的虚线，这些虚线以纵轴刻度为准（0位置除外）。
    """
    # 创建 4x3 网格子图
    fig, axes = plt.subplots(nrows=4, ncols=3,
                             figsize=(10, 2.6 * 4),
                             sharey=False)
    plt.subplots_adjust(left=0.08, right=0.98, wspace=WSPACE, hspace=HSPACE)

    # 构建图例用的空白数据线
    big_labels_all = ["Baseline", "Tensor Core (TC)", "CUDA Core (CC)", "CUDA Core Essential (CC-E)"]
    lines_for_legend = []
    labels_for_legend = []
    for lbl in big_labels_all:
        dummy_line, = plt.plot([], [],
                               linestyle=LINE_STYLE,
                               marker=MARKER_STYLE,
                               linewidth=LINE_WIDTH,
                               color=color_map[lbl],
                               label=lbl)
        lines_for_legend.append(dummy_line)
        labels_for_legend.append(lbl)

    current_dir = os.getcwd()
    power_root = os.path.join(current_dir, "..", "power")

    # 每行循环
    for row in range(4):
        # 先收集这一行三个子图的最大/最小值
        row_min, row_max = float("inf"), float("-inf")
        row_data = [None] * 3  # 保存每个子图的数据 (rel_times, powers)
        for col in range(3):
            i = row * 3 + col
            if i >= len(FOLDER_ORDER):
                continue
            folder_name = FOLDER_ORDER[i]
            folder_path = os.path.join(power_root, folder_name)
            power_txt = os.path.join(folder_path, "power.txt")
            data_list_for_plot = []
            if os.path.isdir(folder_path) and os.path.exists(power_txt):
                all_groups = parse_power_file(power_txt)
                big_labels, data_list = get_last_region_data(all_groups)
                if big_labels and data_list:
                    # 合并这一子图所有折线的功率数据
                    powers_all = []
                    for d in data_list:
                        if d is not None:
                            _, powers = d
                            powers_all.extend(powers)
                    if powers_all:
                        row_min = min(row_min, min(powers_all))
                        row_max = max(row_max, max(powers_all))
                    data_list_for_plot = data_list
            row_data[col] = (folder_name, data_list_for_plot)

        # 给这一行子图统一设置纵轴上下界，增加一点 buffer
        if row_min == float("inf") or row_max == float("-inf"):
            row_min, row_max = 0, 1  # 避免无数据报错
        y_buffer = (row_max - row_min) * 0.05
        y_min_plot = row_min - y_buffer
        y_max_plot = row_max + y_buffer

        # 遍历这一行子图绘制
        for col in range(3):
            i = row * 3 + col
            if i >= len(FOLDER_ORDER):
                continue
            folder_name, data_list = row_data[col]
            ax = axes[row][col]
            ax.set_axisbelow(True)  # 背景虚线在曲线下方
            ax.set_title(folder_name, fontsize=LABEL_TITLE_FONT_SIZE)

            # 绘制折线
            if data_list:
                for idx, lbl in enumerate(["Baseline", "Tensor Core (TC)", "CUDA Core (CC)", "CUDA Core Essential (CC-E)"]):
                    if idx < len(data_list) and data_list[idx] is not None:
                        rel_times, powers = data_list[idx]
                        color = color_map[lbl]
                        ax.plot(rel_times, powers,
                                linestyle=LINE_STYLE,
                                marker=MARKER_STYLE,
                                linewidth=LINE_WIDTH,
                                color=color,
                                label=lbl,
                                antialiased=True)

            # 设置纵轴范围
            ax.set_ylim(y_min_plot, y_max_plot)

            # 左边子图显示刻度和标签，右边只显示刻度线和虚线，不显示标签
            yticks = np.linspace(y_min_plot, y_max_plot, 3)
            ax.set_yticks(yticks)
            if col == 0:
                new_yticklabels = [str(int(round(tick))) for tick in yticks]
                ax.set_yticklabels(new_yticklabels, fontsize=TICK_FONT_SIZE)
                ax.set_ylabel("Power (W)", fontsize=LABEL_TITLE_FONT_SIZE)
            else:
                ax.set_yticklabels([])
            # 背景虚线
            for tick in yticks:
                if abs(tick) > 1e-8:
                    ax.axhline(y=tick, linestyle="--", color="gray", linewidth=1, zorder=0)

            ax.set_xlabel("Runtime (s)", fontsize=LABEL_TITLE_FONT_SIZE)
            current_xlim = ax.get_xlim()
            right_x = current_xlim[1]
            shift_amount = (right_x - 0) / 20.0
            ax.set_xlim(left=-shift_amount, right=right_x)
            ax.tick_params(axis='x', labelsize=TICK_FONT_SIZE)
            ax.tick_params(axis='y', labelsize=TICK_FONT_SIZE)

            print(f"Finished processing {folder_name}")

    # 删除多余子图
    for j in range(len(FOLDER_ORDER), 12):
        row = j // 3
        col = j % 3
        fig.delaxes(axes[row][col])

    # 全局图例
    leg = fig.legend(lines_for_legend, labels_for_legend,
                     loc="lower right",
                     bbox_to_anchor=(1, 0.03),
                     ncol=1,
                     frameon=True,
                     fontsize=LEGEND_FONT_SIZE)
    for legline in leg.get_lines():
        legline.set_linewidth(2.5)
    frame = leg.get_frame()
    frame.set_edgecolor("grey")
    frame.set_facecolor("none")

    plt.tight_layout()
    fig.savefig(output_pdf)
    plt.close(fig)
    print(f"Saved figure to {output_pdf}")


if __name__ == "__main__":
    plot_all_folders_in_grid("Figure7_power.pdf")