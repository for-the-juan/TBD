# edp_pro.py
import os
import re
import numpy as np
import pandas as pd

# ----- 可调参数 -----
folders = ['GEMM', 'PiC', 'FFT', 'Stencil', 'Scan', 'Reduction', 'BFS', 'GEMV', 'SpMV', 'SpGEMM']

# 基础路径：代码位置上一级的 power 目录
base_dir = os.path.abspath(os.path.join(os.getcwd(), '..', 'power'))

group_labels_full = ['Baseline', 'TC', 'CC', 'CC-E']

pattern = re.compile(r'\[(\d+)\]\s+(\d+)')

def process_folder(folder):
    """读取 txt 文件并计算每组 EDP"""
    file_path = os.path.join(base_dir, folder, 'power.txt')
    if not os.path.exists(file_path):
        print(f"文件 {file_path} 不存在，跳过")
        return folder, [np.nan]*len(group_labels_full)

    with open(file_path, 'r') as f:
        lines = f.readlines()

    group_data = []
    group_metrics = []

    for line in lines:
        line = line.strip()
        if not line:
            continue
        if line.lower() == 'end':
            if group_data:
                last_time = group_data[-1][0]
                effective_end = last_time - 5_000_000
                if effective_end > 0:
                    valid_values = [p for (t, p) in group_data if t <= effective_end]
                    if valid_values:
                        valid_values = np.array(valid_values, dtype=np.float64)
                        avg_power_mW = np.mean(valid_values)
                        avg_power_W = avg_power_mW / 1000
                        duration_s = effective_end / 1e6
                        edp_value = avg_power_W * (duration_s**2) / 1000
                        group_metrics.append(edp_value)
                group_data = []
            continue

        m = pattern.match(line)
        if m:
            time_us = int(m.group(1))
            power = float(m.group(2))
            group_data.append((time_us, power))
        else:
            print(f"无法解析行: {line} in {file_path}")

    # 处理最后一组
    if group_data:
        last_time = group_data[-1][0]
        effective_end = last_time - 5_000_000
        if effective_end > 0:
            valid_values = [p for (t, p) in group_data if t <= effective_end]
            if valid_values:
                valid_values = np.array(valid_values, dtype=np.float64)
                avg_power_mW = np.mean(valid_values)
                avg_power_W = avg_power_mW / 1000
                duration_s = effective_end / 1e6
                edp_value = avg_power_W * (duration_s**2)
                group_metrics.append(edp_value)
    return folder, group_metrics

def geo_mean(values):
    values = [v for v in values if not np.isnan(v)]
    if not values:
        return np.nan
    return np.prod(values)**(1/len(values))

def main():
    folder_metrics = {}
    for folder in folders:
        name, metrics = process_folder(folder)
        folder_metrics[name] = metrics
        print(f"{name}: {metrics}")

    # 组织 DataFrame
    df = pd.DataFrame(index=folders, columns=group_labels_full, dtype=float)
    for k, v in folder_metrics.items():
        for i, val in enumerate(v):
            if i < len(group_labels_full):
                df.loc[k, group_labels_full[i]] = val

    # 计算 Q I、Q II-III、Q IV 的几何平均数
    kernels_q1 = ['GEMM', 'PiC', 'FFT', 'Stencil']
    kernels_q2 = ['Scan', 'Reduction']
    kernels_q3 = ['SpMV', 'GEMV', 'BFS', 'SpGEMM']

    df.loc['Q I'] = [geo_mean([df.loc[k, g] for k in kernels_q1]) for g in group_labels_full]
    df.loc['Q II-III'] = [geo_mean([df.loc[k, g] for k in kernels_q2]) for g in group_labels_full]
    df.loc['Q IV'] = [geo_mean([df.loc[k, g] for k in kernels_q3]) for g in group_labels_full]

    # 写入 Excel
    output_file = 'edp.csv'
    df.to_csv(output_file, index=True)
    print(f"已生成 {output_file}")

if __name__ == "__main__":
    main()
