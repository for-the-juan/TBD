import os
import sys
import pandas as pd

# 检查参数
if len(sys.argv) != 2:
    print(f"python {sys.argv[0]} <prefix>")
    sys.exit(1)

prefix = sys.argv[1] if len(sys.argv) > 1 else "Ampere"
output_file = f"{prefix}_perf.csv"  # 根据参数生成输出文件名
# 手动列出 (kernel_name, 文件路径) 对
input_files = [
    ("GEMV", "../benchmark/GEMV/data/perf_gemv.csv"),
    ("GEMM", "../benchmark/GEMM/data/perf_gemm.csv"),
    ("SpMV", "../benchmark/SpMV/data/perf_spmv.csv"),
    ("SpGEMM", "../benchmark/SpGEMM/data/perf_spgemm.csv"),
    ("FFT", "../benchmark/FFT/data/perf_fft.csv"),
    ("Stencil", "../benchmark/Stencil/data/perf_stencil.csv"),
    ("Reduction", "../benchmark/Reduction/data/perf_reduction.csv"),
    ("Scan", "../benchmark/Scan/data/perf_prefixsum.csv"),
    ("BFS", "../benchmark/BFS/data/perf_bfs.csv"),
    ("PiC", "../benchmark/PiC/data/perf_pic.csv"),

    # 补全其他 kernel
]

# 每个 kernel 的处理规则
kernel_rules = {
    "GEMV": {
        "baseline_col": 3,
        "tc_col": 5,
        "cc_col": 7,
        "cce_col": 9,
        "type": "one_row_many_methods"
    },
    "GEMM": {
        "method_col": 3,
        "perf_col": 5,
        "match_cols": [0, 1, 2],
        "type": "one_row_one_method"
    },
    "SpMV": {
        "method_col": 3,
        "perf_col": 5,
        "match_cols": [0, 1],
        "type": "one_row_one_method"
    },
    "SpGEMM": {
        "method_col": 4,
        "perf_col": 6,
        "match_cols": [0, 1],
        "type": "one_row_one_method"
    },
    "FFT": {
        "method_col": 0,
        "perf_col": 6,
        "match_cols": [1, 2, 3],
        "type": "one_row_one_method"
    },
    "Stencil": {
        "method_col": 1,
        "perf_col": 5,
        "match_cols": [0, 2],
        "type": "one_row_one_method"
    },
    "Reduction": {
        "method_col": 0,
        "perf_col": 4,
        "match_cols": [1, 2],
        "type": "one_row_one_method"
    },
    "Scan": {
        "method_col": 0,
        "perf_col": 4,
        "match_cols": [1, 2],
        "type": "one_row_one_method"
    },
    "BFS": {
        "method_col": 5,
        "time_col": 6,
        "edge_col_in_tc_row": 8,
        "match_cols": [0, 1, 2],
        "type": "one_row_one_method_bfs"
    },
    "PiC": {
        "method_col": 1,
        "perf_col": 3,
        "match_cols": [0],
        "type": "one_row_one_method"
    },

    # 其他 kernel...
}

# 方法名字的标准对应（统一小写）
standard_methods = {
    "baseline": "baseline",
    "tc": "tc",
    "cc": "cc",
    "cce": "cce"
}
final_rows = []

# 开始处理
for kernel_name, file_path in input_files:
    if kernel_name not in kernel_rules:
        print(f"⚠️ {kernel_name} 没有规则，跳过")
        continue

    if not os.path.exists(file_path):
        print(f"⚠️ File {file_path} does not exist, skipping")
        continue

    rule = kernel_rules[kernel_name]

    # 打开csv自己按行读
    with open(file_path, 'r') as f:
        lines = f.readlines()

    if rule["type"] == "one_row_many_methods":
        for idx, line in enumerate(lines):
            line = line.strip()
            if not line:
                continue
            parts = line.split(',')
            if len(parts) <= max(rule["baseline_col"], rule["tc_col"],
                                 rule["cc_col"], rule["cce_col"]):
                print(f"⚠️ {kernel_name} 第{idx+1}行字段太少，跳过")
                continue

            def safe_scale(value):
                try:
                    return float(value) * 0.001
                except ValueError:
                    return None

            baseline = safe_scale(parts[rule["baseline_col"]])
            tc = safe_scale(parts[rule["tc_col"]])
            cc = safe_scale(parts[rule["cc_col"]])
            cce = safe_scale(parts[rule["cce_col"]])
            final_rows.append([kernel_name, baseline, tc, cc, cce])

    elif rule["type"] == "one_row_one_method":
        grouped = {}
        for idx, line in enumerate(lines):
            line = line.strip()
            if not line:
                continue
            parts = line.split(',')
            if len(parts) <= max(rule["method_col"], rule["perf_col"]):
                print(f"⚠️ {kernel_name} 第{idx+1}行字段太少，跳过")
                continue

            method_raw = parts[rule["method_col"]].strip().lower()
            # perf_value = parts[rule["perf_col"]]
            raw_perf = parts[rule["perf_col"]]
            try:
                perf_value = float(raw_perf) * 0.001  # <<< 这里做单位变换
            except ValueError:
                perf_value = None
            case_key = tuple(parts[col] for col in rule["match_cols"])

            if case_key not in grouped:
                grouped[case_key] = {
                    "baseline": None,
                    "tc": None,
                    "cc": None,
                    "cce": None
                }

            matched = False
            for method_type, standard_name in standard_methods.items():
                if method_raw == standard_name:
                    grouped[case_key][method_type] = perf_value
                    matched = True
                    break

            if not matched:
                print(f"⚠️ {kernel_name} 第{idx+1}行方法 '{method_raw}' 无法识别")

        # 把一组组的 case 合成一行
        for case_key, case_data in grouped.items():
            final_rows.append([
                kernel_name, case_data["baseline"], case_data["tc"],
                case_data["cc"], case_data["cce"]
            ])
    elif rule["type"] == "one_row_one_method_bfs":
        grouped = {}
        edge_values = {}

        for idx, line in enumerate(lines):
            line = line.strip()
            if not line:
                continue
            parts = line.split(',')
            if len(parts) <= max(rule["method_col"], rule["time_col"],
                                 rule["edge_col_in_tc_row"]):
                print(f"⚠️ {kernel_name} 第{idx+1}行字段太少，跳过")
                continue

            method_raw = parts[rule["method_col"]].strip().lower()
            time_value = parts[rule["time_col"]]
            case_key = tuple(parts[col] for col in rule["match_cols"])

            if case_key not in grouped:
                grouped[case_key] = {
                    "baseline": None,
                    "tc": None,
                    "cc": None,
                    "cce": None
                }

            if method_raw == "tc":
                edge = float(parts[rule["edge_col_in_tc_row"]])
                edge_values[case_key] = edge

            for method_type, standard_name in standard_methods.items():
                if method_raw == standard_name:
                    grouped[case_key][method_type] = time_value
                    break

        for case_key, case_data in grouped.items():
            if case_key not in edge_values:
                print(f"⚠️ {kernel_name} {case_key} 找不到 tc 的edge，跳过")
                continue
            edge = edge_values[case_key]

            def calc_perf(time_str):
                if time_str is None or time_str == "0" or time_str == "":
                    return None
                return edge / float(time_str) / 1000 / 1000

            final_rows.append([
                kernel_name,
                calc_perf(case_data["baseline"]),
                calc_perf(case_data["tc"]),
                calc_perf(case_data["cc"]),
                calc_perf(case_data["cce"]),
            ])
    else:
        print(f"❗ 错误：未知类型 {rule['type']}，跳过 {kernel_name}")
        continue

# 最后保存
final_df = pd.DataFrame(final_rows,
                        columns=["Kernel", "Baseline", "TC", "CC", "CCE"])
final_df.to_csv(output_file, index=False)
print(f"✅ all perf data is merged and saved in {output_file}")
