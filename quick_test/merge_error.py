import pandas as pd
import os

# 输入：kernel名 + 对应csv路径
input_files = [
    ("GEMV", "../benchmark/GEMV/data/error_gemv.csv"),
    ("GEMM", "../benchmark/GEMM/data/error_gemm.csv"),
    ("SpMV", "../benchmark/SpMV/data/error_spmv.csv"),
    ("SpGEMM", "../benchmark/SpGEMM/data/error_spgemm.csv"),
    ("FFT", "../benchmark/FFT/data/error_fft.csv"),
    ("Stencil", "../benchmark/Stencil/data/error_stencil.csv"),
    ("Reduction", "../benchmark/Reduction/data/error_reduction.csv"),
    ("Scan", "../benchmark/Scan/data/error_prefixsum.csv"),
    ("PiC", "../benchmark/PiC/data/error_pic.csv"),
]

# one_row_one_method kernels及其列配置信息
one_row_one_method_rules = {
    "GEMM": {
        "method_col": 3,
        "case_cols": [0, 1, 2],
        "max_col": 4,
        "avg_col": 5
    },
    "SpMV": {
        "method_col": 3,
        "case_cols": [0, 1, 2],
        "max_col": 4,
        "avg_col": 5
    },
    "SpGEMM": {
        "method_col": 1,
        "case_cols": [0],
        "max_col": 2,
        "avg_col": 3
    },
    "FFT": {
        "method_col": 0,
        "case_cols": [1, 2],
        "max_col": 4,
        "avg_col": 5
    },
    "Reduction": {
        "method_col": 0,
        "case_cols": [1, 2],
        "max_col": 3,
        "avg_col": 4
    },
    "Scan": {
        "method_col": 0,
        "case_cols": [1, 2],
        "max_col": 3,
        "avg_col": 4
    },
    "PiC": {
        "method_col": 1,
        "case_cols": [0],
        "max_col": 2,
        "avg_col": 3
    },
}

# 最后保存的结果
output_rows = []

for kernel_name, file_path in input_files:
    if not os.path.exists(file_path):
        print(f"⚠️ File {file_path} does not exist, skipping {kernel_name}")
        continue

    with open(file_path, 'r') as f:
        lines = f.readlines()

    if kernel_name in one_row_one_method_rules:
        rule = one_row_one_method_rules[kernel_name]

        grouped = {}

        for idx, line in enumerate(lines):
            line = line.strip()
            if not line:
                continue
            parts = line.split(',')
            if len(parts) <= max(rule["method_col"], rule["max_col"],
                                 rule["avg_col"]):
                print(f"⚠️ {kernel_name} 第{idx+1}行字段不足，跳过")
                continue

            method_raw = parts[rule["method_col"]].strip().lower()
            case_key = tuple(parts[col] for col in rule["case_cols"])

            try:
                max_err = float(parts[rule["max_col"]])
                avg_err = float(parts[rule["avg_col"]])
            except ValueError:
                max_err = None
                avg_err = None

            if case_key not in grouped:
                grouped[case_key] = {
                    "baseline": [],
                    "tc": [],
                    "cc": [],
                    "cce": []
                }

            for method_type in ["baseline", "tc", "cc", "cce"]:
                if method_raw == method_type:
                    grouped[case_key][method_type].append((avg_err, max_err))
                    break

        # 合并每种方法的数据
        avg_max_dict = {
            "baseline": ([], []),
            "tc": ([], []),
            "cc": ([], []),
            "cce": ([], [])
        }

        for case_data in grouped.values():
            for method_type in ["baseline", "tc", "cc", "cce"]:
                for avg_err, max_err in case_data[method_type]:
                    if avg_err is not None:
                        avg_max_dict[method_type][0].append(avg_err)
                    if max_err is not None:
                        avg_max_dict[method_type][1].append(max_err)

        def safe_mean(x):
            return sum(x) / len(x) if x else None

        def safe_max(x):
            return max(x) if x else None

        row = [kernel_name]
        for method_type in ["baseline", "tc", "cc", "cce"]:
            row.append(safe_mean(avg_max_dict[method_type][0]))
            row.append(safe_max(avg_max_dict[method_type][1]))

        output_rows.append(row)

    else:
        # 处理 one_row_many_methods 格式
        if not lines:
            print(f"⚠️ {kernel_name} 空文件，跳过")
            continue
        parts = lines[0].strip().split(',')
        # if len(parts) < 10:
        #     print(f"⚠️ {kernel_name} 第一行列数不足，跳过")
        #     continue

        try:
            baseline_max = float(parts[2]) if len(parts) > 2 else None
            baseline_avg = float(parts[3]) if len(parts) > 3 else None
            tc_max = float(parts[4]) if len(parts) > 4 else None
            tc_avg = float(parts[5]) if len(parts) > 5 else None
            cc_max = float(parts[6]) if len(parts) > 6 else None
            cc_avg = float(parts[7]) if len(parts) > 7 else None
            cce_max = float(parts[8]) if len(parts) > 8 else None
            cce_avg = float(parts[9]) if len(parts) > 9 else None
        except ValueError:
            baseline_max = baseline_avg = tc_max = tc_avg = cc_max = cc_avg = cce_max = cce_avg = None

        row = [
            kernel_name, baseline_avg, baseline_max, tc_avg, tc_max, cc_avg,
            cc_max, cce_avg, cce_max
        ]
        output_rows.append(row)

# 保存并格式化输出
columns = [
    "Kernel",
    "Baseline_Avg",
    "Baseline_Max",
    "TC_Avg",
    "TC_Max",
    "CC_Avg",
    "CC_Max",
    "CCE_Avg",
    "CCE_Max",
]

output_df = pd.DataFrame(output_rows, columns=columns)

# 保留2位有效数字，科学计数法
for col in columns[1:]:
    output_df[col] = output_df[col].apply(lambda x: f"{x:.2E}"
                                          if pd.notnull(x) else "")

# 保存CSV
output_file = "all_error.csv"
output_df.to_csv(output_file, index=False)

# 打印漂亮的表格
print("\n✅ merge all error data:\n")
print(output_df.to_string(index=False))
print(f"\n✅ the result is saved in {output_file}")
# print(f"✅ all error data is merged and saved in {output_file}")
