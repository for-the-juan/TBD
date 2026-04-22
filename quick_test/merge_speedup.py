import os
import pandas as pd

# 文件对应 GPU
gpu_files = {"Ampere": "Ampere_perf.csv", "Hopper": "Hopper_perf.csv", "Blackwel": "Blackwel_perf.csv"}

# 检查哪些文件存在
available_gpus = {gpu: f for gpu, f in gpu_files.items() if os.path.exists(f)}
if not available_gpus:
    raise FileNotFoundError("No performance files found!")

# 固定输出顺序
tc_vs_baseline_order = ["GEMM","PiC","FFT","Stencil","Scan","Reduction","BFS","GEMV","SpMV","SpGEMM"]
cc_vs_tc_order = ["GEMM","PiC","FFT","Stencil","Scan","Reduction","BFS","GEMV","SpMV","SpGEMM"]
cce_vs_tc_order = ["Scan","Reduction","BFS","GEMV","SpMV","SpGEMM"]

# 存储结果
tc_vs_baseline = {}
cc_vs_tc = {}
cce_vs_tc = {}

for gpu, file in available_gpus.items():
    df = pd.read_csv(file)
    
    for kernel in df['Kernel'].unique():
        kernel_df = df[df['Kernel'] == kernel]
        
        # TC / Baseline
        tc_base = (kernel_df['TC'] / kernel_df['Baseline']).mean()
        tc_vs_baseline.setdefault(kernel, {})[gpu] = round(tc_base, 9)
        
        # CC / TC
        if 'CC' in kernel_df.columns:
            cc_vals = kernel_df['CC']
            tc_vals = kernel_df['TC']
            valid = cc_vals.notna()
            if valid.any():
                cc_tc = (cc_vals[valid].astype(float) / tc_vals[valid].astype(float)).mean()
                cc_vs_tc.setdefault(kernel, {})[gpu] = round(cc_tc, 9)
        
        # CCE / TC
        if 'CCE' in kernel_df.columns:
            cce_vals = kernel_df['CCE']
            tc_vals = kernel_df['TC']
            valid = cce_vals.notna()
            if valid.any():
                cce_tc = (cce_vals[valid].astype(float) / tc_vals[valid].astype(float)).mean()
                cce_vs_tc.setdefault(kernel, {})[gpu] = round(cce_tc, 9)

# 写入 CSV，空值填入 None
with open("speedup.csv", "w") as f:
    # TCvsBaseline
    f.write("TCvsBaseline\n")
    f.write(",".join(["Ampere","Hopper","Blackwel"]) + "\n")
    for kernel in tc_vs_baseline_order:
        gpu_vals = tc_vs_baseline.get(kernel, {})
        row = [kernel] + [str(gpu_vals.get(gpu, "None")) for gpu in ["Ampere","Hopper","Blackwel"]]
        f.write(",".join(row) + "\n")
    
    # CCvsTC
    f.write("\nCCvsTC\n")
    f.write(",".join(["Ampere","Hopper","Blackwel"]) + "\n")
    for kernel in cc_vs_tc_order:
        gpu_vals = cc_vs_tc.get(kernel, {})
        row = [kernel] + [str(gpu_vals.get(gpu, "None")) for gpu in ["Ampere","Hopper","Blackwel"]]
        f.write(",".join(row) + "\n")
    
    # CCEvsTC
    f.write("\nCCEvsTC\n")
    f.write(",".join(["Ampere","Hopper","Blackwel"]) + "\n")
    for kernel in cce_vs_tc_order:
        gpu_vals = cce_vs_tc.get(kernel, {})
        row = [kernel] + [str(gpu_vals.get(gpu, "None")) for gpu in ["Ampere","Hopper","Blackwel"]]
        f.write(",".join(row) + "\n")

print(f"✅ all speedup data is merged and saved in speedup.csv")
