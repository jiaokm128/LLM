import os
import pandas as pd
import matplotlib.pyplot as plt

base_dir = "./results"
experiments = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]

all_logs = {}
for exp in experiments:
    csv_path = os.path.join(base_dir, exp, "training_log.csv")
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
        all_logs[exp] = df

plt.figure(figsize=(8, 5))
for exp, df in all_logs.items():
    plt.plot(df["epoch"], df["val_loss"], marker='o', label=f"{exp}")

plt.xlabel("Epoch")
plt.ylabel("Validation Loss")
plt.title("Ablation Experiment Comparison")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig(os.path.join(base_dir, "ablation_comparison.png"))
print("✅ 对比曲线已生成: results/ablation_comparison.png")

# 输出性能表格
summary = [(exp, df["train_loss"].iloc[-1], df["val_loss"].iloc[-1]) for exp, df in all_logs.items()]
summary_df = pd.DataFrame(summary, columns=["Experiment", "Final Train Loss", "Final Val Loss"])
summary_df.to_csv(os.path.join(base_dir, "ablation_summary.csv"), index=False)
print("📊 汇总表已生成: results/ablation_summary.csv")
print(summary_df)
