import os
from datasets import load_dataset

# ✅ 从 Hugging Face 缓存加载，而不是 load_from_disk
print("📦 正在加载 IWSLT2017 (en-de) 数据集（本地缓存）...")
dataset = load_dataset("IWSLT/iwslt2017", "iwslt2017-en-de", cache_dir=r"C:\Users\jiaok\Desktop\transformer_assignment_package\data")

save_dir = "./data/iwslt2017"
os.makedirs(save_dir, exist_ok=True)

for split in ["train", "validation", "test"]:
    if split not in dataset:
        print(f"⚠️ 未找到 {split} 分集，跳过。")
        continue

    en_path = os.path.join(save_dir, f"{split}.en")
    de_path = os.path.join(save_dir, f"{split}.de")

    print(f"📝 正在导出 {split} ...")
    with open(en_path, "w", encoding="utf-8") as f_en, open(de_path, "w", encoding="utf-8") as f_de:
        for item in dataset[split]:
            src = item["translation"]["en"].strip()
            tgt = item["translation"]["de"].strip()
            if src and tgt:
                f_en.write(src + "\n")
                f_de.write(tgt + "\n")

    print(f"✅ 已导出 {split}：{en_path}, {de_path}")

print("\n🎉 所有数据导出完成！输出目录：", os.path.abspath(save_dir))
