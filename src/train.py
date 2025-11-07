import torch
from torch.utils.data import DataLoader
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import CosineAnnealingLR
from tqdm import tqdm
import argparse
import os
import pandas as pd
import matplotlib.pyplot as plt

from data import build_tokenizers, TranslationDataset, pad_collate
from model.transformer import Transformer


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data_dir", type=str, default="./data/iwslt2017")
    parser.add_argument("--src_lang", type=str, default="en")
    parser.add_argument("--tgt_lang", type=str, default="de")
    parser.add_argument("--max_len", type=int, default=128)
    parser.add_argument("--max_sentences", type=int, default=10000)
    parser.add_argument("--batch_size", type=int, default=32)
    parser.add_argument("--vocab_size", type=int, default=8000)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--save_dir", type=str, default="./results")

    # === 消融实验参数 ===
    parser.add_argument("--disable_dropout", action="store_true")
    parser.add_argument("--disable_scheduler", action="store_true")
    parser.add_argument("--disable_layernorm", action="store_true")

    args = parser.parse_args()

    # === 保存路径 ===
    exp_name = []
    if args.disable_dropout: exp_name.append("no_dropout")
    if args.disable_scheduler: exp_name.append("no_scheduler")
    if args.disable_layernorm: exp_name.append("no_layernorm")
    exp_name = "_".join(exp_name) if exp_name else "baseline"
    save_dir = os.path.join(args.save_dir, exp_name)
    os.makedirs(save_dir, exist_ok=True)

    print("📦 加载分词器中...")
    sp_src, sp_tgt = build_tokenizers(args.data_dir, args.src_lang, args.tgt_lang, args.vocab_size)

    print("📂 加载训练/验证数据...")
    train_data = TranslationDataset(
        f"{args.data_dir}/train.{args.src_lang}",
        f"{args.data_dir}/train.{args.tgt_lang}",
        sp_src, sp_tgt, max_len=args.max_len, max_sentences=args.max_sentences
    )
    val_data = TranslationDataset(
        f"{args.data_dir}/validation.{args.src_lang}",
        f"{args.data_dir}/validation.{args.tgt_lang}",
        sp_src, sp_tgt, max_len=args.max_len, max_sentences=args.max_sentences // 10
    )

    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True,
                              collate_fn=lambda x: pad_collate(x, sp_src.pad_id, sp_tgt.pad_id))
    val_loader = DataLoader(val_data, batch_size=args.batch_size, shuffle=False,
                            collate_fn=lambda x: pad_collate(x, sp_src.pad_id, sp_tgt.pad_id))

    # === 初始化模型 ===
    dropout_rate = 0.0 if args.disable_dropout else 0.1
    model = Transformer(
        src_vocab_size=sp_src.vocab_size,
        tgt_vocab_size=sp_tgt.vocab_size,
        d_model=512,
        nhead=8,
        num_encoder_layers=6,
        num_decoder_layers=6,
        dim_feedforward=2048,
        dropout=dropout_rate,
        disable_layernorm=args.disable_layernorm
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    # === 参数统计 ===
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"📊 模型参数总数: {total_params:,} | 可训练参数: {trainable_params:,}")

    optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = None if args.disable_scheduler else CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.CrossEntropyLoss(ignore_index=sp_tgt.pad_id)

    # === 日志变量 ===
    train_losses, val_losses, lr_list = [], [], []

    print("🚀 开始训练...")
    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0

        for src, tgt_inp, tgt_out in tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.epochs}"):
            src, tgt_inp, tgt_out = src.to(device), tgt_inp.to(device), tgt_out.to(device)
            optimizer.zero_grad()

            logits = model(src, tgt_inp, sp_src.pad_id, sp_tgt.pad_id)
            loss = criterion(logits.view(-1, logits.size(-1)), tgt_out.view(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            total_loss += loss.item()

        avg_train = total_loss / len(train_loader)
        train_losses.append(avg_train)

        # === 验证 ===
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for src, tgt_inp, tgt_out in val_loader:
                src, tgt_inp, tgt_out = src.to(device), tgt_inp.to(device), tgt_out.to(device)
                logits = model(src, tgt_inp, sp_src.pad_id, sp_tgt.pad_id)
                loss = criterion(logits.view(-1, logits.size(-1)), tgt_out.view(-1))
                val_loss += loss.item()
        avg_val = val_loss / len(val_loader)
        val_losses.append(avg_val)

        lr_now = optimizer.param_groups[0]["lr"]
        lr_list.append(lr_now)
        if scheduler: scheduler.step()

        print(f"📘 Epoch {epoch + 1}: Train={avg_train:.4f} | Val={avg_val:.4f} | LR={lr_now:.6f}")
        torch.save(model.state_dict(), os.path.join(save_dir, f"epoch_{epoch + 1}.pt"))

    # === 保存日志 ===
    df = pd.DataFrame({
        "epoch": range(1, args.epochs + 1),
        "train_loss": train_losses,
        "val_loss": val_losses,
        "lr": lr_list
    })
    csv_path = os.path.join(save_dir, "training_log.csv")
    df.to_csv(csv_path, index=False)
    print(f"✅ 日志已保存至: {csv_path}")

    # === 绘制曲线 ===
    plt.figure(figsize=(8, 5))
    plt.plot(df["epoch"], df["train_loss"], marker='o', label='Train Loss')
    plt.plot(df["epoch"], df["val_loss"], marker='s', label='Val Loss')
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"Training Curve ({exp_name})")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(os.path.join(save_dir, "training_curve.png"))
    print("📈 曲线图已保存 ✅")


if __name__ == "__main__":
    main()
