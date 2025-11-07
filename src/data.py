import os
import torch
from torch.utils.data import Dataset
import sentencepiece as spm
from pathlib import Path
from typing import List, Tuple

# ======================================================
# 1. 构建 SentencePiece 分词器
# ======================================================

def _save_lines_to_tmp(path, lines: List[str]):
    with open(path, 'w', encoding='utf-8') as f:
        for x in lines:
            x = x.strip()
            if x:
                f.write(x + '\n')

def build_sentencepiece(sentences: List[str], model_prefix: str, vocab_size=8000):
    tmp_file = model_prefix + ".txt"
    _save_lines_to_tmp(tmp_file, sentences)
    spm.SentencePieceTrainer.Train(
        input=tmp_file,
        model_prefix=model_prefix,
        vocab_size=vocab_size,
        character_coverage=1.0,
        model_type='bpe',
        bos_id=1, eos_id=2, pad_id=0, unk_id=3
    )
    os.remove(tmp_file)

class BPETokenizer:
    def __init__(self, model_path: str):
        self.sp = spm.SentencePieceProcessor(model_file=model_path)

    @property
    def bos_id(self): return self.sp.bos_id()
    @property
    def eos_id(self): return self.sp.eos_id()
    @property
    def pad_id(self): return self.sp.pad_id()
    @property
    def unk_id(self): return self.sp.unk_id()
    @property
    def vocab_size(self): return self.sp.vocab_size()

    def encode(self, text: str, add_bos=False, add_eos=False) -> List[int]:
        ids = self.sp.encode(text, out_type=int)
        if add_bos: ids = [self.bos_id] + ids
        if add_eos: ids = ids + [self.eos_id]
        return ids

    def decode(self, ids: List[int]) -> str:
        return self.sp.decode(ids)

# ======================================================
# 2. 本地平行语料读取
# ======================================================

class TranslationDataset(Dataset):
    """加载本地的平行语料 (src/tgt)"""
    def __init__(self, src_path, tgt_path, sp_src, sp_tgt, max_len=128, max_sentences=None):
        self.data = []
        with open(src_path, 'r', encoding='utf-8') as f_src, open(tgt_path, 'r', encoding='utf-8') as f_tgt:
            for src_line, tgt_line in zip(f_src, f_tgt):
                src = src_line.strip()
                tgt = tgt_line.strip()
                if src and tgt:
                    src_ids = sp_src.encode(src, add_bos=True, add_eos=True)[:max_len]
                    tgt_ids = sp_tgt.encode(tgt, add_bos=True, add_eos=True)[:max_len]
                    self.data.append((torch.tensor(src_ids), torch.tensor(tgt_ids)))
                    if max_sentences and len(self.data) >= max_sentences:
                        break
        print(f"✅ 加载 {len(self.data)} 条样本：{os.path.basename(src_path)}")

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return self.data[idx]

# ======================================================
# 3. Padding collate
# ======================================================

def pad_collate(batch, pad_src=0, pad_tgt=0):
    srcs, tgts = zip(*batch)
    src_l = max(len(x) for x in srcs)
    tgt_l = max(len(y) for y in tgts)
    B = len(batch)

    src_batch = torch.full((B, src_l), pad_src, dtype=torch.long)
    tgt_batch = torch.full((B, tgt_l), pad_tgt, dtype=torch.long)
    for i, (s, t) in enumerate(batch):
        src_batch[i, :len(s)] = s
        tgt_batch[i, :len(t)] = t

    tgt_inp = tgt_batch[:, :-1].contiguous()
    tgt_out = tgt_batch[:, 1:].contiguous()
    return src_batch, tgt_inp, tgt_out

# ======================================================
# 4. 构建分词器并返回
# ======================================================

def build_tokenizers(data_dir, src_lang="en", tgt_lang="de", vocab_size=8000):
    save_dir = Path(data_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    src_file = os.path.join(data_dir, f"train.{src_lang}")
    tgt_file = os.path.join(data_dir, f"train.{tgt_lang}")

    src_texts = [line.strip() for line in open(src_file, 'r', encoding='utf-8')]
    tgt_texts = [line.strip() for line in open(tgt_file, 'r', encoding='utf-8')]

    build_sentencepiece(src_texts, str(save_dir / f"sp_{src_lang}"), vocab_size)
    build_sentencepiece(tgt_texts, str(save_dir / f"sp_{tgt_lang}"), vocab_size)

    sp_src = BPETokenizer(str(save_dir / f"sp_{src_lang}.model"))
    sp_tgt = BPETokenizer(str(save_dir / f"sp_{tgt_lang}.model"))
    return sp_src, sp_tgt
