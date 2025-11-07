#!/usr/bin/env bash
set -e

export OMP_NUM_THREADS=1
export TOKENIZERS_PARALLELISM=false

python -u src/train.py \
  --task mt_iwslt \
  --src_lang en --tgt_lang de \
  --dataset iwslt2017 \
  --max_sentences 12000 \
  --vocab_size 8000 \
  --d_model 128 \
  --nhead 4 \
  --num_encoder_layers 2 \
  --num_decoder_layers 2 \
  --dim_ff 256 \
  --dropout 0.1 \
  --batch_size 32 \
  --max_tokens 256 \
  --epochs 10 \
  --lr 3e-4 \
  --warmup_steps 1000 \
  --seed 42 \
  --save_dir results
