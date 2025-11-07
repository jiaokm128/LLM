import math
import torch
import torch.nn as nn


# === 缩放点积注意力 ===
class ScaledDotProductAttention(nn.Module):
    def __init__(self, d_k, dropout=0.1, disable_dropout=False):
        super().__init__()
        self.scale = 1.0 / math.sqrt(d_k)
        self.dropout = nn.Dropout(dropout) if not disable_dropout else nn.Identity()

    def forward(self, Q, K, V, attn_mask=None):
        # Q,K,V: (B, h, L, d_k)
        scores = torch.matmul(Q, K.transpose(-2, -1)) * self.scale  # (B,h,Lq,Lk)
        if attn_mask is not None:
            scores = scores.masked_fill(~attn_mask.bool(), float('-inf'))  # ✅ bool 掩码
        attn = torch.softmax(scores, dim=-1)
        attn = self.dropout(attn)
        out = torch.matmul(attn, V)
        return out, attn


# === 多头注意力 ===
class MultiHeadAttention(nn.Module):
    def __init__(self, d_model, nhead, dropout=0.1, disable_dropout=False, disable_layernorm=False):
        super().__init__()
        assert d_model % nhead == 0
        self.d_model = d_model
        self.nhead = nhead
        self.d_k = d_model // nhead

        self.Wq = nn.Linear(d_model, d_model, bias=False)
        self.Wk = nn.Linear(d_model, d_model, bias=False)
        self.Wv = nn.Linear(d_model, d_model, bias=False)
        self.out = nn.Linear(d_model, d_model, bias=False)

        self.attn = ScaledDotProductAttention(self.d_k, dropout, disable_dropout)
        self.dropout = nn.Dropout(dropout) if not disable_dropout else nn.Identity()
        self.ln = nn.LayerNorm(d_model) if not disable_layernorm else nn.Identity()

    def forward(self, x_q, x_kv, mask=None):
        B, Lq, D = x_q.size()
        Lk = x_kv.size(1)

        Q = self.Wq(x_q).view(B, Lq, self.nhead, self.d_k).transpose(1, 2)
        K = self.Wk(x_kv).view(B, Lk, self.nhead, self.d_k).transpose(1, 2)
        V = self.Wv(x_kv).view(B, Lk, self.nhead, self.d_k).transpose(1, 2)

        out, _ = self.attn(Q, K, V, attn_mask=mask)
        out = out.transpose(1, 2).contiguous().view(B, Lq, D)
        out = self.out(out)
        out = self.dropout(out)
        return self.ln(x_q + out)  # residual + LN
