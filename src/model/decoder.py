import torch
import torch.nn as nn
from .attention import MultiHeadAttention
from .feedforward import PositionwiseFFN


def generate_subsequent_mask(L, device):
    """生成自回归 Mask"""
    mask = torch.tril(torch.ones(L, L, device=device)).unsqueeze(0).unsqueeze(0)
    return mask.bool()


class DecoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_ff, dropout=0.1, disable_dropout=False, disable_layernorm=False):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, nhead, dropout, disable_dropout, disable_layernorm)
        self.cross_attn = MultiHeadAttention(d_model, nhead, dropout, disable_dropout, disable_layernorm)
        self.ffn = PositionwiseFFN(d_model, dim_ff, dropout, disable_dropout, disable_layernorm)
        self.norm = nn.LayerNorm(d_model) if not disable_layernorm else nn.Identity()
        self.dropout = nn.Dropout(dropout) if not disable_dropout else nn.Identity()

    def forward(self, x, memory, tgt_mask=None, mem_mask=None):
        x = self.norm(x + self.dropout(self.self_attn(x, x, tgt_mask)))
        x = self.norm(x + self.dropout(self.cross_attn(x, memory, mem_mask)))
        x = self.norm(x + self.dropout(self.ffn(x)))
        return x


class Decoder(nn.Module):
    def __init__(self, vocab_size, d_model, nhead, dim_ff, num_layers, dropout=0.1,
                 disable_dropout=False, disable_layernorm=False):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.dropout = nn.Dropout(dropout) if not disable_dropout else nn.Identity()
        self.layers = nn.ModuleList([
            DecoderLayer(d_model, nhead, dim_ff, dropout, disable_dropout, disable_layernorm)
            for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model) if not disable_layernorm else nn.Identity()
        self.proj = nn.Linear(d_model, vocab_size, bias=False)

    def forward(self, tgt, pe, memory, tgt_mask=None, mem_mask=None):
        x = self.embed(tgt)
        x = self.dropout(pe(x))
        for layer in self.layers:
            x = layer(x, memory, tgt_mask, mem_mask)
        x = self.final_norm(x)
        return self.proj(x)
