import torch
import torch.nn as nn
from .attention import MultiHeadAttention
from .feedforward import PositionwiseFFN


class EncoderLayer(nn.Module):
    def __init__(self, d_model, nhead, dim_ff, dropout=0.1, disable_dropout=False, disable_layernorm=False):
        super().__init__()
        self.self_attn = MultiHeadAttention(d_model, nhead, dropout, disable_dropout, disable_layernorm)
        self.ffn = PositionwiseFFN(d_model, dim_ff, dropout, disable_dropout, disable_layernorm)
        self.norm = nn.LayerNorm(d_model) if not disable_layernorm else nn.Identity()
        self.dropout = nn.Dropout(dropout) if not disable_dropout else nn.Identity()

    def forward(self, x, src_mask=None):
        attn_out = self.self_attn(x, x, src_mask)
        x = self.norm(x + self.dropout(attn_out))
        x = self.norm(x + self.dropout(self.ffn(x)))
        return x


class Encoder(nn.Module):
    def __init__(self, vocab_size, d_model, nhead, dim_ff, num_layers, dropout=0.1,
                 disable_dropout=False, disable_layernorm=False):
        super().__init__()
        self.embed = nn.Embedding(vocab_size, d_model)
        self.dropout = nn.Dropout(dropout) if not disable_dropout else nn.Identity()
        self.layers = nn.ModuleList([
            EncoderLayer(d_model, nhead, dim_ff, dropout, disable_dropout, disable_layernorm)
            for _ in range(num_layers)
        ])
        self.final_norm = nn.LayerNorm(d_model) if not disable_layernorm else nn.Identity()

    def forward(self, src, pe, src_mask=None):
        x = self.embed(src)
        x = self.dropout(pe(x))
        for layer in self.layers:
            x = layer(x, src_mask)
        return self.final_norm(x)
