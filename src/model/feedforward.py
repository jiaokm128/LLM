import torch.nn as nn


class PositionwiseFFN(nn.Module):
    def __init__(self, d_model, dim_ff, dropout=0.1, disable_dropout=False, disable_layernorm=False):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(d_model, dim_ff),
            nn.ReLU(),
            nn.Dropout(dropout) if not disable_dropout else nn.Identity(),
            nn.Linear(dim_ff, d_model),
            nn.Dropout(dropout) if not disable_dropout else nn.Identity(),
        )
        self.ln = nn.LayerNorm(d_model) if not disable_layernorm else nn.Identity()

    def forward(self, x):
        return self.ln(x + self.net(x))
