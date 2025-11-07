import torch
import torch.nn as nn
from .positional_encoding import SinusoidalPositionalEncoding
from .encoder import Encoder
from .decoder import Decoder, generate_subsequent_mask


class Transformer(nn.Module):
    def __init__(self,
                 src_vocab_size,
                 tgt_vocab_size,
                 d_model=128,
                 nhead=4,
                 num_encoder_layers=2,
                 num_decoder_layers=2,
                 dim_feedforward=256,
                 dropout=0.1,
                 max_len=2048,
                 disable_dropout=False,
                 disable_layernorm=False):
        super().__init__()
        self.pe = SinusoidalPositionalEncoding(d_model, max_len)

        self.encoder = Encoder(
            src_vocab_size, d_model, nhead, dim_feedforward,
            num_encoder_layers, dropout, disable_dropout, disable_layernorm
        )
        self.decoder = Decoder(
            tgt_vocab_size, d_model, nhead, dim_feedforward,
            num_decoder_layers, dropout, disable_dropout, disable_layernorm
        )

    def make_padding_mask(self, seq, pad_idx):
        return (seq != pad_idx).unsqueeze(1).unsqueeze(1).bool()

    def forward(self, src, tgt_inp, src_pad_idx, tgt_pad_idx):
        src_mask = self.make_padding_mask(src, src_pad_idx)
        mem = self.encoder(src, self.pe, src_mask)

        tgt_mask_pad = self.make_padding_mask(tgt_inp, tgt_pad_idx)
        causal = generate_subsequent_mask(tgt_inp.size(1), src.device)
        tgt_mask = tgt_mask_pad & causal.bool()

        logits = self.decoder(tgt_inp, self.pe, mem, tgt_mask, src_mask)
        return logits
