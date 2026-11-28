from contextlib import contextmanager
import math
from typing import Callable, Literal
import torch
from numpy.ma.core import masked
from torch import nn, Tensor
import torch.nn.functional as F
import pytorch_lightning as pl

from util.ddp import auto_ddp_predict_step
from util.transformer import (
    PositionalEncoding,
    ExtendedTransformerEncoderLayer,
    ExtendedTransformerEncoder,
    ExtendedTransformerDecoderLayer,
    ExtendedTransformerDecoder,
    CosineWarmupScheduler,
    gen_causal_mask,
)

MAX_ALLOW_LEN = 200


def y_to_pw(y_list, end_tok=97):
    pw_list = []
    for y in y_list:
        pw = []
        for ch in y[1:]:  # skip start_tok
            if ch == end_tok:
                break
            if ch > 0 and ch < 96:
                pw.append(chr(ch + 31))
        pw_list.append(''.join(pw))
    return pw_list


class TransformerPIIModel(pl.LightningModule):
    # Train
    def __init__(self, hparams,mode='normal'):
        super().__init__()
        self.save_hyperparameters()
        self.ntoken = hparams.ntoken
        self.d_model = hparams.d_model
        self.embedding = nn.Embedding(hparams.ntoken, self.d_model, padding_idx=0)
        self.pos_encoder = PositionalEncoding(self.d_model, hparams.dropout)
        self.transformer_encoder = ExtendedTransformerEncoder(
            ExtendedTransformerEncoderLayer(
                self.d_model,
                hparams.nhead,
                hparams.d_hid,
                hparams.dropout,
                batch_first=True,
            ),
            hparams.nlayer,
        )
        self.mlp = nn.Linear(self.d_model, hparams.ntoken)
        self.mode=mode
        # self.temperature = getattr(hparams, 'temperature', 1.)
        self.lr = hparams.learning_rate
        self.warmup_epochs = getattr(hparams, 'warmup_epochs', None)

        self.init_weights()  # TODO: why?

        self.predict_func: str = 'beam_search'

    def init_weights(self) -> None:
        for p in self.parameters():
            if p.dim() > 1:
                nn.init.xavier_uniform_(p)

    def get_logits(self, x: Tensor) -> Tensor:
        x_len = x.size(1)
        # tgt_mask = self.tgt_mask[:x_len, :x_len]
        x_mask = gen_causal_mask(x_len, x.device)
        x = self.embedding(x)
        y=math.sqrt(self.d_model)
        x = x * y
        x = self.pos_encoder(x)
        x = self.transformer_encoder(x, x_mask, is_causal=True)
        logits = self.mlp(x)
        return logits

    def get_tgt_log_prob(
        self, src: Tensor, tgt: Tensor, logits: Tensor | None = None
    ) -> Tensor:
        hparams = self.hparams.hparams
        max_len = hparams.max_len
        x = torch.cat([src, tgt], dim=1)
        pii_len = src.size(1)
        if logits is None:
            logits = self.get_logits(x[:, :-1])
        prob_dist = logits.log_softmax(2)
        # set Pr(<end_tok>|len==max_len) = 1
        if tgt.size(1) >= max_len + 2:
            prob_dist[:, pii_len + max_len + 1, :] = -math.inf
            prob_dist[:, pii_len + max_len + 1, 97] = 0.0
        # set Pr(<pad>) = 1
        prob_dist[:, :, 0] = 0.0
        cond_prob = (
            prob_dist[:, pii_len:, :].gather(2, tgt[:, 1:].unsqueeze(2)).squeeze(2)
        )
        return cond_prob.to(torch.float64).sum(1)

    def forward(self, src: Tensor, tgt: Tensor) -> Tensor:
        return self.get_logits(torch.cat([src, tgt], dim=1))[:, src.size(1):]

    # @torch.compile()
    # @torch.compile(mode='reduce-overhead')
    def calc_loss(self, batch: tuple[Tensor, Tensor, Tensor] | tuple[Tensor, Tensor, Tensor, Tensor]):
        if self.mode=='normal':
            x, y, y_len = batch
            y = y[:, : y_len.max()+10]  # start_tok and end_tok
            logits=self(x, y[:,:-1])
            loss = F.cross_entropy(
                logits.reshape(-1, self.ntoken), y[:, 1:].reshape(-1), ignore_index=0
            )
        elif self.mode=='uname':
            x ,y, y_len, mask = batch
            y = y[:, : y_len.max()]  # start_tok and end_tok 621
            mask = mask[:, : y_len.max() - 1]# 621
            logits=self(x, y[:,:-1])
            batch_size, seq_len_minus1 = logits.shape[:2]

            losses = F.cross_entropy(
                logits.reshape(-1, self.ntoken),
                y[:, 1:].reshape(-1),
                ignore_index=0,
                reduction='none',
            ).reshape(batch_size, seq_len_minus1)

            masked_losses=losses*mask
            if mask.sum() > 0:
                loss = masked_losses.sum() / mask.sum()
            else:
                loss = torch.tensor(0.0, requires_grad=True).to(y.device)
        else:
            raise NotImplementedError
        return loss

    def training_step(self, batch, batch_idx):
        loss = self.calc_loss(batch)
        self.log(f'train_loss', loss, sync_dist=False, prog_bar=True)
        return loss

    def validation_step(self, batch, batch_idx):
        loss = self.calc_loss(batch)
        self.log(f'val_loss', loss, sync_dist=True, prog_bar=False)
        return loss

    def test_step(self, batch, batch_idx):
        loss = self.calc_loss(batch)
        self.log(f'test_loss', loss, sync_dist=True, prog_bar=True)
        return loss

    def calc_prob(self, batch: tuple[Tensor, Tensor, Tensor]):
        x, y, y_len = batch
        y = y[:, : y_len.max() + 2]  # start_tok and end_tok
        return (self.get_tgt_log_prob(x, y).exp(),)

    @auto_ddp_predict_step
    def predict_step(self, batch, batch_idx):
        return getattr(self, self.predict_func)(batch)

    def configure_optimizers(self):
        optimizer = torch.optim.AdamW(
            self.parameters(), lr=self.lr, amsgrad=True, fused=True
        )
        # We don't return the lr scheduler because we need to apply it per iteration, not per epoch
        self.lr_scheduler = CosineWarmupScheduler(
            optimizer,
            warmup=self.hparams.hparams.warmup,
            max_iters=self.hparams.hparams.max_iters,
        )
        return optimizer

    def optimizer_step(self, *args, **kwargs):
        super().optimizer_step(*args, **kwargs)
        self.lr_scheduler.step()  # Step per iteration
