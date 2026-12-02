"""Structured temporal backbones; residual GRU or shared Transformer + task heads."""
from __future__ import annotations

import math

import torch
from torch import nn

from .spec import STATIC_FEATURES, TARGETS, TREATMENTS, VARIABLES


class ResidualGRU(nn.Module):
    def __init__(self, use_actions: bool = True, hidden_size: int = 48,
                 num_layers: int = 1, sequence_size: int = None, action_size: int = None):
        super().__init__()
        if num_layers < 1:
            raise ValueError("GRU层数必须至少为1")
        self.use_actions = use_actions
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.sequence_size = sequence_size if sequence_size is not None else len(VARIABLES)*4
        self.action_size = action_size if action_size is not None else len(TREATMENTS)
        input_size = self.sequence_size + (self.action_size if use_actions else 0)
        self.gru = nn.GRU(input_size, hidden_size, num_layers=num_layers,
                          dropout=0.0, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_size + len(STATIC_FEATURES) + len(TARGETS) * 2, hidden_size),
            nn.ReLU(), nn.Linear(hidden_size, len(TARGETS)))
        # Start at the same last-value baseline used in evaluation.
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, sequence, actions, static, baseline, last_mask):
        x = torch.cat([sequence, actions], dim=-1) if self.use_actions else sequence
        _, hidden = self.gru(x)
        correction = self.head(torch.cat([hidden[-1], static, baseline, last_mask], dim=-1))
        return baseline + correction


class MultiHeadTransformer(nn.Module):
    """One history encoder and four independently parameterized regression heads.

    Attention is bidirectional *within* the already-known 0-24h history. No
    future token/label is provided, and no per-hour intermediate forecast is used.
    A missing observation is an informative masked feature, not padded time.
    """
    def __init__(self, use_actions: bool = True, hidden_size: int = 48,
                 num_layers: int = 2, sequence_size: int = None, action_size: int = None,
                 attention_heads: int = 4, feedforward_size: int = None,
                 dropout: float = 0.0, max_steps: int = 24):
        super().__init__()
        if num_layers < 1 or attention_heads < 1 or hidden_size < 2 or hidden_size % attention_heads:
            raise ValueError("层数/注意力头必须为正，hidden_size>=2且能被注意力头数整除")
        self.use_actions, self.hidden_size, self.num_layers = use_actions, hidden_size, num_layers
        self.sequence_size = sequence_size if sequence_size is not None else len(VARIABLES)*4
        self.action_size = action_size if action_size is not None else len(TREATMENTS)
        self.attention_heads = attention_heads
        self.feedforward_size = feedforward_size if feedforward_size is not None else hidden_size*2
        self.dropout = dropout
        input_size = self.sequence_size + (self.action_size if use_actions else 0)
        self.input_projection = nn.Linear(input_size, hidden_size)
        positions = torch.arange(max_steps, dtype=torch.float32).unsqueeze(1)
        rates = torch.exp(torch.arange(0, hidden_size, 2, dtype=torch.float32)*(-math.log(10000.0)/hidden_size))
        positional = torch.zeros(max_steps, hidden_size)
        positional[:, 0::2] = torch.sin(positions*rates)
        positional[:, 1::2] = torch.cos(positions*rates[:positional[:, 1::2].shape[1]])
        self.register_buffer("position_encoding", positional)
        layer = nn.TransformerEncoderLayer(
            d_model=hidden_size, nhead=attention_heads, dim_feedforward=self.feedforward_size,
            dropout=dropout, activation="gelu", batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(layer, num_layers=num_layers,
                                              norm=nn.LayerNorm(hidden_size), enable_nested_tensor=False)
        # PyTorch clones the initial layer. Independently initialize all layers,
        # rather than starting the entire stack with identical attention weights.
        for block in self.encoder.layers:
            for module in block.modules():
                if isinstance(module, nn.MultiheadAttention):
                    nn.init.xavier_uniform_(module.in_proj_weight)
                    nn.init.zeros_(module.in_proj_bias)
                elif isinstance(module, nn.Linear):
                    nn.init.xavier_uniform_(module.weight)
                    nn.init.zeros_(module.bias)
        context_size = hidden_size + len(STATIC_FEATURES) + len(TARGETS)*2
        self.prediction_heads = nn.ModuleDict({
            target: nn.Sequential(nn.Linear(context_size, hidden_size//2), nn.ReLU(),
                                   nn.Linear(hidden_size//2, 1)) for target in TARGETS})
        for head in self.prediction_heads.values():
            nn.init.zeros_(head[-1].weight)
            nn.init.zeros_(head[-1].bias)

    def forward(self, sequence, actions, static, baseline, last_mask):
        if not 0 < sequence.shape[1] <= self.position_encoding.shape[0]:
            raise ValueError("输入小时数不在模型位置编码支持范围内")
        x = torch.cat([sequence, actions], dim=-1) if self.use_actions else sequence
        tokens = self.input_projection(x) + self.position_encoding[:x.shape[1]].unsqueeze(0)
        shared = self.encoder(tokens)[:, -1]
        context = torch.cat([shared, static, baseline, last_mask], dim=-1)
        corrections = torch.cat([self.prediction_heads[t](context) for t in TARGETS], dim=-1)
        return baseline + corrections


def build_model(backbone="gru", **kwargs):
    if backbone == "gru":
        # Attention-specific arguments must not affect the historical GRU model.
        return ResidualGRU(**{k: v for k, v in kwargs.items()
                              if k not in {"attention_heads", "feedforward_size", "dropout"}})
    if backbone == "transformer":
        return MultiHeadTransformer(**kwargs)
    raise ValueError(f"不支持的主干：{backbone}")


def masked_huber(prediction, target, mask):
    # Mask before reducing; missing targets must neither change loss nor its denominator.
    safe_target = torch.where(mask.bool(), target, prediction.detach())
    loss = torch.nn.functional.huber_loss(prediction, safe_target, reduction="none", delta=1.0)
    return (loss * mask).sum() / mask.sum().clamp(min=1)
