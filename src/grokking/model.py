"""One-layer causal transformer used for modular-addition grokking."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class GrokkingTransformer(nn.Module):
    def __init__(self):
        super().__init__()
        self.W_E = nn.Parameter(torch.empty(128, 114))
        self.W_pos = nn.Parameter(torch.empty(3, 128))
        self.W_Q = nn.Parameter(torch.empty(4, 32, 128))
        self.W_K = nn.Parameter(torch.empty(4, 32, 128))
        self.W_V = nn.Parameter(torch.empty(4, 32, 128))
        self.W_O = nn.Parameter(torch.empty(128, 128))
        self.W_in = nn.Parameter(torch.empty(512, 128))
        self.b_in = nn.Parameter(torch.zeros(512))
        self.W_out = nn.Parameter(torch.empty(128, 512))
        self.b_out = nn.Parameter(torch.zeros(128))
        self.W_U = nn.Parameter(torch.empty(128, 114))
        self.reset_parameters()

    def reset_parameters(self):
        with torch.no_grad():
            for name in ("W_E", "W_pos", "W_Q", "W_K", "W_V", "W_O", "W_in", "W_out"):
                getattr(self, name).normal_(0, 1 / math.sqrt(128))
            self.W_U.normal_(0, 1 / math.sqrt(114))
            self.b_in.zero_()
            self.b_out.zero_()

    def forward_hidden(self, tokens: torch.Tensor) -> torch.Tensor:
        if tokens.ndim != 2 or tokens.shape[1] != 3:
            raise ValueError("tokens must have shape (batch, 3)")
        residual = F.embedding(tokens, self.W_E.T) + self.W_pos
        q = torch.einsum("btd,hkd->bhtk", residual, self.W_Q)
        k = torch.einsum("btd,hkd->bhtk", residual, self.W_K)
        v = torch.einsum("btd,hkd->bhtk", residual, self.W_V)
        scores = torch.matmul(q, k.transpose(-1, -2)) / math.sqrt(32)
        mask = torch.ones((3, 3), dtype=torch.bool, device=tokens.device).triu(1)
        attention = scores.masked_fill(mask, torch.finfo(scores.dtype).min).softmax(dim=-1)
        context = torch.matmul(attention, v).transpose(1, 2).reshape(tokens.shape[0], 3, 128)
        residual = residual + F.linear(context, self.W_O)
        hidden = F.relu(F.linear(residual, self.W_in, self.b_in))
        return residual + F.linear(hidden, self.W_out, self.b_out)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.forward_hidden(tokens)[:, -1] @ self.W_U
