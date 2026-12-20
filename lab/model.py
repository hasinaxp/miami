"""
Tiny configurable LM for fast experiments (lab/). Pre-norm transformer: RoPE, QK-norm, GQA, SwiGLU, untied head,
logit softcap, zero-init output projections. Documents are separated by <|EOS|>; attention never crosses one.

switches (LabConfig):
  attn="full"            causal attention over the whole context
  attn="swa"             sliding window of `window` tokens; every `global_every`-th layer (counting from the last)
                         is full attention (0 = none). Cheap long context: memory/compute grow with the window.
  pkm_layers="2,4"       product-key memory (Lample et al. 2019; "Memory Layers at Scale", 2024) added as an extra
                         residual branch in those layers: pkm_keys**2 value slots (256 -> 65,536), each token looks
                         up pkm_topk of them per head. Many parameters, almost no compute: a separate fast memory.
  loop="2-4", loops=3     layers 2..4 run 3 times in a row with the same weights (recurrent depth): more compute
                         and "thinking steps" per token without more parameters.
  hidden_layer=i         forward() also returns block i's output (for training-only side losses, lab/train.py).

attention runs through SDPA with a dense boolean mask (B,1,T,T): simple, exact, fine up to a few thousand tokens.
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class LabConfig:
    vocab_size: int = 16384
    context: int = 512
    dim: int = 256
    n_layers: int = 6
    n_heads: int = 4
    n_kv_heads: int = 2
    mlp_mult: float = 8 / 3        # SwiGLU hidden = mlp_mult * dim, rounded to 64
    rope_base: float = 10000.0
    norm_eps: float = 1e-6
    logit_softcap: float = 30.0
    eos_id: int = 72

    attn: str = "full"             # full | swa
    window: int = 128              # swa: tokens each query sees (itself included)
    global_every: int = 0          # swa: every k-th layer from the top is full attention (0 = none)

    loop: str = ""                 # "a-b": layers a..b (inclusive) are repeated `loops` times ("" = none)
    loops: int = 1

    pkm_layers: str = ""           # comma-separated layer indices with a product-key memory ("" = none)
    pkm_keys: int = 256            # sub-keys per half -> pkm_keys**2 memory slots
    pkm_heads: int = 4
    pkm_topk: int = 32
    pkm_kdim: int = 128            # query/key size (split in two halves)

    def pkm_set(self):
        return {int(i) for i in self.pkm_layers.split(",") if i.strip()}

    def order(self):
        """block indices in execution order (a looped range appears `loops` times)."""
        if not self.loop or self.loops <= 1:
            return list(range(self.n_layers))
        a, b = (int(v) for v in self.loop.split("-"))
        return list(range(a)) + list(range(a, b + 1)) * self.loops + list(range(b + 1, self.n_layers))

    def global_layer(self, i):
        return self.attn == "full" or (self.global_every and (self.n_layers - 1 - i) % self.global_every == 0)


def rope_cache(T, hd, device, base):
    inv = 1.0 / (base ** (torch.arange(0, hd, 2, device=device).float() / hd))
    f = torch.outer(torch.arange(T, device=device).float(), inv)
    return f.cos(), f.sin()


def rope(x, cos, sin):                       # x (B,H,T,hd)
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), -1).flatten(-2)


def masks(idx, eos_id, window):
    """-> (full, local): (B,1,T,T) bool, True = may attend. Causal, inside one document; local adds the window."""
    B, T = idx.shape
    doc = torch.cumsum(idx == eos_id, 1)
    same = doc[:, :, None] == doc[:, None, :]
    i = torch.arange(T, device=idx.device)
    causal = i[:, None] >= i[None, :]
    full = (same & causal).unsqueeze(1)
    local = (full & ((i[:, None] - i[None, :]) < window)) if window else full
    return full, local


class Attention(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.h, self.kv, self.hd = c.n_heads, c.n_kv_heads, c.dim // c.n_heads
        self.q = nn.Linear(c.dim, c.dim, bias=False)
        self.k = nn.Linear(c.dim, self.kv * self.hd, bias=False)
        self.v = nn.Linear(c.dim, self.kv * self.hd, bias=False)
        self.o = nn.Linear(c.dim, c.dim, bias=False)
        self.qn = nn.RMSNorm(self.hd, eps=c.norm_eps)
        self.kn = nn.RMSNorm(self.hd, eps=c.norm_eps)

    def forward(self, x, cos, sin, mask):
        B, T, _ = x.shape
        q = self.qn(self.q(x).view(B, T, self.h, self.hd)).transpose(1, 2)
        k = self.kn(self.k(x).view(B, T, self.kv, self.hd)).transpose(1, 2)
        v = self.v(x).view(B, T, self.kv, self.hd).transpose(1, 2)
        q, k = rope(q, cos, sin), rope(k, cos, sin)
        y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=self.kv != self.h)
        return self.o(y.transpose(1, 2).reshape(B, T, -1))


class SwiGLU(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.gate = nn.Linear(dim, hidden, bias=False)
        self.up = nn.Linear(dim, hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        return self.down(F.silu(self.gate(x)) * self.up(x))


class ProductKeyMemory(nn.Module):
    """per head: query halves score sub-key sets; top-k of each half -> top-k of the k*k sums -> softmax-weighted
    sum of value rows. Values are an EmbeddingBag: only the selected rows are read."""

    def __init__(self, c):
        super().__init__()
        self.h, self.n, self.k, self.kd = c.pkm_heads, c.pkm_keys, c.pkm_topk, c.pkm_kdim
        self.query = nn.Linear(c.dim, self.h * self.kd, bias=False)
        self.qnorm = nn.LayerNorm(self.kd // 2, elementwise_affine=False)    # keeps sub-key scores well spread
        self.keys = nn.Parameter(torch.randn(self.h, 2, self.n, self.kd // 2) / math.sqrt(self.kd // 2))
        self.values = nn.EmbeddingBag(self.n * self.n, c.dim, mode="sum")
        nn.init.normal_(self.values.weight, std=c.dim ** -0.5)
        self.out_scale = nn.Parameter(torch.zeros(1))                        # starts as a no-op branch

    def forward(self, x):
        B, T, D = x.shape
        N, h, n, k = B * T, self.h, self.n, self.k
        q = self.qnorm(self.query(x).view(N, h, 2, self.kd // 2).float())
        keys = self.keys.float()
        s1 = torch.einsum("nhd,hkd->nhk", q[:, :, 0], keys[:, 0])
        s2 = torch.einsum("nhd,hkd->nhk", q[:, :, 1], keys[:, 1])
        v1, i1 = s1.topk(k, -1)
        v2, i2 = s2.topk(k, -1)
        all_s = (v1[..., :, None] + v2[..., None, :]).view(N, h, k * k)
        best, j = all_s.topk(k, -1)
        idx = i1.gather(-1, j // k) * n + i2.gather(-1, j % k)          # (N,h,k) slot ids
        w = F.softmax(best, -1)
        out = self.values(idx.view(N, h * k), per_sample_weights=w.view(N, h * k).to(self.values.weight.dtype))
        return (self.out_scale * out).view(B, T, D).to(x.dtype)


class Block(nn.Module):
    def __init__(self, c, layer):
        super().__init__()
        self.n1 = nn.RMSNorm(c.dim, eps=c.norm_eps)
        self.attn = Attention(c)
        self.n2 = nn.RMSNorm(c.dim, eps=c.norm_eps)
        self.mlp = SwiGLU(c.dim, 64 * max(1, round(c.mlp_mult * c.dim / 64)))
        self.pkm = ProductKeyMemory(c) if layer in c.pkm_set() else None
        self.n3 = nn.RMSNorm(c.dim, eps=c.norm_eps) if self.pkm is not None else None
        self.is_global = c.global_layer(layer)

    def forward(self, x, cos, sin, full, local):
        x = x + self.attn(self.n1(x), cos, sin, full if self.is_global else local)
        x = x + self.mlp(self.n2(x))
        if self.pkm is not None:
            x = x + self.pkm(self.n3(x))
        return x


class LabModel(nn.Module):
    def __init__(self, c: LabConfig):
        super().__init__()
        self.cfg = c
        self.emb = nn.Embedding(c.vocab_size, c.dim)
        self.blocks = nn.ModuleList(Block(c, i) for i in range(c.n_layers))
        self.norm = nn.RMSNorm(c.dim, eps=c.norm_eps)
        self.head = nn.Linear(c.dim, c.vocab_size, bias=False)
        cos, sin = rope_cache(c.context, c.dim // c.n_heads, "cpu", c.rope_base)
        self.register_buffer("cos", cos, persistent=False)
        self.register_buffer("sin", sin, persistent=False)
        for name, p in self.named_parameters():
            if p.dim() == 2 and "values" not in name and "emb" not in name:
                nn.init.normal_(p, std=0.02)
            if name.endswith(("attn.o.weight", "mlp.down.weight")):
                nn.init.zeros_(p)
        nn.init.normal_(self.emb.weight, std=1.0)

    def forward(self, idx, targets=None, hidden_layer=None):
        c = self.cfg
        T = idx.size(1)
        full, local = masks(idx, c.eos_id, c.window if c.attn == "swa" else 0)
        cos, sin = self.cos[:T], self.sin[:T]
        x = self.emb(idx)
        hidden = None
        for n, i in enumerate(c.order()):
            x = self.blocks[i](x, cos, sin, full, local)
            if n == hidden_layer:
                hidden = x
        logits = self.head(self.norm(x)).float()
        if c.logit_softcap:
            logits = c.logit_softcap * torch.tanh(logits / c.logit_softcap)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-1)
        return (logits, loss, hidden) if hidden_layer is not None else (logits, loss)

    def param_counts(self):
        tot = sum(p.numel() for p in self.parameters())
        emb = self.emb.weight.numel() + self.head.weight.numel()
        mem = sum(p.numel() for n, p in self.named_parameters() if ".pkm." in n)
        return {"total": tot, "embed_head": emb, "memory": mem, "core": tot - emb - mem}

    def flops_per_token(self):
        """forward+backward matmul FLOPs per token (6 * dense params touched + attention), memory lookups ~free."""
        c = self.cfg
        dense = self.param_counts()["core"] + self.head.weight.numel()
        order = c.order()
        per_block = (self.param_counts()["core"] - self.norm.weight.numel()) / c.n_layers
        dense = dense + per_block * (len(order) - c.n_layers)          # looped blocks cost compute again
        attn = sum(2 * 2 * (c.context if self.blocks[i].is_global else min(c.window, c.context)) * c.dim for i in order)
        return 6 * dense + 3 * attn


if __name__ == "__main__":
    torch.manual_seed(0)
    for kw in ({}, {"attn": "swa", "window": 32, "global_every": 3}, {"pkm_layers": "3", "pkm_keys": 64},
               {"loop": "2-3", "loops": 3}):
        c = LabConfig(context=128, **kw)
        m = LabModel(c)
        x = torch.randint(100, 16000, (2, 128))
        x[:, 60] = c.eos_id
        logits, loss = m(x, x)
        # causality + document mask: changing token 100 must not change logits before 100 or across the EOS
        x2 = x.clone()
        x2[:, 100] += 1
        d = (m(x2)[0] - logits).abs().amax(-1)
        x3 = x.clone()
        x3[:, 10] += 1
        d3 = (m(x3)[0] - logits).abs().amax(-1)
        ok = bool(d[:, :100].max() < 1e-5 and d[:, 100:].max() > 0 and d3[:, 60:].max() < 1e-5)
        print(kw, m.param_counts(), f"{m.flops_per_token() / 1e6:.0f} MFLOP/tok", "causal+doc ok:", ok,
              "loss", round(loss.item(), 3))
