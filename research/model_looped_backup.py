import math
import random
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class Config:
    vocab_size: int = 8192
    context: int = 1024

    # trunk
    dim: int = 320
    n_heads: int = 8
    n_kv_heads: int = 2
    mlp_hidden: int = 704
    n_prelude: int = 4
    n_loop_blocks: int = 4
    n_coda: int = 4

    # looping
    loops: int = 4              # loop iterations at eval / default
    loops_min: int = 2          # train-time random range (inclusive)
    loops_max: int = 6
    iter_emb: bool = False      # learned per-iteration embedding

    rope_base: float = 10000.0
    norm_eps: float = 1e-6

    @property
    def effective_layers(self):
        return self.n_prelude + self.n_loop_blocks * self.loops + self.n_coda


# ----------------------------------------------------------------------------- rope
def rope_cache(seq_len, head_dim, device, base):
    inv_freq = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=device).float() / head_dim))
    freqs = torch.outer(torch.arange(seq_len, device=device).float(), inv_freq)
    return freqs.cos(), freqs.sin()


def apply_rope(x, cos, sin):
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)


# ----------------------------------------------------------------------------- trunk
class GQAttention(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        assert cfg.dim % cfg.n_heads == 0 and cfg.n_heads % cfg.n_kv_heads == 0
        self.n_heads = cfg.n_heads
        self.n_kv = cfg.n_kv_heads
        self.head_dim = cfg.dim // cfg.n_heads
        self.q = nn.Linear(cfg.dim, cfg.n_heads * self.head_dim, bias=False)
        self.kv = nn.Linear(cfg.dim, 2 * cfg.n_kv_heads * self.head_dim, bias=False)
        self.out = nn.Linear(cfg.n_heads * self.head_dim, cfg.dim, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=cfg.norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=cfg.norm_eps)

    def forward(self, x, cos, sin):
        B, T, _ = x.shape
        q = self.q(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k, v = self.kv(x).view(B, T, 2, self.n_kv, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k = self.q_norm(q), self.k_norm(k)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        rep = self.n_heads // self.n_kv
        k = k.repeat_interleave(rep, dim=1)
        v = v.repeat_interleave(rep, dim=1)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.out(y.transpose(1, 2).reshape(B, T, -1))


class SwiGLU(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.gate_up = nn.Linear(dim, 2 * hidden, bias=False)
        self.down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        g, u = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(g) * u)


class Block(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.norm1 = nn.RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.attn = GQAttention(cfg)
        self.norm2 = nn.RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.mlp = SwiGLU(cfg.dim, cfg.mlp_hidden)

    def forward(self, x, cos, sin):
        x = x + self.attn(self.norm1(x), cos, sin)
        return x + self.mlp(self.norm2(x))


class Model(nn.Module):
    """
    embed   : vocab -> dim
    prelude : n_prelude unique blocks
    loop    : n_loop_blocks shared blocks x loops   (prelude output re-injected each iteration)
    coda    : n_coda unique blocks
    head    : 256 -> vocab
    """

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.prelude = nn.ModuleList([Block(cfg) for _ in range(cfg.n_prelude)])
        self.loop = nn.ModuleList([Block(cfg) for _ in range(cfg.n_loop_blocks)])
        self.coda = nn.ModuleList([Block(cfg) for _ in range(cfg.n_coda)])
        self.inject = nn.Linear(cfg.dim, cfg.dim, bias=False)
        self.iter_emb = nn.Parameter(torch.zeros(cfg.loops_max, cfg.dim)) if cfg.iter_emb else None
        self.norm_out = nn.RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        self.head_dim = cfg.dim // cfg.n_heads
        self._init_weights()

    def _init_weights(self):
        resid_std = 0.02 / math.sqrt(2 * self.cfg.effective_layers)
        for name, p in self.named_parameters():
            if p.dim() < 2 or name == "iter_emb":
                continue
            if name.endswith("out.weight") or name.endswith("down.weight"):
                nn.init.normal_(p, std=resid_std)
            else:
                nn.init.normal_(p, std=0.02)
        nn.init.zeros_(self.inject.weight)   # injection starts as a no-op

    def forward(self, idx, targets=None, loops=None):
        B, T = idx.shape
        assert T <= self.cfg.context
        if loops is None:
            loops = random.randint(self.cfg.loops_min, self.cfg.loops_max) if self.training else self.cfg.loops
        cos, sin = rope_cache(T, self.head_dim, idx.device, self.cfg.rope_base)

        h = self.tok_emb(idx)
        for blk in self.prelude:
            h = blk(h, cos, sin)

        e = h
        for it in range(loops):
            h = h + self.inject(e)
            if self.iter_emb is not None:
                h = h + self.iter_emb[min(it, self.iter_emb.shape[0] - 1)]
            for blk in self.loop:
                h = blk(h, cos, sin)

        for blk in self.coda:
            h = blk(h, cos, sin)

        logits = self.head(self.norm_out(h))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-1)
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, loops=None, eos_id=None):
        for _ in range(max_new_tokens):
            ctx = idx[:, -self.cfg.context:]
            logits, _ = self(ctx, loops=loops)
            logits = logits[:, -1, :] / max(temperature, 1e-5)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            nxt = torch.multinomial(F.softmax(logits, dim=-1), 1)
            idx = torch.cat([idx, nxt], dim=1)
            if eos_id is not None and (nxt == eos_id).all():
                break
        return idx

    def param_report(self):
        n = lambda m: sum(p.numel() for p in m.parameters())
        return {
            "embed": n(self.tok_emb),
            "prelude": n(self.prelude),
            "loop": n(self.loop),
            "coda": n(self.coda),
            "head": n(self.head),
            "total": n(self),
        }


if __name__ == "__main__":
    torch.manual_seed(0)
    cfg = Config()
    m = Model(cfg)
    for k, v in m.param_report().items():
        print(f"{k:8s} {v/1e6:7.2f}M")
    print(f"effective layers @ loops={cfg.loops}: {cfg.effective_layers}")

    idx = torch.randint(0, cfg.vocab_size, (2, 256))
    m.train()
    logits, loss = m(idx[:, :-1], idx[:, 1:])
    loss.backward()
    print("logits", tuple(logits.shape), "loss", round(loss.item(), 3), "(ln V =", round(math.log(cfg.vocab_size), 3), ")")

    m.eval()
    with torch.no_grad():
        a, _ = m(idx, loops=4)
        idx2 = idx.clone()
        idx2[:, 100] = (idx2[:, 100] + 1) % cfg.vocab_size
        b, _ = m(idx2, loops=4)
    changed = ((a - b).abs().amax(dim=(0, 2)) > 1e-6).nonzero().flatten()
    print("causal ok:", changed.min().item() == 100)

    out = m.generate(idx[:, :8], max_new_tokens=8, loops=2, top_k=50)
    print("generate", tuple(out.shape))
