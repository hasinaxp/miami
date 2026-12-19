"""
Compressed-memory bottleneck: an auxiliary, training-only loss for pretrain.py (bot=true).

Each training sequence (T input tokens) is cut into N = T/m chunks of m tokens.

  compressor  trunk hidden states after block read_layer -> RMSNorm -> Linear(dim, d) -> one bidirectional
              block inside each chunk -> attention pooling with a learned query -> mu, logvar in R^dz.
              e_i = mu + sigma * eps while training, mu at eval.
  decoder     its own token embedding, start token, dec_layers blocks and output head (nothing shared with the
              trunk). Chunk j >= 1 is predicted from the memory slots W e_0 .. W e_{j-1}, the start token and
              chunk j's own tokens, causally. All chunks of a row go through the decoder as one sequence, kept
              apart by one attention mask (decoder_layout), so chunk j never sees a raw token of an earlier
              chunk. raw_ablation=True also lets it see every earlier raw token (control: memory is then redundant).
  loss        lambda * (L_bot + beta_t * KL(N(mu, sigma^2) || N(0, I))); pretrain.py ramps beta_t from 0 to
              bot_beta over the first half of training. L_bot's gradient reaches the trunk through e: not detached.

Chunks are not aligned to documents: a chunk's memory slots may come from the previous document (the trunk's
document mask is not applied here). Every row has the same layout, so the mask is built once.

None of this is part of the model that is kept: pretrain.py stores these weights in ckpt["side"], apart from
the trunk's ckpt["model"], and the trunk-only exports leave them out.

  python3 bottleneck.py      # self-tests: no leakage, trunk state_dict unchanged, gradients reach the trunk
"""
import math
from dataclasses import dataclass, replace

import torch
import torch.nn as nn
import torch.nn.functional as F

from model import Block, Config, rope_cache


@dataclass
class BotConfig:
    m: int = 32                # chunk length; context must be divisible by it
    dz: int = 64               # memory size per chunk
    dim: int = 256             # width of the compressor and decoder
    dec_layers: int = 2        # decoder blocks
    read_layer: int = None     # trunk block whose output is compressed; None = n_layers // 2 - 1
    raw_ablation: bool = False # decoder also sees all raw past tokens (control experiment)


def side_block_cfg(cfg, d):
    """a trunk Block at width d: 64-dim heads, no GQA, SwiGLU hidden ~8/3 d."""
    heads = max(1, d // 64)
    return replace(cfg, dim=d, n_heads=heads, n_kv_heads=heads, mlp_hidden=64 * max(1, round(8 / 3 * d / 64)))


def decoder_layout(T, m, raw):
    """One decoder row = [slots 0..N-2] [raw x_0..x_{(N-1)m-1}, only if raw] [segment j=1..N-1, m entries each].
    Segment j = start token, x_{jm} .. x_{jm+m-2}, predicting x_{jm} .. x_{jm+m-1}.
    Returns (mask (L, L) bool, True = may attend; rope positions (L,); index of the first segment entry).
      slot i      sees slots <= i
      raw t       sees raw <= t
      segment j   sees slots < j, raw < jm (if raw), and its own segment causally; never another segment.
    Positions: token x_t at t, segment j's start at jm-1, slot i at (i+1)m-1 (where its chunk ends)."""
    N = T // m
    S, G = N - 1, (N - 1) * m
    R = G if raw else 0
    slot_i, raw_t = torch.arange(S), torch.arange(R)
    seg_j, seg_k = torch.arange(1, N).repeat_interleave(m), torch.arange(m).repeat(S)
    L, g0 = S + R + G, S + R
    mask = torch.zeros(L, L, dtype=torch.bool)
    mask[:S, :S] = torch.ones(S, S, dtype=torch.bool).tril()
    if R:
        mask[S:g0, S:g0] = torch.ones(R, R, dtype=torch.bool).tril()
        mask[g0:, S:g0] = raw_t[None, :] < (seg_j * m)[:, None]
    mask[g0:, :S] = slot_i[None, :] < seg_j[:, None]
    mask[g0:, g0:] = (seg_j[:, None] == seg_j[None, :]) & (seg_k[None, :] <= seg_k[:, None])
    pos = torch.cat([(slot_i + 1) * m - 1, raw_t, seg_j * m + seg_k - 1])
    return mask, pos, g0


class Bottleneck(nn.Module):
    def __init__(self, cfg: Config, bc: BotConfig):
        super().__init__()
        T, m, d = cfg.context, bc.m, bc.dim
        assert T % m == 0, f"context {T} is not divisible by bot_m {m}"
        assert T // m >= 2, "need at least 2 chunks"
        self.cfg, self.bc, self.m, self.N, self.d = cfg, bc, m, T // m, d
        self.read_layer = cfg.n_layers // 2 - 1 if bc.read_layer is None else bc.read_layer
        assert 0 <= self.read_layer < cfg.n_layers, f"bot_read_layer {self.read_layer} not in 0..{cfg.n_layers - 1}"
        scfg = side_block_cfg(cfg, d)
        self.heads = scfg.n_heads
        eps = cfg.norm_eps

        # compressor
        self.c_norm = nn.RMSNorm(cfg.dim, eps=eps)
        self.c_in = nn.Linear(cfg.dim, d, bias=False)
        self.c_block = Block(scfg)
        self.c_pool_q = nn.Parameter(torch.zeros(d))                 # learned query, one per head
        self.c_pool_kv = nn.Linear(d, 2 * d, bias=False)
        self.c_pool_proj = nn.Linear(d, d, bias=False)
        self.c_out_norm = nn.RMSNorm(d, eps=eps)
        self.c_stats = nn.Linear(d, 2 * bc.dz)                        # -> mu, logvar

        # decoder
        self.d_mem = nn.Linear(bc.dz, d, bias=False)                  # e -> memory slot (no bias: e = 0 is empty)
        self.d_emb = nn.Embedding(cfg.vocab_size, d)
        self.d_start = nn.Parameter(torch.zeros(d))
        self.d_blocks = nn.ModuleList([Block(scfg) for _ in range(bc.dec_layers)])
        self.d_norm = nn.RMSNorm(d, eps=eps)
        self.d_head = nn.Linear(d, cfg.vocab_size, bias=False)

        hd = d // self.heads
        c_cos, c_sin = rope_cache(m, hd, "cpu", cfg.rope_base)
        mask, pos, self.g0 = decoder_layout(T, m, bc.raw_ablation)
        cos, sin = rope_cache(T, hd, "cpu", cfg.rope_base)
        for name, t in (("c_cos", c_cos), ("c_sin", c_sin), ("c_mask", torch.ones(1, 1, m, m, dtype=torch.bool)),
                        ("d_cos", cos[pos]), ("d_sin", sin[pos]), ("d_mask", mask[None, None])):
            self.register_buffer(name, t, persistent=False)
        self.avg_keys = mask.sum().item() / mask.size(0)
        self._init_weights()

    def _init_weights(self):
        """as the trunk: block out/down projections start at 0, other matrices N(0, 0.02)"""
        for name, p in self.named_parameters():
            if name in ("c_pool_q", "d_start"):
                nn.init.normal_(p, std=0.02)
            elif p.dim() < 2:
                continue
            elif name.endswith("attn.out.weight") or name.endswith("mlp.down.weight"):
                nn.init.zeros_(p)
            else:
                nn.init.normal_(p, std=0.02)
        nn.init.zeros_(self.c_stats.bias)

    # ------------------------------------------------------------------ compressor
    def compress(self, h):
        """h (B, T, dim) trunk hidden states -> mu, logvar (B, N, dz), float32."""
        B, T, _ = h.shape
        N, m, d, H = self.N, self.m, self.d, self.heads
        x = self.c_in(self.c_norm(h)).view(B * N, m, d)
        x, _ = self.c_block(x, self.c_cos, self.c_sin, self.c_mask)  # all-True mask = bidirectional in the chunk
        k, v = self.c_pool_kv(x).view(B * N, m, 2, H, d // H).permute(2, 0, 3, 1, 4)
        q = self.c_pool_q.view(1, H, 1, d // H).to(k.dtype).expand(B * N, H, 1, d // H)
        y = F.scaled_dot_product_attention(q, k, v).reshape(B * N, d)
        mu, logvar = self.c_stats(self.c_out_norm(self.c_pool_proj(y))).float().chunk(2, dim=-1)
        return mu.view(B, N, -1), logvar.clamp(-10, 10).view(B, N, -1)

    # ------------------------------------------------------------------ decoder
    def decode(self, e, idx):
        """e (B, N, dz) memories, idx (B, T) input tokens -> logits (B, N-1, m, V) for chunks 1..N-1, targets."""
        B = idx.size(0)
        N, m, d = self.N, self.m, self.d
        tgt = idx[:, m:].reshape(B, N - 1, m)
        seg = torch.cat([self.d_start.view(1, 1, 1, d).expand(B, N - 1, 1, d),
                         self.d_emb(tgt[:, :, :-1])], dim=2).view(B, (N - 1) * m, d)
        parts = [self.d_mem(e[:, :N - 1]).to(seg.dtype)]
        if self.bc.raw_ablation:
            parts.append(self.d_emb(idx[:, :(N - 1) * m]))
        x = torch.cat(parts + [seg], dim=1)
        for blk in self.d_blocks:
            x, _ = blk(x, self.d_cos, self.d_sin, self.d_mask)
        logits = self.d_head(self.d_norm(x[:, self.g0:]))
        if self.cfg.logit_softcap:
            c = self.cfg.logit_softcap
            logits = c * torch.tanh(logits.float() / c)
        return logits.view(B, N - 1, m, -1), tgt

    def forward(self, h, idx, sample=True, zero_mem=False):
        """-> (per-token bottleneck CE (B, N-1, m), KL per chunk averaged over chunks and rows).
        sample: e = mu + sigma*eps (training) else mu. zero_mem: e = 0 (the no-memory baseline)."""
        mu, logvar = self.compress(h)
        if zero_mem:
            e = torch.zeros_like(mu)
        elif sample:
            e = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)
        else:
            e = mu
        logits, tgt = self.decode(e, idx)
        ce = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), tgt.reshape(-1),
                             reduction="none").view(tgt.shape)
        kl = 0.5 * (mu.square() + logvar.exp() - 1 - logvar).sum(-1).mean()
        return ce, kl

    # ------------------------------------------------------------------ reporting
    def flops_per_token(self):
        """forward matmul + attention FLOPs per trunk token: (side, trunk). An estimate for the <10% budget."""
        c, d, m, T, V = self.cfg, self.d, self.m, self.cfg.context, self.cfg.vocab_size
        hd = c.dim // c.n_heads
        trunk_blk = c.dim * (c.n_heads + 2 * c.n_kv_heads) * hd + c.n_heads * hd * c.dim + 3 * c.dim * c.mlp_hidden
        trunk = 2 * (c.n_layers * trunk_blk + c.dim * V) + c.n_layers * 4 * (T / 2) * c.dim
        blk = sum(p.numel() for n, p in self.c_block.named_parameters() if p.dim() >= 2)
        L, G = self.d_mask.size(-1), (self.N - 1) * m
        comp = 2 * (c.dim * d + blk + 2 * d * d) + 4 * m * d + 2 * (d * d + 2 * d * self.bc.dz) / m
        dec = (L / T) * len(self.d_blocks) * (2 * blk + 4 * self.avg_keys * d) + (G / T) * 2 * d * V \
            + ((self.N - 1) / T) * 2 * self.bc.dz * d
        return comp + dec, trunk

    def describe(self):
        n = lambda mod: sum(p.numel() for p in mod.parameters())
        side, trunk = self.flops_per_token()
        comp = n(self) - n(self.d_emb) - n(self.d_blocks) - n(self.d_norm) - n(self.d_head) - self.d_mem.weight.numel() \
            - self.d_start.numel()
        return (f"bottleneck (training only, not saved with the trunk)\n"
                f"  chunks {self.N} x {self.m} tokens | dz {self.bc.dz} | width {self.d} ({self.heads} heads) | "
                f"reads trunk block {self.read_layer} | decoder {len(self.d_blocks)} blocks | "
                f"raw ablation {'ON' if self.bc.raw_ablation else 'off'}\n"
                f"  params {n(self) / 1e6:.2f}M: compressor {comp / 1e6:.2f}M, decoder "
                f"{(n(self) - comp) / 1e6:.2f}M (own embedding {n(self.d_emb) / 1e6:.2f}M + head "
                f"{n(self.d_head) / 1e6:.2f}M)\n"
                f"  ~{100 * side / trunk:.1f}% of trunk forward FLOPs (estimate)")


# ---------------------------------------------------------------------------- self-tests
if __name__ == "__main__":
    from model import Model
    torch.manual_seed(0)
    cfg = Config(vocab_size=512, context=64, dim=64, n_heads=2, n_kv_heads=1, mlp_hidden=128, n_layers=4)
    bc = BotConfig(m=8, dz=16, dim=64, dec_layers=2)
    trunk_keys = {k: v.shape for k, v in Model(cfg).state_dict().items()}

    def randomize(mod):   # zero-init blocks would make leakage tests pass trivially
        for p in mod.parameters():
            if p.dim() >= 2:
                nn.init.normal_(p, std=0.1)

    # 1. decoder segment j depends on raw tokens of chunk j only (memory fixed); with raw_ablation, on earlier ones too
    for raw in (False, True):
        side = Bottleneck(cfg, replace(bc, raw_ablation=raw)).eval()
        randomize(side)
        idx = torch.randint(0, cfg.vocab_size, (2, cfg.context))
        e = torch.randn(2, side.N, bc.dz)
        with torch.no_grad():
            a, _ = side.decode(e, idx)
            idx2 = idx.clone()
            idx2[:, 2 * bc.m + 3] = (idx2[:, 2 * bc.m + 3] + 1) % cfg.vocab_size   # a token in chunk 2
            b, _ = side.decode(e, idx2)
        d = (a - b).abs().amax(dim=(0, 2, 3))              # per decoded chunk 1..N-1
        own = d[1]                                          # chunk 2 = decoded index 1
        later = d[2:].max()
        earlier = d[0]
        ok = earlier < 1e-6 and own > 1e-6 and ((later > 1e-6) if raw else (later < 1e-6))
        print(f"leakage test (raw_ablation={raw}): {'ok' if ok else 'FAILED'} "
              f"(earlier {earlier:.1e}, own {own:.1e}, later chunks {later:.1e})")
        # memory slot j-1 and later: chunk j must not see e_j.. ; must see e_{j-1}
        with torch.no_grad():
            e2 = e.clone()
            e2[:, 3] += 1.0                                  # memory of chunk 3 -> visible to chunks 4..
            c, _ = side.decode(e2, idx)
        dm = (a - c).abs().amax(dim=(0, 2, 3))
        ok = dm[:3].max() < 1e-6 and dm[3:].min() > 1e-6
        print(f"memory causality (raw_ablation={raw}): {'ok' if ok else 'FAILED'}")

    # 2. trunk architecture unchanged; hidden_layer only adds an output
    trunk = Model(cfg)
    assert {k: v.shape for k, v in trunk.state_dict().items()} == trunk_keys
    randomize(trunk)
    side = Bottleneck(cfg, bc)
    randomize(side)
    idx = torch.randint(0, cfg.vocab_size, (2, cfg.context + 1))
    l1, loss1 = trunk(idx[:, :-1], idx[:, 1:])
    l2, loss2, h = trunk(idx[:, :-1], idx[:, 1:], hidden_layer=side.read_layer)
    print("trunk unchanged:", torch.equal(l1, l2) and torch.equal(loss1, loss2))

    # 3. L_bot gradients reach the trunk below the read layer (through e), not the head above it
    ce, kl = side(h, idx[:, :-1])
    (ce.mean() + 1e-3 * kl).backward()
    below = trunk.blocks[0].mlp.down.weight.grad
    above = trunk.blocks[-1].mlp.down.weight.grad
    print("gradient reaches trunk:", below is not None and below.abs().sum().item() > 0,
          "| none above read layer:", above is None or above.abs().sum().item() == 0)
    print(f"shapes: ce {tuple(ce.shape)}, kl {kl.item():.3f}")
    print(Bottleneck(Config(vocab_size=16384, context=1024, n_layers=36), BotConfig()).describe())
