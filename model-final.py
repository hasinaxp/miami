"""
model-final: the ~150M model, built from what the runs and the lab (lab/) showed.

  kept from v1/v2 (they trained cleanly for 30k+ steps):
    GQA attention with QK-norm and RoPE, SwiGLU, untied head, logit softcap, zero-init output projections,
    value residual, U-Net skips (starting at 0, from the step-7,000 weight analysis), document mask.

  new:
    1. recurrent depth (loop="6-11", loops=2): layers 6..11 run twice with the same weights, so the network does
       24 layer passes with 18 layers of parameters. In the lab, looping gave the best 2-hop reasoning score
       (0.61 vs 0.33-0.49 for three baseline seeds) at no parameter cost.
    2. local/global attention (Gemma style): most layers see only the last `window` tokens; every
       `global_every`-th layer (counting from the top) sees the whole context. Global layers use a larger RoPE
       base, so the context can be stretched later. This makes long context cheap: a 2048 context costs about
       what 1024 did. FlexAttention skips the masked-out blocks.
    3. product-key memory (pkm_layers="5"): a separate lookup table of pkm_keys**2 = 16,384 value vectors. Each
       token picks pkm_topk of them per head; reading costs almost no compute, but the table adds ~13M params that
       can store facts. Placed just before the loop: look the fact up, then reason over it.

  size (defaults): embedding 12.6M + 18 blocks 113.2M + memory 13.5M + head 12.6M = ~152M parameters.
  compute: 24 layer passes x 6.3M = ~151M matmul params per token, about the same as v1 (36 x 3.9M = 142M), so a
  training step should take about as long as the v1 run.

forward(idx, targets, hidden_layer=p, masks=m):
  hidden_layer  also return the output after execution position p (0..len(order)-1), for side losses (bottleneck.py)
  masks         from model.make_masks(idx), built outside torch.compile; None = build here
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.flex_attention import BlockMask, create_block_mask, flex_attention


@dataclass
class Config:
    vocab_size: int = 16384
    context: int = 2048

    dim: int = 768
    n_heads: int = 12
    n_kv_heads: int = 4
    mlp_hidden: int = 2048           # 2.67 x dim (v1: 704 = 0.92 x dim)
    n_layers: int = 18               # distinct blocks (parameters)
    norm_eps: float = 1e-6

    # attention
    attn_impl: str = "flex"          # flex | sdpa (dense mask; for CPU, no compile, and checking flex)
    window: int = 512                # local layers see this many tokens (itself included); 0 = every layer global
    global_every: int = 3            # every k-th layer counting from the top is global; 0 = none (all local)
    rope_base: float = 10000.0       # local layers
    rope_base_global: float = 100000.0

    # recurrent depth
    loop: str = "6-11"               # "a-b": layers a..b (inclusive) run `loops` times in a row; "" = off
    loops: int = 2

    # product-key memory
    pkm_layers: str = "5"            # comma-separated layer indices; "" = off
    pkm_keys: int = 128              # sub-keys per half -> pkm_keys**2 slots
    pkm_heads: int = 4
    pkm_topk: int = 32
    pkm_kdim: int = 256              # query size per head (two halves of 128)

    eos_id: int = None               # document separator; if set, attention never crosses documents
    logit_softcap: float = 30.0
    unet_skips: bool = True
    skip_init: float = 0.0
    value_residual: bool = True
    zero_init: bool = True

    def order(self):
        """block indices in execution order (a looped range appears `loops` times)."""
        if not self.loop or self.loops <= 1:
            return list(range(self.n_layers))
        a, b = (int(v) for v in self.loop.split("-"))
        assert 0 <= a <= b < self.n_layers, f"loop {self.loop} outside 0..{self.n_layers - 1}"
        return list(range(a)) + list(range(a, b + 1)) * self.loops + list(range(b + 1, self.n_layers))

    def is_global(self, layer):
        if not self.window or self.window >= self.context:
            return True
        return bool(self.global_every) and (self.n_layers - 1 - layer) % self.global_every == 0

    def pkm_set(self):
        return {int(i) for i in self.pkm_layers.split(",") if i.strip()}


# ----------------------------------------------------------------------------- rope
def rope_cache(seq_len, head_dim, base):
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
    f = torch.outer(torch.arange(seq_len).float(), inv)
    return f.cos(), f.sin()


def apply_rope(x, cos, sin):
    x1, x2 = x[..., 0::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)


# ----------------------------------------------------------------------------- masks
def dense_masks(idx, eos_id, window):
    """-> (global, local): (B,1,T,T) bool, True = may attend. Causal and inside one document (an EOS starts a new
    one); local also limits the distance to window - 1."""
    T = idx.size(1)
    i = torch.arange(T, device=idx.device)
    m = (i[:, None] >= i[None, :])[None]
    if eos_id is not None:
        doc = torch.cumsum(idx == eos_id, 1)
        m = m & (doc[:, :, None] == doc[:, None, :])
    m = m.unsqueeze(1)
    local = m & ((i[:, None] - i[None, :]) < window) if window else m
    return m, local


def flex_masks(idx, eos_id, window):
    """the same two masks as FlexAttention BlockMasks."""
    B, T = idx.shape
    if eos_id is not None:
        doc = torch.cumsum(idx == eos_id, 1)

        def glob(b, h, q, kv):
            return (q >= kv) & (doc[b, q] == doc[b, kv])
        nb = B
    else:
        def glob(b, h, q, kv):
            return q >= kv
        nb = None

    def local(b, h, q, kv):
        return glob(b, h, q, kv) & (q - kv < window)

    g = create_block_mask(glob, nb, None, T, T, device=idx.device)
    l = create_block_mask(local, nb, None, T, T, device=idx.device) if window else g
    return g, l


# ----------------------------------------------------------------------------- layers
class GQAttention(nn.Module):
    def __init__(self, c):
        super().__init__()
        assert c.dim % c.n_heads == 0 and c.n_heads % c.n_kv_heads == 0
        self.n_heads, self.n_kv, self.head_dim = c.n_heads, c.n_kv_heads, c.dim // c.n_heads
        self.q = nn.Linear(c.dim, c.dim, bias=False)
        self.kv = nn.Linear(c.dim, 2 * c.n_kv_heads * self.head_dim, bias=False)   # fused [k; v]
        self.out = nn.Linear(c.dim, c.dim, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=c.norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=c.norm_eps)

    def forward(self, x, cos, sin, mask, v1=None, v_lambda=None):
        B, T, _ = x.shape
        q = self.q(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k, v = self.kv(x).view(B, T, 2, self.n_kv, self.head_dim).permute(2, 0, 3, 1, 4)
        if v1 is not None:
            v = v + v_lambda.to(v.dtype) * (v1 - v)
        v_out = v
        q, k = apply_rope(self.q_norm(q), cos, sin), apply_rope(self.k_norm(k), cos, sin)
        gqa = self.n_kv != self.n_heads
        if isinstance(mask, BlockMask):
            y = flex_attention(q, k, v, block_mask=mask, enable_gqa=gqa)
        else:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=gqa)
        return self.out(y.transpose(1, 2).reshape(B, T, -1)), v_out


class SwiGLU(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.gate_up = nn.Linear(dim, 2 * hidden, bias=False)   # fused [gate; up]
        self.down = nn.Linear(hidden, dim, bias=False)

    def forward(self, x):
        g, u = self.gate_up(x).chunk(2, dim=-1)
        return self.down(F.silu(g) * u)


class ProductKeyMemory(nn.Module):
    """Lample et al. 2019 / "Memory Layers at Scale" (2024). Per head: the query's two halves score two sets of
    pkm_keys sub-keys; the top-k of each half give k*k candidate slots, the top-k of those are read and summed with
    softmax weights. Values live in an EmbeddingBag, so only the chosen rows are touched. out_scale starts at 0,
    so the branch starts as a no-op."""

    def __init__(self, c):
        super().__init__()
        self.h, self.n, self.k, self.kd = c.pkm_heads, c.pkm_keys, c.pkm_topk, c.pkm_kdim
        self.query = nn.Linear(c.dim, self.h * self.kd, bias=False)
        self.qnorm = nn.LayerNorm(self.kd // 2, elementwise_affine=False)
        self.keys = nn.Parameter(torch.randn(self.h, 2, self.n, self.kd // 2) / math.sqrt(self.kd // 2))
        self.values = nn.EmbeddingBag(self.n * self.n, c.dim, mode="sum")
        self.out_scale = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        B, T, D = x.shape
        N, h, n, k = B * T, self.h, self.n, self.k
        q = self.qnorm(self.query(x).view(N, h, 2, self.kd // 2).float())
        keys = self.keys.float()
        s1 = torch.einsum("nhd,hkd->nhk", q[:, :, 0], keys[:, 0])
        s2 = torch.einsum("nhd,hkd->nhk", q[:, :, 1], keys[:, 1])
        v1, i1 = s1.topk(k, -1)
        v2, i2 = s2.topk(k, -1)
        best, j = (v1[..., :, None] + v2[..., None, :]).view(N, h, k * k).topk(k, -1)
        slot = i1.gather(-1, j // k) * n + i2.gather(-1, j % k)                     # (N, h, k)
        w = F.softmax(best, -1)
        out = self.values(slot.view(N, h * k), per_sample_weights=w.view(N, h * k).to(self.values.weight.dtype))
        return (self.out_scale * out).view(B, T, D).to(x.dtype)


class Block(nn.Module):
    def __init__(self, c, layer):
        super().__init__()
        self.is_global = c.is_global(layer)
        self.norm1 = nn.RMSNorm(c.dim, eps=c.norm_eps)
        self.attn = GQAttention(c)
        self.norm2 = nn.RMSNorm(c.dim, eps=c.norm_eps)
        self.mlp = SwiGLU(c.dim, c.mlp_hidden)
        self.pkm = ProductKeyMemory(c) if layer in c.pkm_set() else None
        self.norm3 = nn.RMSNorm(c.dim, eps=c.norm_eps) if self.pkm is not None else None

    def forward(self, x, rope, masks, v1=None, v_lambda=None):
        (cos, sin), mask = (rope[1], masks[0]) if self.is_global else (rope[0], masks[1])
        a, v = self.attn(self.norm1(x), cos, sin, mask, v1, v_lambda)
        x = x + a
        x = x + self.mlp(self.norm2(x))
        if self.pkm is not None:
            x = x + self.pkm(self.norm3(x))
        return x, v


# ----------------------------------------------------------------------------- model
class Model(nn.Module):
    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.order = cfg.order()
        P = len(self.order)                                  # execution positions
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.blocks = nn.ModuleList(Block(cfg, i) for i in range(cfg.n_layers))
        # skips and value lambdas are per execution position, so the two passes of a looped layer get their own
        self.n_enc = P // 2 if cfg.unet_skips else 0
        self.skip_weights = (nn.Parameter(torch.full((P - self.n_enc,), float(cfg.skip_init)))
                             if cfg.unet_skips else None)
        self.v_lambdas = nn.Parameter(torch.full((P - 1,), 0.5)) if cfg.value_residual else None
        self.norm_out = nn.RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        hd = cfg.dim // cfg.n_heads
        for name, base in (("local", cfg.rope_base), ("global", cfg.rope_base_global)):
            cos, sin = rope_cache(cfg.context, hd, base)
            self.register_buffer(f"cos_{name}", cos, persistent=False)
            self.register_buffer(f"sin_{name}", sin, persistent=False)
        self._init_weights()

    def _init_weights(self):
        for name, p in self.named_parameters():
            if p.dim() < 2 or ".pkm.keys" in name:
                continue
            if ".pkm.values" in name:
                nn.init.normal_(p, std=self.cfg.dim ** -0.5)
            elif name.endswith(("attn.out.weight", "mlp.down.weight")) and self.cfg.zero_init:
                nn.init.zeros_(p)
            elif name.endswith(("attn.out.weight", "mlp.down.weight")):
                nn.init.normal_(p, std=0.02 / math.sqrt(2 * len(self.order)))
            else:
                nn.init.normal_(p, std=0.02)

    def make_masks(self, idx):
        """(global, local) attention masks for idx: BlockMasks (flex) or dense bool tensors (sdpa)."""
        c = self.cfg
        window = c.window if c.window and c.window < idx.size(1) else 0
        if c.attn_impl == "flex":
            return flex_masks(idx, c.eos_id, window)
        if c.attn_impl != "sdpa":
            raise ValueError(f"attn_impl {c.attn_impl!r}")
        return dense_masks(idx, c.eos_id, window)

    def forward(self, idx, targets=None, hidden_layer=None, masks=None):
        B, T = idx.shape
        assert T <= self.cfg.context
        masks = masks if masks is not None else self.make_masks(idx)
        rope = ((self.cos_local[:T], self.sin_local[:T]), (self.cos_global[:T], self.sin_global[:T]))
        h = self.tok_emb(idx)
        skips, v1, hidden = [], None, None
        for p, i in enumerate(self.order):
            if p >= self.n_enc and skips:
                h = h + self.skip_weights[p - self.n_enc].to(h.dtype) * skips.pop()
            h, v = self.blocks[i](h, rope, masks, v1, self.v_lambdas[p - 1] if v1 is not None else None)
            if p == 0 and self.cfg.value_residual:
                v1 = v
            if p < self.n_enc:
                skips.append(h)
            if p == hidden_layer:
                hidden = h
        logits = self.head(self.norm_out(h)).float()
        if self.cfg.logit_softcap:
            c = self.cfg.logit_softcap
            logits = c * torch.tanh(logits / c)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-1)
        if hidden_layer is not None:
            return logits, loss, hidden
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, eos_id=None):
        """plain sampling, no KV cache (recomputes the context each token)."""
        for _ in range(max_new_tokens):
            logits, _ = self(idx[:, -self.cfg.context:])
            logits = logits[:, -1, :] / max(temperature, 1e-5)
            if top_k is not None:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[:, [-1]]] = -float("inf")
            nxt = torch.multinomial(F.softmax(logits, dim=-1), 1)
            idx = torch.cat([idx, nxt], dim=1)
            if eos_id is not None and (nxt == eos_id).all():
                break
        return idx

    # ------------------------------------------------------------------------- reporting
    def param_report(self):
        n = lambda ps: sum(p.numel() for p in ps)
        named = dict(self.named_parameters())
        mem = n(p for k, p in named.items() if ".pkm." in k)
        blocks = n(self.blocks.parameters()) - mem
        return {"embed": self.tok_emb.weight.numel(), "head": n(self.head.parameters()) + n(self.norm_out.parameters()),
                "blocks": blocks, "per_block": n(self.blocks[0].parameters()), "memory": mem,
                "scalars": n(p for p in (self.skip_weights, self.v_lambdas) if p is not None), "total": n(named.values())}

    def matmul_params_per_token(self):
        """weights each token is multiplied with in one forward pass (looped blocks count each pass; the memory
        table counts only the rows read)."""
        r, c = self.param_report(), self.cfg
        per = sum(p.numel() for n, p in self.blocks[0].named_parameters() if p.dim() >= 2 and ".pkm." not in n)
        mem = sum(blk.pkm.query.weight.numel() + c.pkm_heads * c.pkm_topk * c.dim
                  for blk in self.blocks if blk.pkm is not None)
        return per * len(self.order) + mem + self.head.weight.numel()

    def describe(self):
        c, r = self.cfg, self.param_report()
        M = lambda x: f"{x / 1e6:6.2f}M"
        n_glob = sum(b.is_global for b in self.blocks)
        lay = "".join("G" if b.is_global else "l" for b in self.blocks)
        return "\n".join([
            "model-final",
            f"  vocab {c.vocab_size:,} | context {c.context} | dim {c.dim} | heads {c.n_heads} (kv {c.n_kv_heads}) | "
            f"mlp hidden {c.mlp_hidden} (SwiGLU)",
            f"  {c.n_layers} blocks, {len(self.order)} passes: order {self.order}",
            f"  attention: {n_glob} global (rope {c.rope_base_global:g}) / {c.n_layers - n_glob} local "
            f"(window {c.window}, rope {c.rope_base:g}) | layers {lay} | impl {c.attn_impl}",
            f"  memory: layers [{c.pkm_layers}] | {c.pkm_keys ** 2:,} slots x {c.dim} | {c.pkm_heads} heads x top "
            f"{c.pkm_topk}" if c.pkm_set() else "  memory: off",
            f"  U-Net skips {'on (init ' + format(c.skip_init, 'g') + ')' if c.unet_skips else 'off'} | value residual "
            f"{'on' if c.value_residual else 'off'} | doc mask {'eos ' + str(c.eos_id) if c.eos_id is not None else 'off'}"
            f" | softcap {c.logit_softcap:g}",
            "params",
            f"  embedding {M(r['embed'])} | blocks {M(r['blocks'])} ({c.n_layers} x {M(r['blocks'] / c.n_layers).strip()})"
            f" | memory {M(r['memory'])} | head {M(r['head'])}",
            f"  total     {M(r['total'])} | matmul params per token {M(self.matmul_params_per_token())}",
        ])


if __name__ == "__main__":
    torch.manual_seed(0)
    m = Model(Config(attn_impl="sdpa"))
    print(m.describe(), "\n")

    def rand_init(model):        # zero-init branches would make the mask tests pass trivially
        for n, p in model.named_parameters():
            if p.dim() >= 2:
                torch.nn.init.normal_(p, std=0.02)
            if n.endswith("out_scale"):
                torch.nn.init.ones_(p)
        return model.eval()

    small = dict(vocab_size=512, context=128, dim=64, n_heads=4, n_kv_heads=2, mlp_hidden=128, n_layers=6,
                 loop="2-3", loops=2, pkm_layers="2", pkm_keys=8, pkm_topk=4, pkm_kdim=32, attn_impl="sdpa")
    x = torch.randint(10, 512, (2, 128))

    # training step works and gradients reach every parameter (memory included once out_scale moves)
    mt = Model(Config(**small))
    _, loss = mt(x[:, :-1], x[:, 1:])
    loss.backward()
    print("loss", round(loss.item(), 3), "~ ln V", round(math.log(512), 3),
          "| out_scale grad", mt.blocks[2].pkm.out_scale.grad.item() != 0)

    # causality
    ms = rand_init(Model(Config(**small)))
    with torch.no_grad():
        a, _ = ms(x)
        x2 = x.clone(); x2[:, 100] += 1
        d = (ms(x2)[0] - a).abs().amax((0, 2))
    print("causal ok:", bool(d[:100].max() < 1e-6 and d[100:].min() > 0))

    # document mask: EOS at 60; changing token 10 must not change anything from 60 on
    md = rand_init(Model(Config(**small, eos_id=1)))
    xe = x.clone(); xe[:, 60] = 1
    with torch.no_grad():
        a, _ = md(xe)
        x3 = xe.clone(); x3[:, 10] += 1
        d = (md(x3)[0] - a).abs().amax((0, 2))
    print("doc mask ok:", bool(d[:10].max() < 1e-6 and d[10:60].max() > 0 and d[60:].max() < 1e-6))

    # sliding window: all-local, no loop, 3 layers of window 8 -> a token reaches at most 3 * 7 = 21 positions ahead
    mw = rand_init(Model(Config(**{**small, "loop": "", "n_layers": 3, "pkm_layers": ""}, window=8, global_every=0)))
    with torch.no_grad():
        a, _ = mw(x)
        x4 = x.clone(); x4[:, 20] += 1
        d = (mw(x4)[0] - a).abs().amax((0, 2))
    print("window ok:", bool(d[20:42].min() > 0 and d[42:].max() < 1e-6), "(reach", int(d.nonzero().max()) - 20, ")")

    # flex == sdpa (GPU only: FlexAttention needs it for speed and backward)
    if torch.cuda.is_available():
        for eos in (1, None):
            mf = rand_init(Model(Config(**{**small, "attn_impl": "flex"}, eos_id=eos, window=32, global_every=2))).cuda()
            mq = Model(Config(**small, eos_id=eos, window=32, global_every=2)).cuda().eval()
            mq.load_state_dict(mf.state_dict())
            xc = xe.cuda()
            with torch.no_grad():
                a, _ = mf(xc)
                b, _ = mq(xc)
            print(f"flex == sdpa (eos {eos}):", torch.allclose(a, b, atol=1e-3), f"(max diff {(a - b).abs().max():.1e})")
