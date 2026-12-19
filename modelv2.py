"""
modelv2: model.py with the changes suggested by the step-7,000 weight analysis.

  1. U-Net skip weights start at skip_init (0.0) instead of 1.0. In v1, 11 of 18 skips decayed from 1.0 to
     |w| < 0.1 and the first went to -0.77: training spent effort undoing the init.
  2. Wider MLP, fewer layers, same budget: 24 blocks x mlp_hidden 1408 (~116M block params) instead of
     36 x 704 (~115M). v1's matrices sat at ~82% effective rank with mlp_hidden only 0.92x dim.
  3. FlexAttention for the document mask (attn_impl="flex"): attention skips fully masked blocks instead of
     the dense (B, 1, T, T) mask that keeps SDPA off its fast kernels. attn_impl="sdpa" is the v1 path.
     Build the mask with Model.make_mask() outside torch.compile and pass it as forward(block_mask=...);
     if none is passed, forward builds it (fine uncompiled, e.g. generation).

Same state_dict names as model.py (shapes follow the config), so tools that read ckpt["cfg"] and ckpt["model"]
work once they construct modelv2.Model; pretrainv2 marks its checkpoints with arch="modelv2".
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.attention.flex_attention import BlockMask, create_block_mask, flex_attention

# SDPA broadcasts kv heads itself from torch 2.5 (enable_gqa); older versions need an explicit copy
_SDPA_GQA = tuple(int(v) for v in torch.__version__.split("+")[0].split(".")[:2]) >= (2, 5)


@dataclass
class Config:
    vocab_size: int = 16384
    context: int = 1024

    # trunk
    dim: int = 768
    n_heads: int = 12
    n_kv_heads: int = 4
    mlp_hidden: int = 1408      # v1: 704 (0.92x dim); now 1.83x dim
    n_layers: int = 24          # v1: 36; 24 x 1408 keeps the block parameter count (~116M vs ~115M)
    skip_init: float = 0.0      # v1: 1.0. U-Net skip weights start here
    attn_impl: str = "flex"     # flex | sdpa (v1 path: dense mask)
    rope_base: float = 10000.0
    norm_eps: float = 1e-6

    eos_id: int = None          # document separator; if set, attention never crosses documents
    logit_softcap: float = 30.0 # logits -> c * tanh(logits / c); 0 disables
    unet_skips: bool = True     # first half's outputs feed the mirrored second-half layers
    value_residual: bool = True # layers 1.. mix in layer 0's attention values
    zero_init: bool = True      # out/down projections start at 0 (else small normal init)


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
        self.kv = nn.Linear(cfg.dim, 2 * cfg.n_kv_heads * self.head_dim, bias=False)   # fused [k; v]
        self.out = nn.Linear(cfg.n_heads * self.head_dim, cfg.dim, bias=False)
        self.q_norm = nn.RMSNorm(self.head_dim, eps=cfg.norm_eps)
        self.k_norm = nn.RMSNorm(self.head_dim, eps=cfg.norm_eps)

    def forward(self, x, cos, sin, mask, v1=None, v_lambda=None):
        """mask: a flex BlockMask, a (B, 1, T, T) bool tensor (True = may attend), or None for plain causal.
        v1, v_lambda: value residual, v <- v + v_lambda * (v1 - v), v1 = the first layer's values.
        Returns (output, v) so the first layer can hand its values on."""
        B, T, _ = x.shape
        q = self.q(x).view(B, T, self.n_heads, self.head_dim).transpose(1, 2)
        k, v = self.kv(x).view(B, T, 2, self.n_kv, self.head_dim).permute(2, 0, 3, 1, 4)
        if v1 is not None:
            v = v + v_lambda.to(v.dtype) * (v1 - v)
        v_out = v
        q, k = self.q_norm(q), self.k_norm(k)
        q, k = apply_rope(q, cos, sin), apply_rope(k, cos, sin)
        if isinstance(mask, BlockMask):
            y = flex_attention(q, k, v, block_mask=mask, enable_gqa=self.n_kv != self.n_heads)
            return self.out(y.transpose(1, 2).reshape(B, T, -1)), v_out
        causal = mask is None
        if _SDPA_GQA:
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal, enable_gqa=True)
        else:
            rep = self.n_heads // self.n_kv
            k = k.repeat_interleave(rep, dim=1)
            v = v.repeat_interleave(rep, dim=1)
            y = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, is_causal=causal)
        return self.out(y.transpose(1, 2).reshape(B, T, -1)), v_out


class SwiGLU(nn.Module):
    def __init__(self, dim, hidden):
        super().__init__()
        self.gate_up = nn.Linear(dim, 2 * hidden, bias=False)   # fused [gate; up]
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

    def forward(self, x, cos, sin, mask, v1=None, v_lambda=None):
        a, v = self.attn(self.norm1(x), cos, sin, mask, v1, v_lambda)
        x = x + a
        return x + self.mlp(self.norm2(x)), v


def doc_causal_mask(idx, eos_id):
    """(B, 1, T, T) bool: causal, and only within a document. An EOS token starts a new document
    (it sees only itself), so the token before it, which predicts it, still sees its own document."""
    doc = torch.cumsum(idx == eos_id, dim=1)                                     # (B, T)
    T = idx.size(1)
    causal = torch.ones(T, T, dtype=torch.bool, device=idx.device).tril()
    return (causal & (doc[:, :, None] == doc[:, None, :])).unsqueeze(1)


def doc_block_mask(idx, eos_id):
    """flex BlockMask with the same rule as doc_causal_mask: causal, and only within a document (an EOS starts
    a new one). Build it outside torch.compile and pass it to Model.forward(block_mask=...)."""
    doc = torch.cumsum(idx == eos_id, dim=1)
    B, T = idx.shape

    def mask_mod(b, h, q, kv):
        return (q >= kv) & (doc[b, q] == doc[b, kv])

    return create_block_mask(mask_mod, B, None, T, T, device=idx.device)


def causal_block_mask(T, device):
    return create_block_mask(lambda b, h, q, kv: q >= kv, None, None, T, T, device=device)


class Model(nn.Module):
    """embed -> n_layers transformer blocks (each its own weights) -> norm -> head

      U-Net skips      the first half's outputs are added (scaled by skip_weights) into the
                       mirrored layers of the second half
      value residual   every layer after the first mixes in layer 0's attention values (v_lambdas)
      document mask    with cfg.eos_id set, attention stays inside each document
      logit softcap    logits = c * tanh(logits / c)
    """

    def __init__(self, cfg: Config):
        super().__init__()
        self.cfg = cfg
        self.tok_emb = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.n_enc = cfg.n_layers // 2 if cfg.unet_skips else 0
        self.skip_weights = (nn.Parameter(torch.full((cfg.n_layers - self.n_enc,), float(cfg.skip_init)))
                             if cfg.unet_skips else None)
        self.v_lambdas = nn.Parameter(torch.full((cfg.n_layers - 1,), 0.5)) if cfg.value_residual else None
        self.norm_out = nn.RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        self.head_dim = cfg.dim // cfg.n_heads
        # RoPE tables for the full context, built once; sliced to T in forward.
        # Non-persistent: not in state_dict, so old checkpoints still load.
        cos, sin = rope_cache(cfg.context, self.head_dim, "cpu", cfg.rope_base)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self._init_weights()

    def _init_weights(self):
        """residual-branch outputs start at zero, so every block starts as the identity"""
        resid_std = 0.02 / math.sqrt(2 * self.cfg.n_layers)
        for name, p in self.named_parameters():
            if p.dim() < 2:
                continue
            if name.endswith("out.weight") or name.endswith("down.weight"):
                nn.init.zeros_(p) if self.cfg.zero_init else nn.init.normal_(p, std=resid_std)
            else:
                nn.init.normal_(p, std=0.02)

    def make_mask(self, idx):
        """the attention mask forward uses for idx: a BlockMask (flex) or a dense bool tensor / None (sdpa)."""
        if self.cfg.attn_impl == "flex":
            if self.cfg.eos_id is not None:
                return doc_block_mask(idx, self.cfg.eos_id)
            return causal_block_mask(idx.size(1), idx.device)
        if self.cfg.attn_impl != "sdpa":
            raise ValueError(f"attn_impl {self.cfg.attn_impl!r}")
        return doc_causal_mask(idx, self.cfg.eos_id) if self.cfg.eos_id is not None else None

    def forward(self, idx, targets=None, hidden_layer=None, block_mask=None):
        """-> (logits, loss); with hidden_layer=i also the output of block i (for training-only side losses,
        see bottleneck.py). block_mask: from make_mask(idx), built outside torch.compile; None = build it here.
        Adds no weights: the architecture and state_dict are the same either way."""
        B, T = idx.shape
        assert T <= self.cfg.context
        cos, sin = self.rope_cos[:T], self.rope_sin[:T]
        mask = block_mask if block_mask is not None else self.make_mask(idx)
        h = self.tok_emb(idx)
        skips, v1, hidden = [], None, None
        for i, blk in enumerate(self.blocks):
            if i >= self.n_enc and skips:
                h = h + self.skip_weights[i - self.n_enc].to(h.dtype) * skips.pop()
            h, v = blk(h, cos, sin, mask, v1, self.v_lambdas[i - 1] if v1 is not None else None)
            if i == 0 and self.cfg.value_residual:
                v1 = v
            if i < self.n_enc:
                skips.append(h)
            if i == hidden_layer:
                hidden = h
        logits = self.head(self.norm_out(h))
        if self.cfg.logit_softcap:
            c = self.cfg.logit_softcap
            logits = c * torch.tanh(logits.float() / c)
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1), ignore_index=-1)
        if hidden_layer is not None:
            return logits, loss, hidden
        return logits, loss

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, top_k=None, eos_id=None):
        for _ in range(max_new_tokens):
            ctx = idx[:, -self.cfg.context:]
            logits, _ = self(ctx)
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
        return {"embed": n(self.tok_emb), "blocks": n(self.blocks), "per_block": n(self.blocks[0]),
                "head": n(self.head) + n(self.norm_out),
                "scalars": sum(p.numel() for p in (self.skip_weights, self.v_lambdas) if p is not None),
                "total": n(self)}

    def describe(self):
        c, r = self.cfg, self.param_report()
        b = self.blocks[0]
        attn, mlp = sum(p.numel() for p in b.attn.parameters()), sum(p.numel() for p in b.mlp.parameters())
        M = lambda x: f"{x / 1e6:6.2f}M"
        return "\n".join([
            "model",
            f"  vocab {c.vocab_size:,} | context {c.context} | embedding dim {c.dim}",
            f"  layers {c.n_layers} | heads {c.n_heads} (kv {c.n_kv_heads}, head dim {self.head_dim}) | "
            f"mlp hidden {c.mlp_hidden} (SwiGLU) | rope base {c.rope_base:g}",
            f"  U-Net skips {f'{self.n_enc}->{c.n_layers - self.n_enc}' if c.unet_skips else 'off'} | "
            f"value residual {'on' if c.value_residual else 'off'} | zero init {'on' if c.zero_init else 'off'} | "
            f"doc mask {'on (eos ' + str(c.eos_id) + ')' if c.eos_id is not None else 'off'} | "
            f"logit softcap {c.logit_softcap:g} | skip init {c.skip_init:g} | attention {c.attn_impl}",
            "params",
            f"  embedding   {M(r['embed'])}  ({c.vocab_size} x {c.dim})",
            f"  blocks      {M(r['blocks'])}  ({c.n_layers} x {M(r['per_block']).strip()}: "
            f"attn {M(attn).strip()} + mlp {M(mlp).strip()})",
            f"  head        {M(r['head'])}  ({c.dim} x {c.vocab_size}, untied)",
            f"  scalars     {r['scalars']:>7,}  (U-Net skip weights + value-residual lambdas)",
            f"  total       {M(r['total'])}  (non-embedding {M(r['total'] - r['embed'] - r['head']).strip()})",
        ])


if __name__ == "__main__":
    torch.manual_seed(0)
    cfg = Config(attn_impl="sdpa", vocab_size=8192)
    m = Model(cfg)
    print(m.describe())

    idx = torch.randint(0, cfg.vocab_size, (2, 256))
    m.train()
    logits, loss = m(idx[:, :-1], idx[:, 1:])
    loss.backward()
    print("logits", tuple(logits.shape), "loss", round(loss.item(), 3), "(ln V =", round(math.log(cfg.vocab_size), 3), ")")

    m.eval()
    with torch.no_grad():
        a, _ = m(idx)
        idx2 = idx.clone()
        idx2[:, 100] = (idx2[:, 100] + 1) % cfg.vocab_size
        b, _ = m(idx2)
    changed = ((a - b).abs().amax(dim=(0, 2)) > 1e-6).nonzero().flatten()
    print("causal ok:", changed.min().item() == 100)

    out = m.generate(idx[:, :8], max_new_tokens=8, top_k=50)
    print("generate", tuple(out.shape))

    # doc mask: with an EOS at 100, changing a token before it must not touch logits from 100 on
    md = Model(Config(eos_id=1, attn_impl="sdpa", vocab_size=8192)).eval()
    md.load_state_dict(m.state_dict())
    for p in md.parameters():          # zero-init blocks would make this test trivially pass
        if p.dim() >= 2:
            torch.nn.init.normal_(p, std=0.02)
    idx3 = idx.clone()
    idx3[idx3 == 1] = 2
    idx3[:, 100] = 1
    idx4 = idx3.clone()
    idx4[:, 50] = (idx4[:, 50] + 1) % cfg.vocab_size
    idx4[idx4 == 1] = 2
    idx4[:, 100] = 1
    with torch.no_grad():
        a, _ = md(idx3)
        b, _ = md(idx4)
    d = (a - b).abs().amax(dim=(0, 2))
    print("doc mask ok:", bool(d[:50].max() < 1e-6 and d[50:100].min() > 1e-6 and d[100:].max() < 1e-6))

    # flex attention gives the same result as the dense-mask sdpa path, doc mask on and off
    for eos in (1, None):
        mf = Model(Config(eos_id=eos, attn_impl="flex", vocab_size=8192, skip_init=0.5)).eval()
        ms = Model(Config(eos_id=eos, attn_impl="sdpa", vocab_size=8192, skip_init=0.5)).eval()
        for p in mf.parameters():
            if p.dim() >= 2:
                torch.nn.init.normal_(p, std=0.02)
        ms.load_state_dict(mf.state_dict())
        x = idx3[:, :256]
        with torch.no_grad():
            a, _ = mf(x)
            b, _ = ms(x)
        print(f"flex == sdpa (eos {eos}):", torch.allclose(a, b, atol=2e-4), f"(max diff {(a - b).abs().max():.1e})")
    print("skip weights start at", Model(Config()).skip_weights[:3].tolist())
