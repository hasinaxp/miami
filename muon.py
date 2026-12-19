"""
Muon: momentum SGD whose update for each weight matrix is orthogonalised (all singular values pushed
to ~1) by a few Newton-Schulz iterations. For the 2D weights inside the transformer blocks only;
embeddings, the output head and scalars/norms belong with AdamW.
After Keller Jordan's version used in the modded-nanogpt speedruns.
"""
import torch


def orthogonalize(G, steps=5):
    """Newton-Schulz quintic: G (..., m, n) -> approx U V^T of its SVD, in bf16."""
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    tall = G.size(-2) > G.size(-1)
    if tall:
        X = X.mT
    X = X / (X.norm(dim=(-2, -1), keepdim=True) + 1e-7)
    for _ in range(steps):
        A = X @ X.mT
        X = a * X + (b * A + c * A @ A) @ X
    return X.mT if tall else X


class Muon(torch.optim.Optimizer):
    """param groups may set chunks=k: the weight is k matrices stacked along rows (a fused
    [k; v] or [gate; up] projection) and each is orthogonalised on its own."""

    def __init__(self, params, lr=0.02, momentum=0.95, nesterov=True, weight_decay=0.0, ns_steps=5, chunks=1):
        super().__init__(params, dict(lr=lr, momentum=momentum, nesterov=nesterov,
                                      weight_decay=weight_decay, ns_steps=ns_steps, chunks=chunks))

    @torch.no_grad()
    def step(self):
        for g in self.param_groups:
            for p in g["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(p.grad)
                buf = state["momentum_buffer"]
                buf.lerp_(p.grad, 1 - g["momentum"])
                upd = p.grad.lerp(buf, g["momentum"]) if g["nesterov"] else buf
                k = g["chunks"]
                rows, cols = p.size(0) // k, p.size(1)
                upd = orthogonalize(upd.view(k, rows, cols), g["ns_steps"]).view_as(p)
                if g["weight_decay"]:
                    p.mul_(1 - g["lr"] * g["weight_decay"])
                # orthogonal update has RMS ~ 1/sqrt(max dim); this scale keeps tall matrices comparable
                p.add_(upd.to(p.dtype), alpha=-g["lr"] * max(1.0, rows / cols) ** 0.5)
