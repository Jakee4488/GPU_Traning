"""AdamW, as a tensor-valued generalization of build_a_gpt_from_scratch.ipynb's scalar Adam.

Canonical home for `AdamW`, introduced in 07_optimization.ipynb. Same per-parameter
first/second moment bookkeeping and bias correction as the scalar version, generalized
from Python floats to torch.Tensor state, plus decoupled weight decay (the "W" in
AdamW, Loshchilov & Hutter 2019): weight decay is applied directly to the parameter,
not folded into the gradient before the adaptive step. Reference implementation only --
chapters 08+ use torch.optim.AdamW directly, the same way real practice does.
"""
import torch


class AdamW(torch.optim.Optimizer):
    def __init__(self, params, lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.01):
        defaults = dict(lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure=None):
        loss = closure() if closure is not None else None
        for group in self.param_groups:
            lr = group["lr"]
            beta1, beta2 = group["betas"]
            eps = group["eps"]
            weight_decay = group["weight_decay"]
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["m"] = torch.zeros_like(p)
                    state["v"] = torch.zeros_like(p)
                state["step"] += 1
                t = state["step"]
                m, v = state["m"], state["v"]

                m.mul_(beta1).add_(grad, alpha=1 - beta1)
                v.mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)

                # Decoupled weight decay: shrink the weight directly, independent of the
                # gradient-based adaptive step (not folded into `grad` the way plain L2 is).
                if weight_decay != 0:
                    p.mul_(1 - lr * weight_decay)
                p.addcdiv_(m_hat, v_hat.sqrt().add_(eps), value=-lr)
        return loss
