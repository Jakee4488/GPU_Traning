"""A real GPT-2-style transformer in torch.nn.Module.

Canonical home for `GPT`, introduced in 05_transformer.ipynb. Configurable norm
(LayerNorm/RMSNorm) and activation (GELU/ReLU) so that notebook can run a direct
ablation against build_a_gpt_from_scratch.ipynb's simplified RMSNorm+ReLU choices.
Chapters 06+ import this class directly rather than redefining it.
"""
import math
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F


@dataclass
class GPTConfig:
    vocab_size: int
    block_size: int
    n_layer: int = 2
    n_embd: int = 64
    n_head: int = 4
    norm_type: str = "layernorm"   # "layernorm" or "rmsnorm"
    activation: str = "gelu"       # "gelu" (tanh-approx, matches GPT-2) or "relu"
    dropout: float = 0.0


class RMSNorm(nn.Module):
    """Root-mean-square normalization: rescale by 1/rms(x), no mean-subtraction, no bias.
    The simplification build_a_gpt_from_scratch.ipynb uses in place of LayerNorm."""

    def __init__(self, n_embd, eps=1e-5):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(n_embd))
        self.eps = eps

    def forward(self, x):
        ms = x.pow(2).mean(dim=-1, keepdim=True)
        return x * torch.rsqrt(ms + self.eps) * self.weight


def make_norm(norm_type, n_embd):
    if norm_type == "layernorm":
        return nn.LayerNorm(n_embd)
    if norm_type == "rmsnorm":
        return RMSNorm(n_embd)
    raise ValueError(f"unknown norm_type {norm_type!r}")


def make_activation(activation):
    if activation == "gelu":
        return nn.GELU(approximate="tanh")  # the tanh approximation GPT-2 itself uses
    if activation == "relu":
        return nn.ReLU()
    raise ValueError(f"unknown activation {activation!r}")


class CausalSelfAttention(nn.Module):
    """Multi-head causal self-attention over a whole (batch, seq) tensor at once, using an
    additive mask instead of the token-by-token KV-cache loop chapters 01-04 used in pure
    Python. Same math (scaled dot-product attention), different execution mode: this is how
    a GPT is *trained* (the whole sequence, in parallel, under a causal mask); generating one
    token at a time with an explicit KV cache (Chapter 12) is how a GPT is *served*."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        assert config.n_embd % config.n_head == 0
        self.n_head = config.n_head
        self.head_dim = config.n_embd // config.n_head
        self.qkv = nn.Linear(config.n_embd, 3 * config.n_embd)
        self.proj = nn.Linear(config.n_embd, config.n_embd)
        self.dropout = config.dropout
        mask = torch.tril(torch.ones(config.block_size, config.block_size)).view(
            1, 1, config.block_size, config.block_size
        )
        self.register_buffer("causal_mask", mask, persistent=False)

    def forward(self, x, past_kv=None, use_cache=False):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)  # (B, nh, T, hd)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)

        # KV cache (Chapter 12): concatenate this call's new keys/values onto whatever was
        # already cached from earlier calls, so a 1-new-token step only computes q/k/v for
        # that one token instead of recomputing them for the whole prefix.
        if past_kv is not None:
            past_k, past_v = past_kv
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)
        present_kv = (k, v) if use_cache else None

        T_past = k.size(2) - T  # number of cached positions before this call's new tokens
        att = (q @ k.transpose(-2, -1)) / math.sqrt(self.head_dim)  # (B, nh, T, T_past+T)
        mask = self.causal_mask[:, :, T_past:T_past + T, : T_past + T]
        att = att.masked_fill(mask == 0, float("-inf"))
        att = F.softmax(att, dim=-1)
        if self.training and self.dropout > 0:
            att = F.dropout(att, p=self.dropout)
        out = att @ v  # (B, nh, T, hd)
        out = out.transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(out), present_kv


class MLP(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.fc1 = nn.Linear(config.n_embd, 4 * config.n_embd)
        self.act = make_activation(config.activation)
        self.fc2 = nn.Linear(4 * config.n_embd, config.n_embd)

    def forward(self, x):
        return self.fc2(self.act(self.fc1(x)))


class Block(nn.Module):
    """Pre-norm transformer block: normalize, mix (attention or MLP), add back onto the
    *un-normalized* residual stream."""

    def __init__(self, config: GPTConfig):
        super().__init__()
        self.ln1 = make_norm(config.norm_type, config.n_embd)
        self.attn = CausalSelfAttention(config)
        self.ln2 = make_norm(config.norm_type, config.n_embd)
        self.mlp = MLP(config)

    def forward(self, x, past_kv=None, use_cache=False):
        attn_out, present_kv = self.attn(self.ln1(x), past_kv=past_kv, use_cache=use_cache)
        x = x + attn_out
        x = x + self.mlp(self.ln2(x))
        return x, present_kv


class GPT(nn.Module):
    def __init__(self, config: GPTConfig):
        super().__init__()
        self.config = config
        self.wte = nn.Embedding(config.vocab_size, config.n_embd)
        self.wpe = nn.Embedding(config.block_size, config.n_embd)
        self.blocks = nn.ModuleList([Block(config) for _ in range(config.n_layer)])
        self.ln_f = make_norm(config.norm_type, config.n_embd)
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

    def forward(self, idx, targets=None, past_kv=None, use_cache=False):
        B, T = idx.shape
        # `past_kv` (Chapter 12): a list of that layer's cached (key, value) so far, one entry
        # per block, or None on a fresh (uncached) forward pass. Positions continue from where
        # the cache left off, so the positional embedding for a newly-appended token is correct.
        past_len = past_kv[0][0].size(2) if past_kv is not None else 0
        assert past_len + T <= self.config.block_size, (
            f"sequence length {past_len + T} exceeds block_size {self.config.block_size}"
        )
        pos = torch.arange(past_len, past_len + T, device=idx.device)
        x = self.wte(idx) + self.wpe(pos)

        present_kvs = [] if use_cache else None
        for i, block in enumerate(self.blocks):
            layer_past = past_kv[i] if past_kv is not None else None
            x, present = block(x, past_kv=layer_past, use_cache=use_cache)
            if use_cache:
                present_kvs.append(present)
        x = self.ln_f(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)), targets.view(-1), ignore_index=-100
            )
        if use_cache:
            return logits, loss, present_kvs
        return logits, loss

    def num_params(self):
        return sum(p.numel() for p in self.parameters())

    @torch.no_grad()
    def generate(self, idx, max_new_tokens, temperature=1.0, stop_token=None):
        self.eval()
        for _ in range(max_new_tokens):
            idx_cond = idx[:, -self.config.block_size:]
            logits, _ = self(idx_cond)
            logits = logits[:, -1, :] / temperature
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
            if stop_token is not None and (next_id == stop_token).all():
                break
        return idx

    @torch.no_grad()
    def generate_cached(self, idx, max_new_tokens, temperature=1.0, stop_token=None):
        """Same sampling loop as `generate`, but with an explicit KV cache (Chapter 12): the
        prompt is a single "prefill" forward pass, then every subsequent step forwards only
        the one new token, reusing cached keys/values for everything before it -- instead of
        `generate`'s recomputation of the whole growing sequence at every step."""
        self.eval()
        logits, _, past_kv = self(idx, use_cache=True)
        logits = logits[:, -1, :] / temperature
        probs = F.softmax(logits, dim=-1)
        next_id = torch.multinomial(probs, num_samples=1)
        idx = torch.cat([idx, next_id], dim=1)

        for _ in range(max_new_tokens - 1):
            if stop_token is not None and (next_id == stop_token).all():
                break
            logits, _, past_kv = self(next_id, use_cache=True, past_kv=past_kv)
            logits = logits[:, -1, :] / temperature
            probs = F.softmax(logits, dim=-1)
            next_id = torch.multinomial(probs, num_samples=1)
            idx = torch.cat([idx, next_id], dim=1)
        return idx
