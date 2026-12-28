"""Modern decoder transformer written in MLX."""

from dataclasses import asdict, dataclass
import math
from typing import Optional

import mlx.core as mx
import mlx.nn as nn


@dataclass
class ModelConfig:
    vocab_size: int = 16384
    dim: int = 768
    n_layers: int = 12
    n_heads: int = 12
    n_kv_heads: int = 4
    hidden_dim: Optional[int] = None
    max_seq_len: int = 1024
    norm_eps: float = 1e-5
    rope_theta: float = 10000.0
    tie_embeddings: bool = True
    qk_norm: bool = True
    dropout: float = 0.0

    def resolved_hidden_dim(self) -> int:
        if self.hidden_dim is not None:
            return self.hidden_dim
        raw = int(8 * self.dim / 3)
        return ((raw + 63) // 64) * 64

    def to_dict(self) -> dict:
        return asdict(self)


class Attention(nn.Module):
    """Grouped query attention with rotary embeddings and optional QK normalization."""

    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_heads = cfg.n_heads
        self.n_kv_heads = cfg.n_kv_heads
        self.head_dim = cfg.dim // cfg.n_heads
        self.scale = self.head_dim ** -0.5

        if cfg.dim % cfg.n_heads != 0:
            raise ValueError("dim must be divisible by n_heads")
        if cfg.n_heads % cfg.n_kv_heads != 0:
            raise ValueError("n_heads must be divisible by n_kv_heads")

        self.wq = nn.Linear(cfg.dim, cfg.n_heads * self.head_dim, bias=False)
        self.wk = nn.Linear(cfg.dim, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wv = nn.Linear(cfg.dim, cfg.n_kv_heads * self.head_dim, bias=False)
        self.wo = nn.Linear(cfg.n_heads * self.head_dim, cfg.dim, bias=False)

        self.rope = nn.RoPE(self.head_dim, traditional=False, base=cfg.rope_theta)
        self.qk_norm = cfg.qk_norm
        if self.qk_norm:
            self.q_norm = nn.RMSNorm(self.head_dim, eps=cfg.norm_eps)
            self.k_norm = nn.RMSNorm(self.head_dim, eps=cfg.norm_eps)

    def __call__(
        self,
        x: mx.array,
        cache: Optional[tuple[mx.array, mx.array]] = None,
    ) -> tuple[mx.array, tuple[mx.array, mx.array]]:
        bsz, seq_len, _ = x.shape

        q = self.wq(x).reshape(bsz, seq_len, self.n_heads, self.head_dim)
        k = self.wk(x).reshape(bsz, seq_len, self.n_kv_heads, self.head_dim)
        v = self.wv(x).reshape(bsz, seq_len, self.n_kv_heads, self.head_dim)

        if self.qk_norm:
            q = self.q_norm(q)
            k = self.k_norm(k)

        q = q.transpose(0, 2, 1, 3)
        k = k.transpose(0, 2, 1, 3)
        v = v.transpose(0, 2, 1, 3)

        offset = cache[0].shape[2] if cache is not None else 0
        q = self.rope(q, offset=offset)
        k = self.rope(k, offset=offset)

        if cache is not None:
            k = mx.concatenate([cache[0], k], axis=2)
            v = mx.concatenate([cache[1], v], axis=2)

        mask = "causal" if seq_len > 1 else None
        out = mx.fast.scaled_dot_product_attention(
            q,
            k,
            v,
            scale=self.scale,
            mask=mask,
        )
        out = out.transpose(0, 2, 1, 3).reshape(bsz, seq_len, -1)
        return self.wo(out), (k, v)


class SwiGLU(nn.Module):
    """Gated feed forward block using SiLU activation."""

    def __init__(self, dim: int, hidden_dim: int):
        super().__init__()
        self.w_gate = nn.Linear(dim, hidden_dim, bias=False)
        self.w_up = nn.Linear(dim, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, dim, bias=False)

    def __call__(self, x: mx.array) -> mx.array:
        return self.w_down(nn.silu(self.w_gate(x)) * self.w_up(x))


class TransformerBlock(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.attn_norm = nn.RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.attn = Attention(cfg)
        self.ffn_norm = nn.RMSNorm(cfg.dim, eps=cfg.norm_eps)
        self.ffn = SwiGLU(cfg.dim, cfg.resolved_hidden_dim())

    def __call__(
        self,
        x: mx.array,
        cache: Optional[tuple[mx.array, mx.array]] = None,
    ) -> tuple[mx.array, tuple[mx.array, mx.array]]:
        attn_out, new_cache = self.attn(self.attn_norm(x), cache=cache)
        x = x + attn_out
        x = x + self.ffn(self.ffn_norm(x))
        return x, new_cache


class RetardGPT(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed = nn.Embedding(cfg.vocab_size, cfg.dim)
        self.layers = [TransformerBlock(cfg) for _ in range(cfg.n_layers)]
        self.norm = nn.RMSNorm(cfg.dim, eps=cfg.norm_eps)
        if not cfg.tie_embeddings:
            self.lm_head = nn.Linear(cfg.dim, cfg.vocab_size, bias=False)
        self._init_weights()

    def _init_weights(self) -> None:
        std = 0.02
        residual_std = std / math.sqrt(2 * self.cfg.n_layers)
        self.embed.weight = mx.random.normal(self.embed.weight.shape) * std
        for layer in self.layers:
            for proj in (layer.attn.wq, layer.attn.wk, layer.attn.wv, layer.ffn.w_gate, layer.ffn.w_up):
                proj.weight = mx.random.normal(proj.weight.shape) * std
            for proj in (layer.attn.wo, layer.ffn.w_down):
                proj.weight = mx.random.normal(proj.weight.shape) * residual_std
        if not self.cfg.tie_embeddings:
            self.lm_head.weight = mx.random.normal(self.lm_head.weight.shape) * std

    def forward_hidden(
        self,
        tokens: mx.array,
        caches: Optional[list[Optional[tuple[mx.array, mx.array]]]] = None,
    ) -> tuple[mx.array, list[tuple[mx.array, mx.array]]]:
        x = self.embed(tokens)
        new_caches: list[tuple[mx.array, mx.array]] = []
        for idx, layer in enumerate(self.layers):
            layer_cache = caches[idx] if caches is not None else None
            x, c = layer(x, cache=layer_cache)
            new_caches.append(c)
        return self.norm(x), new_caches

    def logits_from_hidden(self, h: mx.array) -> mx.array:
        if self.cfg.tie_embeddings:
            return h @ self.embed.weight.T
        return self.lm_head(h)

    def __call__(self, tokens: mx.array) -> mx.array:
        h, _ = self.forward_hidden(tokens)
        return self.logits_from_hidden(h)

    def step(
        self,
        tokens: mx.array,
        caches: Optional[list[Optional[tuple[mx.array, mx.array]]]] = None,
    ) -> tuple[mx.array, list[tuple[mx.array, mx.array]]]:
        h, new_caches = self.forward_hidden(tokens, caches=caches)
        return self.logits_from_hidden(h), new_caches


def count_parameters(model: nn.Module) -> int:
    total = 0
    seen: set[int] = set()

    def walk(tree):
        nonlocal total
        if isinstance(tree, dict):
            for v in tree.values():
                walk(v)
        elif isinstance(tree, (list, tuple)):
            for v in tree:
                walk(v)
        elif isinstance(tree, mx.array):
            if id(tree) not in seen:
                seen.add(id(tree))
                total += tree.size

    walk(model.parameters())
    return total


def sample_next_token(
    logits: mx.array,
    temperature: float = 0.9,
    top_p: float = 0.92,
    top_k: int = 50,
    repetition_penalty: float = 1.08,
    seen_tokens: Optional[list[int]] = None,
) -> int:
    """Sample one token id from a 1D logits vector."""
    logits_f = logits.astype(mx.float32)

    if seen_tokens and repetition_penalty > 1.0:
        unique_ids = mx.array(sorted(set(seen_tokens[-256:])), dtype=mx.int32)
        vals = logits_f[unique_ids]
        adjusted = mx.where(vals > 0, vals / repetition_penalty, vals * repetition_penalty)
        logits_f[unique_ids] = adjusted

    if temperature <= 0:
        return int(mx.argmax(logits_f).item())

    logits_f = logits_f / temperature

    if top_k > 0 and top_k < logits_f.shape[-1]:
        top_vals = mx.topk(logits_f, k=top_k)
        kth = top_vals[-1]
        logits_f = mx.where(logits_f < kth, -1e9, logits_f)

    if 0.0 < top_p < 1.0:
        sorted_indices = mx.argsort(-logits_f)
        sorted_logits = logits_f[sorted_indices]
        probs = mx.softmax(sorted_logits, axis=-1)
        cum_probs = mx.cumsum(probs, axis=-1)
        to_remove = cum_probs - probs > top_p
        sorted_logits = mx.where(to_remove, -1e9, sorted_logits)
        logits_f = mx.full(logits_f.shape, -1e9, dtype=mx.float32)
        logits_f[sorted_indices] = sorted_logits

    token = mx.random.categorical(logits_f)
    return int(token.item())


def generate(
    model: RetardGPT,
    prompt_tokens: list[int],
    max_new_tokens: int = 160,
    temperature: float = 0.9,
    top_p: float = 0.92,
    top_k: int = 50,
    repetition_penalty: float = 1.08,
    stop_token_ids: Optional[set[int]] = None,
):
    """Yield generated token ids using a KV cache."""
    if not prompt_tokens:
        prompt_tokens = [0]

    max_len = model.cfg.max_seq_len
    tokens = list(prompt_tokens[-max_len:])
    x = mx.array([tokens], dtype=mx.int32)
    logits, caches = model.step(x, caches=None)
    mx.eval(logits, caches)

    next_logits = logits[0, -1]
    generated: list[int] = []

    for _ in range(max_new_tokens):
        if len(tokens) >= max_len:
            tokens = tokens[-(max_len // 2) :]
            x = mx.array([tokens], dtype=mx.int32)
            logits, caches = model.step(x, caches=None)
            mx.eval(logits, caches)
            next_logits = logits[0, -1]

        tok = sample_next_token(
            next_logits,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            repetition_penalty=repetition_penalty,
            seen_tokens=tokens,
        )
        if stop_token_ids and tok in stop_token_ids:
            break

        generated.append(tok)
        tokens.append(tok)
        yield tok

        x = mx.array([[tok]], dtype=mx.int32)
        logits, caches = model.step(x, caches=caches)
        mx.eval(logits, caches)
        next_logits = logits[0, -1]
