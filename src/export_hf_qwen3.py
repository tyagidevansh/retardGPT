"""Export retardGPT MLX checkpoint to Hugging Face Qwen3ForCausalLM format for GGUF conversion."""

import argparse
import json
from pathlib import Path
import shutil

import mlx.core as mx
from tokenizers import Tokenizer


def remap_key(key: str) -> str:
    if key == "embed.weight":
        return "model.embed_tokens.weight"
    if key == "norm.weight":
        return "model.norm.weight"
    if key.startswith("layers."):
        parts = key.split(".")
        idx = parts[1]
        rest = ".".join(parts[2:])
        mapping = {
            "attn_norm.weight": f"model.layers.{idx}.input_layernorm.weight",
            "ffn_norm.weight": f"model.layers.{idx}.post_attention_layernorm.weight",
            "attn.wq.weight": f"model.layers.{idx}.self_attn.q_proj.weight",
            "attn.wk.weight": f"model.layers.{idx}.self_attn.k_proj.weight",
            "attn.wv.weight": f"model.layers.{idx}.self_attn.v_proj.weight",
            "attn.wo.weight": f"model.layers.{idx}.self_attn.o_proj.weight",
            "attn.q_norm.weight": f"model.layers.{idx}.self_attn.q_norm.weight",
            "attn.k_norm.weight": f"model.layers.{idx}.self_attn.k_norm.weight",
            "ffn.w_gate.weight": f"model.layers.{idx}.mlp.gate_proj.weight",
            "ffn.w_up.weight": f"model.layers.{idx}.mlp.up_proj.weight",
            "ffn.w_down.weight": f"model.layers.{idx}.mlp.down_proj.weight",
        }
        if rest in mapping:
            return mapping[rest]
    raise ValueError(f"Unmapped tensor key: {key}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", default="runs/sft_chaos")
    parser.add_argument("--weights", default="best.safetensors")
    parser.add_argument("--tokenizer", default="artifacts/tokenizer_24k.json")
    parser.add_argument("--out-dir", default="artifacts/hf_export")
    parser.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16"])
    args = parser.parse_args()

    run_dir = Path(args.run)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    run_cfg = json.loads((run_dir / "config.json").read_text())["model"]
    dim = int(run_cfg["dim"])
    n_heads = int(run_cfg["n_heads"])
    n_kv_heads = int(run_cfg["n_kv_heads"])
    n_layers = int(run_cfg["n_layers"])
    vocab_size = int(run_cfg["vocab_size"])
    max_seq_len = int(run_cfg["max_seq_len"])
    raw_hidden = int(8 * dim / 3)
    hidden_dim = int(run_cfg.get("hidden_dim") or (((raw_hidden + 63) // 64) * 64))
    head_dim = dim // n_heads

    target_dtype = mx.bfloat16 if args.dtype == "bfloat16" else mx.float16
    raw_weights = mx.load(str(run_dir / args.weights))
    remapped = {remap_key(k): v.astype(target_dtype) for k, v in raw_weights.items()}
    mx.eval(remapped)
    mx.save_safetensors(str(out_dir / "model.safetensors"), remapped, metadata={"format": "pt"})
    print(f"Saved {len(remapped)} remapped tensors to {out_dir / 'model.safetensors'}")

    tok = Tokenizer.from_file(args.tokenizer)
    bos_id = tok.token_to_id("<|bos|>")
    eos_id = tok.token_to_id("<|end|>")
    if eos_id is None:
        eos_id = tok.token_to_id("<|eos|>")
    pad_id = tok.token_to_id("<|pad|>")

    hf_config = {
        "architectures": ["Qwen3ForCausalLM"],
        "attention_bias": False,
        "attention_dropout": 0.0,
        "bos_token_id": bos_id,
        "eos_token_id": eos_id,
        "pad_token_id": pad_id,
        "head_dim": head_dim,
        "hidden_act": "silu",
        "hidden_size": dim,
        "initializer_range": 0.02,
        "intermediate_size": hidden_dim,
        "max_position_embeddings": max_seq_len,
        "max_window_layers": n_layers,
        "model_type": "qwen3",
        "num_attention_heads": n_heads,
        "num_hidden_layers": n_layers,
        "num_key_value_heads": n_kv_heads,
        "rms_norm_eps": float(run_cfg.get("norm_eps", 1e-5)),
        "rope_scaling": None,
        "rope_theta": float(run_cfg.get("rope_theta", 10000.0)),
        "sliding_window": None,
        "tie_word_embeddings": bool(run_cfg.get("tie_embeddings", True)),
        "torch_dtype": args.dtype,
        "use_cache": True,
        "use_sliding_window": False,
        "vocab_size": vocab_size,
    }
    (out_dir / "config.json").write_text(json.dumps(hf_config, indent=2))

    # Write tokenizer files expected by convert_hf_to_gguf.py.
    shutil.copy(args.tokenizer, out_dir / "tokenizer.json")
    added_tokens_decoder = {}
    for tid, tok_str in sorted((v, k) for k, v in tok.get_vocab().items() if k.startswith("<|") and k.endswith("|>")):
        added_tokens_decoder[str(tid)] = {
            "content": tok_str,
            "lstrip": False,
            "normalized": False,
            "rstrip": False,
            "single_word": False,
            "special": True,
        }
    tokenizer_config = {
        "added_tokens_decoder": added_tokens_decoder,
        "bos_token": "<|bos|>",
        "eos_token": "<|end|>",
        "pad_token": "<|pad|>",
        "model_max_length": max_seq_len,
        "tokenizer_class": "PreTrainedTokenizerFast",
        "chat_template": (
            "{% for message in messages %}"
            "{% if message['role'] == 'user' %}<|user|>\n{{ message['content'] }}\n"
            "{% elif message['role'] == 'assistant' %}<|assistant|>\n{{ message['content'] }}<|end|>\n"
            "{% endif %}{% endfor %}"
            "{% if add_generation_prompt %}<|assistant|>\n{% endif %}"
        ),
    }
    (out_dir / "tokenizer_config.json").write_text(json.dumps(tokenizer_config, indent=2))

    gen_cfg = {
        "bos_token_id": bos_id,
        "eos_token_id": [i for i in (eos_id, tok.token_to_id("<|eos|>")) if i is not None],
        "pad_token_id": pad_id,
    }
    (out_dir / "generation_config.json").write_text(json.dumps(gen_cfg, indent=2))
    print(f"Export complete at {out_dir}")


if __name__ == "__main__":
    main()
