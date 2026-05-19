#!/usr/bin/env python3
# Copyright 2026 The HuggingFace Team. All rights reserved.

import argparse
import json
import os
from pathlib import Path
from typing import Any, Dict

import torch

REPO_SRC = Path(__file__).resolve().parents[1] / "src"
import sys

if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

try:
    from safetensors.torch import load_file as safe_load_file
    from safetensors.torch import save_file as safe_save_file
except Exception:
    safe_load_file = None
    safe_save_file = None

from diffusers.models.autoencoders import RAEAutoencoder
from diffusers.models.transformers import RAEDDTTransformer2DModel
from diffusers.schedulers import RAEFlowMatchScheduler


TRANSFORMER_PRESETS: Dict[str, Dict[str, Any]] = {
    "ditdh-s": {
        "hidden_size": [384, 2048],
        "depth": [12, 2],
        "num_heads": [6, 16],
        "in_channels": 768,
    },
    "ditdh-xl": {
        "hidden_size": [1152, 2048],
        "depth": [28, 2],
        "num_heads": [16, 16],
        "in_channels": 768,
    },
}


def _load_state_dict(checkpoint_path: str) -> Dict[str, torch.Tensor]:
    if checkpoint_path.endswith(".safetensors"):
        if safe_load_file is None:
            raise ImportError("Install safetensors to load .safetensors checkpoints.")
        state_dict = safe_load_file(checkpoint_path, device="cpu")
    else:
        state_dict = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
        if isinstance(state_dict, dict):
            for key in ("state_dict", "model", "module", "ema"):
                if key in state_dict and isinstance(state_dict[key], dict):
                    state_dict = state_dict[key]
                    break
    return _clean_state_dict(state_dict)


def _clean_state_dict(state_dict: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
    cleaned = {}
    prefixes = ("model.", "module.", "transformer.", "stage_2.")
    for key, value in state_dict.items():
        for prefix in prefixes:
            if key.startswith(prefix):
                key = key[len(prefix) :]
        cleaned[key] = value
    return cleaned


def _save_config(output_dir: Path, config: Dict[str, Any]):
    output_dir.mkdir(parents=True, exist_ok=True)
    with open(output_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2, sort_keys=True)
        f.write("\n")


def _save_weights(output_dir: Path, state_dict: Dict[str, torch.Tensor], safe_serialization: bool):
    output_dir.mkdir(parents=True, exist_ok=True)
    if safe_serialization:
        if safe_save_file is None:
            raise ImportError("Install safetensors or pass --no-safe-serialization.")
        safe_save_file(state_dict, str(output_dir / "diffusion_pytorch_model.safetensors"), metadata={"format": "pt"})
    else:
        torch.save(state_dict, output_dir / "diffusion_pytorch_model.bin")


def _write_model_index(output_dir: Path):
    model_index = {
        "_class_name": "RAEPipeline",
        "_diffusers_version": "0.30.1",
        "autoencoder": ["diffusers", "RAEAutoencoder"],
        "scheduler": ["diffusers", "RAEFlowMatchScheduler"],
        "transformer": ["diffusers", "RAEDDTTransformer2DModel"],
    }
    with open(output_dir / "model_index.json", "w", encoding="utf-8") as f:
        json.dump(model_index, f, indent=2, sort_keys=True)
        f.write("\n")


def parse_args():
    parser = argparse.ArgumentParser(description="Convert original RAE checkpoints to a Diffusers pipeline directory.")
    parser.add_argument("--transformer-checkpoint", required=True, help="Stage-2 DiT-DH checkpoint (.pt/.safetensors).")
    parser.add_argument("--autoencoder-checkpoint", default=None, help="Optional decoder-only or full RAE checkpoint.")
    parser.add_argument("--stats-path", default=None, help="Optional latent stats .pt with mean/var tensors.")
    parser.add_argument("--output", required=True, help="Output Diffusers model directory.")
    parser.add_argument("--model-size", choices=sorted(TRANSFORMER_PRESETS), default="ditdh-xl")
    parser.add_argument("--mode", choices=["ode", "sde"], default="ode")
    parser.add_argument("--time-dist-shift", type=float, default=1.0)
    parser.add_argument("--autoencoder-config", default=None, help="JSON file with RAEAutoencoder config fields.")
    parser.add_argument("--safe-serialization", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--check-load", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    output_dir = Path(args.output)
    transformer_dir = output_dir / "transformer"
    scheduler_dir = output_dir / "scheduler"
    autoencoder_dir = output_dir / "autoencoder"

    transformer_state = _load_state_dict(args.transformer_checkpoint)
    transformer_config = {
        "input_size": 16,
        "patch_size": 1,
        "class_dropout_prob": 0.1,
        "num_classes": 1000,
        "use_qknorm": False,
        "use_swiglu": True,
        "use_rope": True,
        "use_rmsnorm": True,
        "wo_shift": False,
        "use_pos_embed": True,
        **TRANSFORMER_PRESETS[args.model_size],
    }

    if args.check_load:
        model = RAEDDTTransformer2DModel(**transformer_config)
        missing, unexpected = model.load_state_dict(transformer_state, strict=False)
        if missing or unexpected:
            print("Missing keys:", missing)
            print("Unexpected keys:", unexpected)
            raise SystemExit(1)

    _save_config(transformer_dir, {"_class_name": "RAEDDTTransformer2DModel", **transformer_config})
    _save_weights(transformer_dir, transformer_state, args.safe_serialization)

    _save_config(
        scheduler_dir,
        {
            "_class_name": "RAEFlowMatchScheduler",
            "mode": args.mode,
            "path_type": "linear",
            "num_train_timesteps": 1000,
            "time_dist_shift": args.time_dist_shift,
            "sampling_method": "euler",
        },
    )

    if args.autoencoder_config or args.autoencoder_checkpoint:
        if args.autoencoder_config:
            with open(args.autoencoder_config, encoding="utf-8") as f:
                autoencoder_config = json.load(f)
        else:
            autoencoder_config = {
                "encoder_cls": "Dinov2withNorm",
                "encoder_config_path": "facebook/dinov2-with-registers-base",
                "encoder_input_size": 224,
                "encoder_params": {
                    "dinov2_path": "facebook/dinov2-with-registers-base",
                    "normalize": True,
                },
                "decoder_config_path": "facebook/vit-mae-base",
                "decoder_patch_size": 16,
                "noise_tau": 0.0,
                "reshape_to_2d": True,
            }

        if args.stats_path:
            stats = torch.load(args.stats_path, map_location="cpu", weights_only=False)
            autoencoder_config["latent_mean"] = stats["mean"].tolist()
            autoencoder_config["latent_var"] = stats["var"].tolist()

        autoencoder_config = {"_class_name": "RAEAutoencoder", **autoencoder_config}

        if args.autoencoder_checkpoint:
            ae_state = _load_state_dict(args.autoencoder_checkpoint)
            decoder_state = {k.replace("decoder.", "", 1): v for k, v in ae_state.items() if k.startswith("decoder.")}
            if not decoder_state:
                decoder_state = {k: v for k, v in ae_state.items() if not k.startswith("encoder.")}
            _save_weights(autoencoder_dir, decoder_state, args.safe_serialization)
        _save_config(autoencoder_dir, autoencoder_config)

    _write_model_index(output_dir)
    print(f"Saved Diffusers-style RAE pipeline to {output_dir}")


if __name__ == "__main__":
    main()
