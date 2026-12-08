from contextlib import contextmanager
from contextvars import ContextVar
from functools import partial
import math
import os
from pathlib import Path

import torch
import torch.nn.functional as F

from ...core.distributed import current_sequence_parallel_state, parallel_context
from ...core.loader.file import load_state_dict
from ...core.vram.safetensors_io import read_safetensors_header
from ..state_dict_converters.minimax_h3_dit import minimax_h3_diffusers_parameter_name
from .general import GeneralLoRALoader


# Diffusers projections in each native projection's output order. The last block
# only contributes reference keys and values to the target tokens' attention.
_CODECOPSD_PROJECTIONS = {
    "attn.qkv_proj": ("attn.to_q", "attn.to_k", "attn.to_v"),
    "attn.out_proj": ("attn.to_out.0",),
    "mlp.fc1": ("ff.net.0.proj",),
    "mlp.fc2": ("ff.net.2",),
}


def _codecopsd_keys(num_blocks):
    return {
        f"transformer_blocks.{index}.{name}.lora_{side}.weight"
        for index in range(num_blocks)
        for names in _CODECOPSD_PROJECTIONS.values() for name in names
        if index < num_blocks - 1 or name in ("attn.to_k", "attn.to_v")
        for side in ("A", "B")
    }


_CODECOPSD_RELEASE_KEYS = _codecopsd_keys(50)


class _CodecOPSDPair(torch.nn.Module):
    def __init__(self, down, up, scale):
        super().__init__()
        self.register_buffer("down", down.detach(), persistent=False)
        self.register_buffer("up", up.detach(), persistent=False)
        self.scale = scale

    def forward(self, rows):
        return F.linear(F.linear(rows.to(self.down.dtype), self.down), self.up) * self.scale


class MiniMaxH3CodecOPSDAdapter(torch.nn.Module):
    """A removable condition-row LoRA. The pipeline onloads it for the denoising stage."""

    def __init__(self, module, weights, alpha, dtype, device, vlm_drop, vram_management_enabled):
        super().__init__()
        if set(weights) != _codecopsd_keys(len(module.blocks)):
            raise ValueError("CodecOPSD Ref2VA requires paired Q/K/V, output and feed-forward factors in every block, and only K/V in the last.")
        self.vlm_drop = vlm_drop
        self.vram_management_enabled = vram_management_enabled or getattr(module, "vram_management_enabled", False)
        self.register_buffer("_execution_device", torch.empty(0, device=device), persistent=False)
        storage = "cpu" if self.vram_management_enabled else device
        self.factors = torch.nn.ModuleList()
        self._rows = ContextVar("minimax_h3_codecopsd_rows", default=None)
        self._handles = []
        hooks = []
        for index, block in enumerate(module.blocks):
            for target, names in _CODECOPSD_PROJECTIONS.items():
                projection = block.get_submodule(target)
                pairs = torch.nn.ModuleList()
                for name in names:
                    prefix = f"transformer_blocks.{index}.{name}"
                    down = weights.get(prefix + ".lora_A.weight")
                    if down is None:
                        pairs.append(None)
                        continue
                    up = weights[prefix + ".lora_B.weight"]
                    out_features = projection.out_features // len(names)
                    if (down.ndim != 2 or down.shape[0] == 0 or down.shape[1] != projection.in_features
                            or up.shape != (out_features, down.shape[0])):
                        raise ValueError(f"CodecOPSD factors do not match {prefix}: {down.shape}, {up.shape}.")
                    down, up = down.to(device=storage, dtype=dtype), up.to(device=storage, dtype=dtype)
                    if target == "mlp.fc1":
                        value, gate = up.chunk(2, dim=0)
                        up = torch.cat((gate, value))
                    pairs.append(_CodecOPSDPair(down, up, alpha / down.shape[0]))
                if all(pair is None for pair in pairs):
                    continue
                self.factors.append(pairs)
                head_dim = block.attn.head_dim if len(names) == 3 else None
                hook = partial(self._add_residual, pairs=pairs, head_dim=head_dim)
                hooks.append((projection, hook))
        try:
            for projection, hook in hooks:
                self._handles.append(projection.register_forward_hook(hook))
        except BaseException:
            self.remove()
            raise

    def offload(self):
        self.factors.cpu()

    def onload(self):
        self.factors.to(self._execution_device.device)

    def remove(self):
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self.factors = torch.nn.ModuleList()

    @contextmanager
    def reference_rows(self, positions):
        # The denoiser can call these same projections outside a reference branch.
        token = self._rows.set((positions, {}))
        try:
            yield
        finally:
            self._rows.reset(token)

    def _add_residual(self, projection, args, output, *, pairs, head_dim):
        scope = self._rows.get()
        if scope is None:
            return
        positions, shards = scope
        rows = args[0]
        if current_sequence_parallel_state() is not None:
            rank, length = parallel_context.get_sequence_rank(), rows.shape[0]
            key = (rank, length)
            if key not in shards:
                local = positions - rank * length
                shards[key] = local[(local >= 0) & (local < length)]
            positions = shards[key]
        if positions.numel() == 0:
            return
        rows = rows.index_select(0, positions)
        if head_dim is None:
            delta = pairs[0](rows)
        else:
            shape = (len(rows), projection.out_features // (3 * head_dim), head_dim)
            values = [pair(rows).reshape(shape) if pair is not None else rows.new_zeros(shape) for pair in pairs]
            delta = torch.stack(values, dim=2).flatten(1)
        return output.index_add_(0, positions, delta.to(output.dtype))


class MiniMaxH3LoRALoader(GeneralLoRALoader):
    def __init__(self, device="cpu", torch_dtype=torch.float32):
        super().__init__(device=device, torch_dtype=torch_dtype)

    @staticmethod
    def load_codecopsd(module, lora_config, state_dict, alpha, torch_dtype, device, *, vram_management_enabled=False):
        """Dispatch tagged CodecOPSD files before the conventional pi-H3 LoRA converter."""
        if state_dict is not None and "transformer_blocks.0.attn.to_k.lora_A.weight" not in state_dict:
            # Ordinary hot loads may specify an unrelated path alongside their weights.
            return None
        image_file = "codecopsd_minimax_h3_image.safetensors"
        if getattr(lora_config, "model_id", None) == "HikariDawn/CodecOPSD-H3-Image" or getattr(lora_config, "origin_file_pattern", None) == image_file:
            raise ValueError("The CodecOPSD H3-Image checkpoint cannot be loaded as a Ref2VA adapter.")
        path = lora_config
        if hasattr(lora_config, "download_if_necessary"):
            path = lora_config.path
            if path is None and (state_dict is None or state_dict.keys() == _CODECOPSD_RELEASE_KEYS):
                lora_config.download_if_necessary()
                path = lora_config.path
        files = path if isinstance(path, list) else [path]
        if any(isinstance(file, (str, os.PathLike)) and Path(file).name == image_file for file in files):
            raise ValueError("The CodecOPSD H3-Image checkpoint cannot be loaded as a Ref2VA adapter.")

        metadata, file_keys = {}, set()
        if files and all(isinstance(file, (str, os.PathLike)) and os.fspath(file).endswith(".safetensors") for file in files):
            files = [os.fspath(file) for file in files]
            for file in files:
                if state_dict is not None and not os.path.isfile(file):
                    continue
                entries, header, _ = read_safetensors_header(file)
                file_keys.update(entries)
                metadata.update(header or {})
        if metadata.get("gazer") != "codec":
            if (state_dict.keys() if state_dict is not None else file_keys) == _CODECOPSD_RELEASE_KEYS:
                raise ValueError("These tensors match CodecOPSD Ref2VA. Pass its original .safetensors file with gazer, lora_alpha and VLM metadata to load a condition-row adapter.")
            return None

        from ...models.minimax_h3_dit import MiniMaxH3DiT

        if type(module) is not MiniMaxH3DiT or metadata.get("model", "ref2va") != "ref2va":
            raise ValueError("CodecOPSD Ref2VA requires the native full-size MiniMax H3 DiT and a Ref2VA checkpoint.")
        if getattr(module, "_minimax_h3_partition", None) == "fl2va":
            raise ValueError("CodecOPSD requires Ref2VA DiT weights; the supplied MiniMax H3 DiT is FL2VA.")
        vlm_drop = metadata.get("vlm_drop", "false").lower()
        if vlm_drop not in ("true", "false") or (vlm_drop == "true" and float(metadata.get("vlm_picture_threshold_scale", 0.25)) != 0.25):
            raise ValueError("Unsupported CodecOPSD Ref2VA VLM pruning configuration.")
        if "lora_alpha" not in metadata:
            raise ValueError("CodecOPSD checkpoint metadata is missing lora_alpha.")
        scale = float(metadata["lora_alpha"]) * alpha
        if not math.isfinite(scale):
            raise ValueError("CodecOPSD requires a finite lora_alpha and adapter multiplier.")
        if state_dict is None:
            state_dict = load_state_dict(files, torch_dtype=torch_dtype, device="cpu")
        return MiniMaxH3CodecOPSDAdapter(module, state_dict, scale, torch_dtype, device, vlm_drop == "true", vram_management_enabled)

    @staticmethod
    def is_lightx2v_format(state_dict):
        for key in state_dict:
            if key.startswith("transformer_blocks.") and ".attn.to_q.lora_A.default.weight" in key:
                return True
        return False

    @staticmethod
    def is_vdn_adapter(state_dict):
        for key in state_dict:
            if key.startswith("transformer_blocks.") and ".attn.orig.to_q.lora_A." in key:
                return True
        return False

    @staticmethod
    def is_pi_h3_adapter(state_dict):
        suffixes = (".attn.to_out.0.lora_A.weight", ".ff.net.0.proj.lora_A.weight", ".ff.net.2.lora_A.weight")
        return any(key.startswith("transformer_blocks.") and key.endswith(suffixes) for key in state_dict)

    def convert_state_dict(self, state_dict, suffix=".weight"):
        if self.is_lightx2v_format(state_dict):
            state_dict = MiniMaxH3LoRAConverter.align_to_diffsynth_format(state_dict)
        elif self.is_vdn_adapter(state_dict):
            state_dict = MiniMaxH3LoRAConverter.align_vdn_to_diffsynth_format(state_dict)
        elif self.is_pi_h3_adapter(state_dict):
            state_dict = MiniMaxH3LoRAConverter.align_pi_h3_to_diffsynth_format(state_dict)
        return super().convert_state_dict(state_dict, suffix=suffix)


class MiniMaxH3LoRAConverter:

    @staticmethod
    def _source_prefix(target_prefix):
        if target_prefix.startswith("transformer_blocks."):
            return target_prefix.replace("transformer_blocks.", "blocks.", 1)
        if target_prefix.startswith("token_refiner.refiner_blocks."):
            return target_prefix.replace("token_refiner.refiner_blocks.", "token_refiner.blocks.", 1)
        return target_prefix

    @staticmethod
    def _pair(state_dict, prefix):
        return (
            state_dict[f"{prefix}.lora_A.default.weight"],
            state_dict[f"{prefix}.lora_B.default.weight"],
        )

    @classmethod
    def align_to_diffsynth_format(cls, state_dict):
        converted = {}
        prefixes = {
            key.removesuffix(".lora_A.default.weight")
            for key in state_dict
            if key.endswith(".lora_A.default.weight")
        }

        attention_prefixes = sorted(
            prefix.removesuffix(".to_q")
            for prefix in prefixes
            if prefix.endswith(".attn.to_q")
        )
        consumed = set()
        for prefix in attention_prefixes:
            pairs = [cls._pair(state_dict, f"{prefix}.to_{name}") for name in "qkv"]
            ranks = {a.shape[0] for a, _ in pairs}
            rank = ranks.pop()
            out_features_set = {b.shape[0] for _, b in pairs}
            out_features = out_features_set.pop()

            a_fused = torch.cat([a for a, _ in pairs], dim=0)
            b_fused = torch.zeros(
                out_features * 3,
                rank * 3,
                dtype=pairs[0][1].dtype,
                device=pairs[0][1].device,
            )
            heads = out_features // 128
            for modality, (_, b) in enumerate(pairs):
                rows = (
                    torch.arange(out_features, device=b.device).reshape(heads, 128)
                    + modality * 128
                    + torch.arange(heads, device=b.device)[:, None] * 256
                ).reshape(-1)
                b_fused[rows, modality * rank : (modality + 1) * rank] = b

            target = cls._source_prefix(prefix) + ".qkv_proj"
            converted[target + ".lora_A.default.weight"] = a_fused
            converted[target + ".lora_B.default.weight"] = b_fused
            consumed.update(f"{prefix}.to_{name}" for name in "qkv")

        for prefix in sorted(prefixes - consumed):
            a, b = cls._pair(state_dict, prefix)
            target = cls._source_prefix(prefix)
            if target.endswith(".attn.to_out.0"):
                target = target.removesuffix(".to_out.0") + ".out_proj"
            elif target.endswith(".ff.net.0.proj"):
                target = target.removesuffix(".ff.net.0.proj") + ".mlp.fc1"
                up, gate = b.chunk(2, dim=0)
                b = torch.cat([gate, up], dim=0)
            elif target.endswith(".ff.net.2"):
                target = target.removesuffix(".ff.net.2") + ".mlp.fc2"
            else:
                raise ValueError(f"Unsupported LoRA target: {prefix}")
            converted[target + ".lora_A.default.weight"] = a
            converted[target + ".lora_B.default.weight"] = b
        return converted

    @staticmethod
    def _detect_vdn_adapter_name(state_dict):
        for key in state_dict:
            if ".lora_A." in key:
                return key.split(".lora_A.")[1].split(".")[0]
        return "default"

    @classmethod
    def _vdn_pair(cls, state_dict, prefix, adapter_name):
        return (
            state_dict[f"{prefix}.lora_A.{adapter_name}.weight"],
            state_dict[f"{prefix}.lora_B.{adapter_name}.weight"],
        )

    @classmethod
    def align_vdn_to_diffsynth_format(cls, state_dict, adapter_name=None):
        if adapter_name is None:
            adapter_name = cls._detect_vdn_adapter_name(state_dict)

        def base_prefix(prefix):
            return prefix.replace(".attn.orig.", ".attn.")

        a_suffix = f".lora_A.{adapter_name}.weight"
        found = {key.removesuffix(a_suffix) for key in state_dict if key.endswith(a_suffix)}
        base_to_found = {base_prefix(p): p for p in found}

        attention_prefixes = sorted(
            bp.removesuffix(".to_q")
            for bp in base_to_found
            if bp.endswith(".attn.to_q")
        )
        consumed = set()
        converted = {}
        for prefix in attention_prefixes:
            src_root = base_to_found[prefix + ".to_q"].removesuffix(".to_q")
            pairs = [cls._vdn_pair(state_dict, f"{src_root}.to_{name}", adapter_name) for name in "qkv"]
            ranks = {a.shape[0] for a, _ in pairs}
            rank = ranks.pop()
            out_features_set = {b.shape[0] for _, b in pairs}
            out_features = out_features_set.pop()

            a_fused = torch.cat([a for a, _ in pairs], dim=0)
            b_fused = torch.zeros(
                out_features * 3,
                rank * 3,
                dtype=pairs[0][1].dtype,
                device=pairs[0][1].device,
            )
            heads = out_features // 128
            for modality, (_, b) in enumerate(pairs):
                rows = (
                    torch.arange(out_features, device=b.device).reshape(heads, 128)
                    + modality * 128
                    + torch.arange(heads, device=b.device)[:, None] * 256
                ).reshape(-1)
                b_fused[rows, modality * rank : (modality + 1) * rank] = b

            target = cls._source_prefix(prefix) + ".qkv_proj"
            converted[target + ".lora_A.default.weight"] = a_fused
            converted[target + ".lora_B.default.weight"] = b_fused
            consumed.update(f"{src_root}.to_{name}" for name in "qkv")

        for src in sorted(found - consumed):
            a, b = cls._vdn_pair(state_dict, src, adapter_name)
            target = cls._source_prefix(base_prefix(src))
            if target.endswith(".attn.to_out.0"):
                target = target.removesuffix(".to_out.0") + ".out_proj"
            elif target.endswith(".ff.net.0.proj"):
                target = target.removesuffix(".ff.net.0.proj") + ".mlp.fc1"
                up, gate = b.chunk(2, dim=0)
                b = torch.cat([gate, up], dim=0)
            elif target.endswith(".ff.net.2"):
                target = target.removesuffix(".ff.net.2") + ".mlp.fc2"
            elif target == "norm_out.linear":
                target = "final_layer.adaln_proj.linear"
            elif target.endswith(".adaln_proj.linear"):
                pass
            else:
                raise ValueError(f"Unsupported LoRA target: {src}")
            converted[target + ".lora_A.default.weight"] = a
            converted[target + ".lora_B.default.weight"] = b
        return converted

    @staticmethod
    def align_pi_h3_to_diffsynth_format(state_dict):
        converted = {}
        for source_name in state_dict:
            if not source_name.endswith((".lora_A.weight", ".lora_B.weight")):
                continue
            name = minimax_h3_diffusers_parameter_name(source_name)
            weight = state_dict[source_name]
            if name.endswith(".mlp.fc1.lora_B.weight"):
                up, gate = weight.chunk(2, dim=0)
                weight = torch.cat((gate, up), dim=0)
            converted[name] = weight
        return converted
