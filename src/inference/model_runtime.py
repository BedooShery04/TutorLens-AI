from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
import hashlib
import importlib.util
import json
import logging
import os
from pathlib import Path
from typing import Any, Protocol
from urllib import error as urllib_error
from urllib import request as urllib_request

import torch
from safetensors.torch import load_model as load_safetensors_model
from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForCausalLM,
    AutoTokenizer,
    Qwen2Config,
    Qwen2ForCausalLM,
    RobertaConfig,
    RobertaModel,
)

from src.inference.roberta_model import Evaluator, encode as encode_roberta_pair

LOGGER = logging.getLogger(__name__)
ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG_PATH = ROOT / "configs" / "chatbot_config.json"
DEFAULT_ENV_PATH = ROOT / ".env"


def load_dotenv(env_path: Path = DEFAULT_ENV_PATH) -> None:
    """Load key=value pairs from .env without overriding existing environment variables."""
    if not env_path.exists():
        return
    for raw_line in env_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def has_accelerate() -> bool:
    return importlib.util.find_spec("accelerate") is not None


def get_hardware_info() -> dict[str, Any]:
    cuda_available = torch.cuda.is_available()
    info: dict[str, Any] = {
        "cuda_available": cuda_available,
        "device_count": torch.cuda.device_count() if cuda_available else 0,
        "gpu_name": None,
        "total_vram_gb": 0.0,
        "free_vram_gb": 0.0,
        "accelerate_available": has_accelerate(),
    }
    if cuda_available:
        props = torch.cuda.get_device_properties(0)
        free_bytes, total_bytes = torch.cuda.mem_get_info(0)
        info["gpu_name"] = props.name
        info["total_vram_gb"] = round(total_bytes / (1024**3), 2)
        info["free_vram_gb"] = round(free_bytes / (1024**3), 2)
    return info


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    load_dotenv()
    env_path = os.getenv("TUTORLENS_CONFIG", "").strip()
    target = Path(config_path) if config_path else (Path(env_path) if env_path else DEFAULT_CONFIG_PATH)
    if not target.exists():
        raise FileNotFoundError(f"Configuration file not found: {target}")
    data = json.loads(target.read_text(encoding="utf-8"))
    for key in ("llm", "roberta", "device", "evaluation_gate", "tasks", "labels", "system_prompt"):
        if key not in data:
            raise KeyError(f"Missing required config section '{key}' in {target}")
    return data


def resolve_api_key(openai_cfg: dict[str, Any], override: str = "") -> str:
    if override.strip():
        return override.strip()
    env_var = str(openai_cfg.get("api_key_env", "")).strip()
    if env_var:
        return os.getenv(env_var, "").strip()
    return ""


class SimpleFallbackTokenizer:
    """Deterministic lightweight tokenizer used only when no tokenizer checkpoint is provided."""

    def __init__(self, vocab_size: int = 32000) -> None:
        self.vocab_size = max(int(vocab_size), 512)
        self.pad_token_id = 0
        self.bos_token_id = 1
        self.eos_token_id = 2
        self.unk_token_id = 3
        self.cls_token_id = 1
        self.sep_token_id = 2
        self.pad_token = "<pad>"
        self.bos_token = "<s>"
        self.eos_token = "</s>"
        self.unk_token = "<unk>"
        self._id_to_token: dict[int, str] = {
            0: "<pad>",
            1: "<s>",
            2: "</s>",
            3: "<unk>",
        }
        for b in range(256):
            self._id_to_token[4 + b] = bytes([b]).decode("latin-1")

    def _hash_token(self, token: str) -> int:
        digest = hashlib.blake2b(token.encode("utf-8"), digest_size=4).digest()
        span = self.vocab_size - 260
        return 260 + (int.from_bytes(digest, "big") % span)

    def encode(
        self,
        text: str,
        add_special_tokens: bool = True,
        verbose: bool = False,
    ) -> list[int]:
        del verbose
        ids: list[int] = [self.bos_token_id] if add_special_tokens else []
        for word in text.split():
            tid = self._hash_token(word)
            self._id_to_token.setdefault(tid, word)
            ids.append(tid)
        if add_special_tokens:
            ids.append(self.eos_token_id)
        return ids

    def decode(self, token_ids: list[int] | torch.Tensor, skip_special_tokens: bool = True) -> str:
        if isinstance(token_ids, torch.Tensor):
            token_ids = token_ids.tolist()
        special = {self.pad_token_id, self.bos_token_id, self.eos_token_id}
        parts: list[str] = []
        for tid in token_ids:
            tid_int = int(tid)
            if skip_special_tokens and tid_int in special:
                continue
            parts.append(self._id_to_token.get(tid_int, f"tok_{tid_int}"))
        return " ".join(parts).strip()

    def num_special_tokens_to_add(self, pair: bool = False) -> int:
        return 3 if pair else 2

    def build_inputs_with_special_tokens(
        self,
        token_ids_0: list[int],
        token_ids_1: list[int] | None = None,
    ) -> list[int]:
        if token_ids_1 is None:
            return [self.cls_token_id, *token_ids_0, self.sep_token_id]
        return [self.cls_token_id, *token_ids_0, self.sep_token_id, *token_ids_1, self.sep_token_id]


@dataclass
class DevicePolicy:
    mode: str = "auto"  # "auto" | "gpu" | "cpu"
    max_gpu_memory_gb: float = 0.0
    max_cpu_memory_gb: float = 8.0
    offload_dir: str = ".offload_cache"
    dtype: str = "auto"  # "auto" | "float16" | "bfloat16" | "float32"

    def resolve_torch_dtype(self, use_gpu: bool) -> torch.dtype:
        if self.dtype == "float32":
            return torch.float32
        if self.dtype == "float16":
            return torch.float16 if use_gpu else torch.float32
        if self.dtype == "bfloat16":
            return torch.bfloat16
        if use_gpu:
            return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        return torch.float32

    def resolve_max_memory(self) -> dict[Any, str]:
        hw = get_hardware_info()
        if not hw["cuda_available"]:
            return {"cpu": f"{max(1.0, self.max_cpu_memory_gb):.1f}GiB"}
        if self.max_gpu_memory_gb > 0:
            gpu_budget = self.max_gpu_memory_gb
        else:
            gpu_budget = max(0.5, hw["free_vram_gb"] * 0.85)
        return {
            0: f"{gpu_budget:.2f}GiB",
            "cpu": f"{max(1.0, self.max_cpu_memory_gb):.1f}GiB",
        }


def _estimate_model_size_gb(model: torch.nn.Module) -> float:
    total_bytes = sum(p.numel() * p.element_size() for p in model.parameters())
    total_bytes += sum(b.numel() * b.element_size() for b in model.buffers())
    return total_bytes / (1024**3)


def _get_model_input_device(model: torch.nn.Module) -> torch.device:
    hf_map = getattr(model, "hf_device_map", None)
    if isinstance(hf_map, dict):
        for dev in hf_map.values():
            if isinstance(dev, int):
                return torch.device(f"cuda:{dev}")
            if isinstance(dev, str) and dev not in ("disk", "meta"):
                return torch.device(dev)
    for param in model.parameters():
        if param.device.type != "meta":
            return param.device
    return torch.device("cpu")


def _summarize_device_placement(model: torch.nn.Module) -> str:
    hf_map = getattr(model, "hf_device_map", None)
    if isinstance(hf_map, dict) and hf_map:
        unique = sorted({str(v) for v in hf_map.values()})
        if len(unique) > 1:
            return f"offloaded ({', '.join(unique)})"
        return f"cuda:{unique[0]}" if unique[0].isdigit() else unique[0]
    dev = _get_model_input_device(model)
    return str(dev)


def _place_module(
    model: torch.nn.Module,
    policy: DevicePolicy,
    no_split_module_classes: list[str] | None = None,
) -> tuple[torch.nn.Module, str]:
    hw = get_hardware_info()
    mode = policy.mode.lower()
    if mode not in ("auto", "gpu", "cpu"):
        raise ValueError(f"Unsupported device mode '{policy.mode}'. Use 'auto', 'gpu', or 'cpu'.")

    if mode == "cpu":
        model = model.to(device="cpu", dtype=policy.resolve_torch_dtype(use_gpu=False))
        return model.eval(), "cpu"

    if mode == "gpu" and not hw["cuda_available"]:
        raise RuntimeError(
            "GPU mode was selected, but CUDA is not available on this machine. "
            "Switch device mode to 'cpu' or 'auto'."
        )

    if not hw["cuda_available"]:
        model = model.to(device="cpu", dtype=policy.resolve_torch_dtype(use_gpu=False))
        return model.eval(), "cpu (CUDA unavailable)"

    dtype = policy.resolve_torch_dtype(use_gpu=True)
    model = model.to(dtype=dtype)
    max_memory = policy.resolve_max_memory()
    gpu_budget_gb = float(max_memory[0].replace("GiB", ""))
    estimated_gb = _estimate_model_size_gb(model)

    if estimated_gb * 1.35 <= gpu_budget_gb:
        try:
            model = model.to("cuda:0")
            return model.eval(), f"cuda:0 ({str(dtype).replace('torch.', '')})"
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            LOGGER.warning("Direct GPU placement OOM; falling back to offloading.")

    if has_accelerate():
        from accelerate import dispatch_model, infer_auto_device_map

        offload_path = ROOT / policy.offload_dir
        offload_path.mkdir(parents=True, exist_ok=True)
        device_map = infer_auto_device_map(
            model,
            max_memory=max_memory,
            no_split_module_classes=no_split_module_classes or [],
            dtype=dtype,
        )
        model = dispatch_model(
            model,
            device_map=device_map,
            offload_dir=str(offload_path),
            offload_buffers=True,
        )
        return model.eval(), _summarize_device_placement(model)

    if mode == "gpu":
        raise RuntimeError(
            f"Model (~{estimated_gb:.2f} GB) exceeds GPU budget ({gpu_budget_gb:.2f} GB) "
            "and 'accelerate' is not installed for layer offloading. "
            "Install 'accelerate' or switch to 'auto'/'cpu' mode."
        )
    model = model.to(device="cpu", dtype=torch.float32)
    return model.eval(), "cpu (VRAM insufficient; install accelerate for partial GPU offload)"


def _load_tokenizer(
    tokenizer_path: str,
    checkpoint_path: str,
    vocab_size: int,
) -> tuple[Any, str]:
    candidate = tokenizer_path.strip() or checkpoint_path.strip()
    if candidate:
        path_obj = Path(candidate)
        if path_obj.exists() and path_obj.is_dir() and (path_obj / "tokenizer").is_dir():
            candidate = str(path_obj / "tokenizer")
        tok = AutoTokenizer.from_pretrained(candidate)
        return tok, f"checkpoint ({candidate})"
    return SimpleFallbackTokenizer(vocab_size=vocab_size), "fallback_basic"


@dataclass
class ModelStatus:
    name: str
    weight_source: str
    tokenizer_source: str
    device_summary: str
    param_count: int | None
    dtype: str
    warnings: list[str] = field(default_factory=list)


class ChatbotPort(Protocol):
    status: ModelStatus

    def generate_reply(
        self,
        messages: list[dict[str, str]],
        system_prompt: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        do_sample: bool = True,
    ) -> str: ...


class OpenAICompatibleChatbot:
    """Adapter for any OpenAI-compatible /v1/chat/completions API endpoint."""

    def __init__(self, cfg: dict[str, Any], api_key_override: str = "") -> None:
        openai_cfg = cfg["llm"]["openai_compatible"]
        self.base_url = str(openai_cfg.get("base_url", "")).strip().rstrip("/")
        self.model_name = str(openai_cfg.get("model", "")).strip()
        self.timeout_seconds = float(openai_cfg.get("timeout_seconds", 60))
        self.api_key = resolve_api_key(openai_cfg, override=api_key_override)

        if not self.base_url:
            raise ValueError("OpenAI-compatible provider requires 'llm.openai_compatible.base_url'.")
        if not self.model_name:
            raise ValueError("OpenAI-compatible provider requires 'llm.openai_compatible.model'.")
        if not self.api_key:
            env_hint = openai_cfg.get("api_key_env", "OPENAI_API_KEY")
            raise ValueError(
                f"OpenAI-compatible provider requires an API key (set '{env_hint}' in .env or enter it in the sidebar)."
            )

        self.status = ModelStatus(
            name=f"OpenAI-Compatible API ({self.model_name})",
            weight_source=f"remote API ({self.base_url})",
            tokenizer_source="server-managed",
            device_summary="remote endpoint",
            param_count=None,
            dtype="remote",
            warnings=[],
        )

    def generate_reply(
        self,
        messages: list[dict[str, str]],
        system_prompt: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        do_sample: bool = True,
    ) -> str:
        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": [{"role": "system", "content": system_prompt}, *messages],
            "max_tokens": int(max_new_tokens),
            "temperature": float(temperature) if do_sample else 0.0,
            "top_p": float(top_p),
        }
        body = json.dumps(payload).encode("utf-8")
        url = f"{self.base_url}/chat/completions"
        req = urllib_request.Request(
            url,
            data=body,
            method="POST",
            headers={
                "Content-Type": "application/json",
                "Authorization": f"Bearer {self.api_key}",
            },
        )
        try:
            with urllib_request.urlopen(req, timeout=self.timeout_seconds) as resp:
                raw = resp.read().decode("utf-8")
        except urllib_error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")
            raise RuntimeError(
                f"OpenAI-compatible API returned HTTP {exc.code} from {url}: {detail}"
            ) from exc
        except urllib_error.URLError as exc:
            raise RuntimeError(
                f"Failed to reach OpenAI-compatible API at {url}: {exc.reason}"
            ) from exc

        data = json.loads(raw)
        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError(f"OpenAI-compatible API returned no choices: {raw[:400]}")
        message = choices[0].get("message") or {}
        content = message.get("content")
        if isinstance(content, list):
            parts = [part.get("text", "") for part in content if isinstance(part, dict)]
            content = "".join(parts)
        text = str(content or "").strip()
        if not text:
            raise RuntimeError(f"OpenAI-compatible API returned empty content: {raw[:400]}")
        return text


class HuggingFaceChatbot:
    """Adapter for local Hugging Face AutoModelForCausalLM checkpoints or random-init Qwen2."""

    def __init__(self, cfg: dict[str, Any], policy: DevicePolicy) -> None:
        self.cfg = cfg
        self.policy = policy
        hf_cfg = cfg["llm"]["huggingface"]
        checkpoint = str(hf_cfg.get("checkpoint_path", "")).strip()
        if not checkpoint: raise FileNotFoundError("A pretrained generator model or checkpoint is required")
        tokenizer_path = str(hf_cfg.get("tokenizer_path", "")).strip()
        warnings: list[str] = []

        if checkpoint:
            hw = get_hardware_info()
            use_gpu = policy.mode != "cpu" and hw["cuda_available"]
            if policy.mode == "gpu" and not hw["cuda_available"]:
                raise RuntimeError("GPU mode selected for HuggingFace LLM, but CUDA is not available.")

            dtype = policy.resolve_torch_dtype(use_gpu=use_gpu)
            load_kwargs: dict[str, Any] = {"torch_dtype": dtype}
            if use_gpu and has_accelerate():
                offload_path = ROOT / policy.offload_dir / "llm"
                offload_path.mkdir(parents=True, exist_ok=True)
                load_kwargs["device_map"] = "auto"
                load_kwargs["max_memory"] = policy.resolve_max_memory()
                load_kwargs["offload_folder"] = str(offload_path)
            self.model = AutoModelForCausalLM.from_pretrained(checkpoint, **load_kwargs)
            if "device_map" not in load_kwargs:
                self.model, device_summary = _place_module(
                    self.model, policy, no_split_module_classes=["Qwen2DecoderLayer"]
                )
            else:
                self.model.eval()
                device_summary = _summarize_device_placement(self.model)
            self.tokenizer, tok_src = _load_tokenizer(
                tokenizer_path, checkpoint, int(self.model.config.vocab_size)
            )
            weight_source = f"checkpoint ({checkpoint})"
        else:
            arch = dict(hf_cfg["architecture"])
            self.tokenizer, tok_src = _load_tokenizer(
                tokenizer_path, "", int(arch["vocab_size"])
            )
            if tokenizer_path and hasattr(self.tokenizer, "__len__"):
                arch["vocab_size"] = max(int(arch["vocab_size"]), len(self.tokenizer))
            model_config = Qwen2Config(**arch)
            self.model = Qwen2ForCausalLM(model_config)
            self.model, device_summary = _place_module(
                self.model, policy, no_split_module_classes=["Qwen2DecoderLayer"]
            )
            weight_source = "random_init (Qwen2 architecture, no checkpoint)"
            warnings.append(
                "HuggingFace LLM is running with randomly initialized weights. Output will be "
                "random tokens until a checkpoint path or Hugging Face model ID is configured."
            )

        param_count = sum(p.numel() for p in self.model.parameters())
        first_param = next(self.model.parameters())
        self.status = ModelStatus(
            name="HuggingFace Local LLM",
            weight_source=weight_source,
            tokenizer_source=tok_src,
            device_summary=device_summary,
            param_count=param_count,
            dtype=str(first_param.dtype).replace("torch.", ""),
            warnings=warnings,
        )

    def _build_prompt(
        self,
        messages: list[dict[str, str]],
        system_prompt: str,
    ) -> str:
        chat = [{"role": "system", "content": system_prompt}, *messages]
        if hasattr(self.tokenizer, "apply_chat_template") and getattr(
            self.tokenizer, "chat_template", None
        ):
            return self.tokenizer.apply_chat_template(
                chat, tokenize=False, add_generation_prompt=True
            )
        lines = [f"System: {system_prompt}"]
        for msg in messages:
            role = "Student" if msg["role"] == "user" else "Tutor"
            lines.append(f"{role}: {msg['content']}")
        lines.append("Tutor:")
        return "\n".join(lines)

    @torch.inference_mode()
    def generate_reply(
        self,
        messages: list[dict[str, str]],
        system_prompt: str,
        max_new_tokens: int,
        temperature: float,
        top_p: float,
        do_sample: bool = True,
    ) -> str:
        prompt = self._build_prompt(messages, system_prompt)
        input_ids = self.tokenizer.encode(prompt, add_special_tokens=True)
        if not input_ids:
            input_ids = [getattr(self.tokenizer, "bos_token_id", 1) or 1]

        max_ctx = int(getattr(self.model.config, "max_position_embeddings", 2048))
        input_ids = input_ids[-(max_ctx - max_new_tokens) :] if max_ctx > max_new_tokens else input_ids

        device = _get_model_input_device(self.model)
        tensor_ids = torch.tensor([input_ids], dtype=torch.long, device=device)
        attention_mask = torch.ones_like(tensor_ids, device=device)
        pad_id = getattr(self.tokenizer, "pad_token_id", None)
        eos_id = getattr(self.tokenizer, "eos_token_id", None)
        if pad_id is None:
            pad_id = eos_id if eos_id is not None else 0

        gen_kwargs: dict[str, Any] = {
            "input_ids": tensor_ids,
            "attention_mask": attention_mask,
            "max_new_tokens": int(max_new_tokens),
            "do_sample": bool(do_sample and temperature > 0),
            "pad_token_id": int(pad_id),
        }
        if eos_id is not None:
            gen_kwargs["eos_token_id"] = int(eos_id)
        if gen_kwargs["do_sample"]:
            gen_kwargs["temperature"] = float(temperature)
            gen_kwargs["top_p"] = float(top_p)

        try:
            output = self.model.generate(**gen_kwargs)
        except torch.cuda.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            raise RuntimeError(
                "CUDA out of memory during generation. Lower max_gpu_memory_gb, "
                "reduce max_new_tokens, or switch to CPU / Auto offload mode."
            ) from exc

        new_tokens = output[0][len(input_ids) :]
        text = self.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
        return text or "(empty generation)"


# Backward-compatible alias
QwenChatbot = HuggingFaceChatbot


class RobertaEvaluator:
    def __init__(self, cfg: dict[str, Any], policy: DevicePolicy) -> None:
        self.cfg = cfg
        self.policy = policy
        self.tasks: list[str] = list(cfg["tasks"])
        self.labels: list[str] = list(cfg["labels"])
        rob_cfg = cfg["roberta"]
        checkpoint = str(rob_cfg.get("checkpoint_path", "")).strip()
        tokenizer_path = str(rob_cfg.get("tokenizer_path", "")).strip()
        dropout = float(rob_cfg.get("dropout", 0.1))
        if not checkpoint:
            raise FileNotFoundError("A trained RoBERTa checkpoint is required")
        cp = Path(checkpoint)
        if not cp.is_absolute(): cp = ROOT / cp
        checkpoint = str(cp)
        if not ((cp.is_dir() and (cp / "weights.safetensors").is_file() and (cp / "encoder").is_dir()) or (cp.is_file() and cp.suffix == ".safetensors")):
            raise FileNotFoundError(f"Missing trained RoBERTa checkpoint: {cp}")
        tp = Path(tokenizer_path) if tokenizer_path else cp / "tokenizer"
        if not tp.is_absolute(): tp = ROOT / tp
        if not tp.is_dir(): raise FileNotFoundError(f"Missing trained tokenizer: {tp}")
        tokenizer_path = str(tp)
        warnings: list[str] = []

        if checkpoint:
            ckpt_path = Path(checkpoint)
            if ckpt_path.is_dir() and (ckpt_path / "weights.safetensors").exists() and (
                ckpt_path / "encoder"
            ).is_dir():
                enc_cfg = AutoConfig.from_pretrained(str(ckpt_path / "encoder"), local_files_only=True)
                encoder = AutoModel.from_config(enc_cfg, add_pooling_layer=False)
                self.model = Evaluator(encoder, dropout=dropout, tasks=self.tasks)
                load_safetensors_model(self.model, str(ckpt_path / "weights.safetensors"), strict=True)
                self.tokenizer, tok_src = _load_tokenizer(
                    tokenizer_path, str(ckpt_path), int(enc_cfg.vocab_size)
                )
                weight_source = f"checkpoint ({ckpt_path})"
            elif ckpt_path.is_file() and ckpt_path.suffix == ".safetensors":
                arch = dict(rob_cfg["architecture"])
                enc_cfg = RobertaConfig(**arch)
                encoder = RobertaModel(enc_cfg, add_pooling_layer=False)
                self.model = Evaluator(encoder, dropout=dropout, tasks=self.tasks)
                load_safetensors_model(self.model, str(ckpt_path), strict=True)
                self.tokenizer, tok_src = _load_tokenizer(
                    tokenizer_path, "", int(enc_cfg.vocab_size)
                )
                weight_source = f"safetensors ({ckpt_path})"
            else:
                encoder = AutoModel.from_pretrained(checkpoint, add_pooling_layer=False)
                self.model = Evaluator(encoder, dropout=dropout, tasks=self.tasks)
                self.tokenizer, tok_src = _load_tokenizer(
                    tokenizer_path, checkpoint, int(encoder.config.vocab_size)
                )
                weight_source = f"encoder checkpoint ({checkpoint}; fresh classification heads)"
                warnings.append(
                    "Loaded pretrained encoder checkpoint; multi-task classification heads are randomly initialized."
                )
        else:
            arch = dict(rob_cfg["architecture"])
            enc_cfg = RobertaConfig(**arch)
            encoder = RobertaModel(enc_cfg, add_pooling_layer=False)
            self.model = Evaluator(encoder, dropout=dropout, tasks=self.tasks)
            self.tokenizer, tok_src = _load_tokenizer(
                tokenizer_path, "", int(enc_cfg.vocab_size)
            )
            weight_source = "random_init (RoBERTa Evaluator architecture, no checkpoint)"
            warnings.append(
                "RoBERTa Evaluator is running with randomly initialized weights. Scores are "
                "uncalibrated random outputs until a checkpoint is configured."
            )

        self.model, device_summary = _place_module(
            self.model, policy, no_split_module_classes=["RobertaLayer"]
        )
        param_count = sum(p.numel() for p in self.model.parameters())
        first_param = next(self.model.parameters())
        self.status = ModelStatus(
            name="RoBERTa Evaluator",
            weight_source=weight_source,
            tokenizer_source=tok_src,
            device_summary=device_summary,
            param_count=param_count,
            dtype=str(first_param.dtype).replace("torch.", ""),
            warnings=warnings,
        )

    @torch.inference_mode()
    def evaluate(self, history: str, reply: str) -> list[dict[str, Any]]:
        token_ids = encode_roberta_pair(self.tokenizer, history, reply)
        max_pos = int(getattr(self.model.encoder.config, "max_position_embeddings", 514)) - 2
        if len(token_ids) > max_pos:
            token_ids = token_ids[:max_pos]

        device = _get_model_input_device(self.model)
        ids = torch.tensor([token_ids], dtype=torch.long, device=device)
        mask = torch.ones_like(ids, device=device)

        try:
            logits = self.model(ids, mask)[0].float().cpu()
        except torch.cuda.OutOfMemoryError as exc:
            torch.cuda.empty_cache()
            raise RuntimeError(
                "CUDA out of memory during RoBERTa evaluation. Lower max_gpu_memory_gb "
                "or switch to CPU / Auto offload mode."
            ) from exc

        probs = torch.softmax(logits, dim=-1)
        results: list[dict[str, Any]] = []
        for idx, task in enumerate(self.tasks):
            p = probs[idx].tolist()
            pred = int(torch.argmax(probs[idx]).item())
            expected = float(p[1] + 2.0 * p[2])
            results.append(
                {
                    "task": task,
                    "label": self.labels[pred],
                    "label_index": pred,
                    "confidence": float(p[pred]),
                    "expected_score": expected,
                    "probabilities": {self.labels[i]: float(p[i]) for i in range(len(self.labels))},
                }
            )
        return results


def create_chatbot(
    cfg: dict[str, Any],
    policy: DevicePolicy,
    api_key_override: str = "",
) -> ChatbotPort:
    provider = str(cfg["llm"].get("provider", "")).strip().lower()
    if provider == "openai_compatible":
        return OpenAICompatibleChatbot(cfg, api_key_override=api_key_override)
    if provider == "huggingface":
        return HuggingFaceChatbot(cfg, policy)
    raise ValueError(
        f"Unsupported llm.provider '{provider}'. Expected 'openai_compatible' or 'huggingface'."
    )


def load_models_parallel(
    cfg: dict[str, Any],
    policy: DevicePolicy,
    api_key_override: str = "",
) -> tuple[ChatbotPort, RobertaEvaluator]:
    """Load the configured chatbot backend and RoBERTa evaluator concurrently."""
    with ThreadPoolExecutor(max_workers=2) as pool:
        chatbot_future = pool.submit(create_chatbot, cfg, policy, api_key_override)
        roberta_future = pool.submit(RobertaEvaluator, cfg, policy)
        return chatbot_future.result(), roberta_future.result()


@dataclass
class EvaluationGate:
    enabled: bool = True
    min_mean_expected_score: float = 1.2
    min_dimension_expected_score: float = 0.8
    max_retries: int = 3
    retry_prompt_template: str = ""


def check_scores_against_gate(
    scores: list[dict[str, Any]],
    gate: EvaluationGate,
) -> tuple[bool, float, list[str]]:
    mean_score = sum(float(s["expected_score"]) for s in scores) / max(len(scores), 1)
    if not gate.enabled:
        return True, mean_score, []
    weak_dims = [
        str(s["task"])
        for s in sorted(scores, key=lambda item: float(item["expected_score"]))
        if float(s["expected_score"]) < gate.min_dimension_expected_score
    ]
    if mean_score < gate.min_mean_expected_score and not weak_dims:
        weak_dims = [
            str(s["task"])
            for s in sorted(scores, key=lambda item: float(item["expected_score"]))
            if float(s["expected_score"]) < gate.min_mean_expected_score
        ]
    passed = (
        mean_score >= gate.min_mean_expected_score
        and all(float(s["expected_score"]) >= gate.min_dimension_expected_score for s in scores)
    )
    return passed, mean_score, weak_dims


def run_parallel_turn(
    chatbot: ChatbotPort,
    roberta: RobertaEvaluator,
    messages: list[dict[str, str]],
    system_prompt: str,
    max_new_tokens: int,
    temperature: float,
    top_p: float,
    do_sample: bool,
    draft_reply_to_score: str | None = None,
    gate: EvaluationGate | None = None,
) -> dict[str, Any]:
    """Generate a tutor reply, evaluate it with RoBERTa, and retry if below threshold."""
    history_text = "\n".join(
        f"{'Student' if m['role'] == 'user' else 'Tutor'}: {m['content']}" for m in messages
    )
    active_gate = gate or EvaluationGate(enabled=False)
    total_attempts = 1 + (max(0, int(active_gate.max_retries)) if active_gate.enabled else 0)

    draft_scores = None
    attempts: list[dict[str, Any]] = []
    current_messages = list(messages)
    best_attempt: dict[str, Any] | None = None

    for attempt_idx in range(1, total_attempts + 1):
        if attempt_idx == 1 and draft_reply_to_score:
            with ThreadPoolExecutor(max_workers=2) as pool:
                gen_future = pool.submit(
                    chatbot.generate_reply,
                    current_messages,
                    system_prompt,
                    max_new_tokens,
                    temperature,
                    top_p,
                    do_sample,
                )
                draft_future = pool.submit(roberta.evaluate, history_text, draft_reply_to_score)
                candidate_reply = gen_future.result()
                draft_scores = draft_future.result()
        else:
            candidate_reply = chatbot.generate_reply(
                messages=current_messages,
                system_prompt=system_prompt,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=do_sample,
            )

        candidate_scores = roberta.evaluate(history_text, candidate_reply)
        passed, mean_score, weak_dims = check_scores_against_gate(candidate_scores, active_gate)
        record = {
            "attempt": attempt_idx,
            "passed": passed,
            "mean_score": mean_score,
            "weak_dimensions": weak_dims,
            "scores": candidate_scores,
        }
        attempts.append(record)
        if best_attempt is None or mean_score > best_attempt["mean_score"]:
            best_attempt = record

        if passed:
            return {
                "passed": True,
                "reply": candidate_reply,
                "reply_scores": candidate_scores,
                "mean_score": mean_score,
                "weak_dimensions": [],
                "attempts": attempts,
                "draft_scores": draft_scores,
            }

        if attempt_idx < total_attempts:
            weak_text = ", ".join(weak_dims) if weak_dims else "overall clarity"
            template = active_gate.retry_prompt_template.strip()
            if not template:
                raise ValueError(
                    "evaluation_gate.retry_prompt_template must be set in config when retries are enabled."
                )
            retry_instruction = template.format(
                weak_dimensions=weak_text,
                mean_score=mean_score,
                min_mean_expected_score=active_gate.min_mean_expected_score,
                min_dimension_expected_score=active_gate.min_dimension_expected_score,
            )
            current_messages = [
                *messages,
                {"role": "assistant", "content": candidate_reply},
                {"role": "user", "content": retry_instruction},
            ]

    assert best_attempt is not None
    return {
        "passed": False,
        "reply": None,
        "reply_scores": best_attempt["scores"],
        "mean_score": best_attempt["mean_score"],
        "weak_dimensions": best_attempt["weak_dimensions"],
        "attempts": attempts,
        "draft_scores": draft_scores,
    }
