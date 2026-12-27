"""Adapter for Member 4's trained evaluator (multi-task RoBERTa, notebook "TutorLens_Model_Done").

Expected folder (written by their notebook, section 6): <team_dir>/
    weights.safetensors, model.py, config.json, tokenizer/, encoder/   (+ run.json, val_logits.csv)

It re-uses THEIR model.py (Evaluator class + encode(tok, histories, replies) -> (input_ids, attention_mask)), so the input encoding is exactly the one used in
training. Output of predict_batch: logits of shape (B, 4, 3), task order identification, location, guidance,
actionability, classes No=0 / To some extent=1 / Yes=2 (same contract as the rest of this project).
"""
import importlib.util
import json
from pathlib import Path

REQUIRED = ("weights.safetensors", "config.json", "tokenizer", "encoder", "label_map.json")


class TeamEvaluator:
    def __init__(self, team_dir, device=None, batch_size=16):
        d = Path(team_dir)
        missing = [f for f in REQUIRED if not (d / f).exists()]
        if missing:
            raise FileNotFoundError(f"{d} is not Member 4's output folder; missing: {missing}")
        import torch
        from safetensors.torch import load_model
        from transformers import AutoConfig, AutoModel, AutoTokenizer
        cfg = json.loads((d / "config.json").read_text(encoding="utf-8"))

        from src.multi_task import model as canonical
        self.mod = canonical
        # Notebook encoding is per pair. Exported model.py may expose batched encode instead.
        # Use the exact notebook implementation and validate against the supplied val_logits.
        mapping = json.loads((d / "label_map.json").read_text(encoding="utf-8"))
        if mapping["order"] != canonical.TASKS or mapping["classes"] != {"0":"No","1":"To some extent","2":"Yes"}:
            raise ValueError("Unexpected task/label order")
        self.max_length = int(cfg.get("max_length", 384))  # their model.py hard-codes 384 inside encode()
        assert self.max_length == 384, "their encode() pads to 384; config says %s" % self.max_length
        assert list(self.mod.TASKS) == ["identification", "location", "guidance", "actionability"], self.mod.TASKS

        try:
            self.tok = AutoTokenizer.from_pretrained(str(d / "tokenizer"), use_fast=False)
        except Exception as e:  # newer transformers may drop slow tokenizers; check_team_evaluator.py verifies equality
            print(f"[team evaluator] slow tokenizer unavailable ({type(e).__name__}); using the fast one")
            self.tok = AutoTokenizer.from_pretrained(str(d / "tokenizer"))
        self._patch_tokenizer()
        encoder = AutoModel.from_config(AutoConfig.from_pretrained(str(d / "encoder")), add_pooling_layer=False)
        self.model = self.mod.Evaluator(encoder, cfg.get("dropout", 0.1))
        load_model(self.model, str(d / "weights.safetensors"), strict=True)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device).eval()  # eval(): dropout off, deterministic scores
        self.batch_size = batch_size
        run = d / "run.json"
        self.meta = json.loads(run.read_text(encoding="utf-8")) if run.exists() else {}

    def _patch_tokenizer(self):
        """Newer transformers (v5) dropped build_inputs_with_special_tokens on RobertaTokenizer, but Member 4's
        encode() calls it. Re-create the exact RoBERTa format: <s> A </s></s> B </s>  (single: <s> A </s>)."""
        tok = self.tok
        if hasattr(tok, "build_inputs_with_special_tokens"):
            return
        cls, sep = tok.cls_token_id, tok.sep_token_id

        def build(a, b=None):
            a = list(a)
            return [cls] + a + [sep] if b is None else [cls] + a + [sep, sep] + list(b) + [sep]

        tok.build_inputs_with_special_tokens = build
        print("[team evaluator] tokenizer patched: build_inputs_with_special_tokens re-created (transformers too new)")

    def predict_batch(self, histories, replies):
        import torch
        if len(histories) != len(replies): raise ValueError("Length mismatch")
        if not replies: return torch.empty((0,4,3))
        out = []
        for i in range(0, len(replies), self.batch_size):
            h, r = histories[i:i + self.batch_size], replies[i:i + self.batch_size]
            ids, mask = self.mod.encode_batch(self.tok, list(h), list(r))  # their encode(): batch in, padded tensors out
            with torch.inference_mode():
                logits = self.model(ids.to(self.device), mask.to(self.device))
            out.append(logits.float().cpu())
        return torch.cat(out)
