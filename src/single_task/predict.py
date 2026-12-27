"""Adapter for the supplied Member 3 TensorFlow notebook export (separate TF environment)."""
from pathlib import Path
import json, os
import numpy as np
TASKS = ("identification","location","guidance","actionability")

class SingleTaskEvaluator:
    def __init__(self, folder, batch_size=8):
        self.folder = Path(folder)
        required = [self.folder/"tokenizer", self.folder/"settings.json", self.folder/"label_map.json"]
        required += [self.folder/"checkpoints/single"/t/"tf_model.h5" for t in TASKS]
        missing = [str(p) for p in required if not p.exists()]
        if missing: raise FileNotFoundError("Missing Run B artifacts: " + ", ".join(missing))
        os.environ["TF_USE_LEGACY_KERAS"] = "1"
        os.environ["USE_TORCH"] = "0"
        from transformers import AutoTokenizer, TFAutoModelForSequenceClassification
        self.tok = AutoTokenizer.from_pretrained(self.folder/"tokenizer", use_fast=False)
        self.max_length = json.loads((self.folder/"settings.json").read_text())["max_length"]
        mapping = json.loads((self.folder/"label_map.json").read_text())
        if tuple(mapping["order"]) != TASKS: raise ValueError("Task order mismatch")
        self.models = [TFAutoModelForSequenceClassification.from_pretrained(str(self.folder/"checkpoints/single"/t)) for t in TASKS]
        self.batch_size = batch_size

    def predict_batch(self, histories, replies):
        if len(histories)!=len(replies): raise ValueError("Length mismatch")
        if not replies: return np.empty((0,4,3))
        import tensorflow as tf
        pairs=[]
        for h,r in zip(histories,replies):
            h=self.tok.encode(h,add_special_tokens=False); r=self.tok.encode(r,add_special_tokens=False)
            budget=self.max_length-3; keep=min(len(r),budget-min(64,len(h)))
            # Reproduce notebook behavior, including its original slice expression.
            history=h[-(budget-keep):]; tail=min(64,keep//2)
            reply=r if len(r)<=keep else r[:keep-tail]+r[-tail:]
            pairs.append(self.tok.build_inputs_with_special_tokens(history,reply))
        x=self.tok.pad({"input_ids":pairs},padding="max_length",max_length=self.max_length,return_tensors="np")
        x={k:x[k].astype("int32") for k in ("input_ids","attention_mask")}
        heads=[]
        for m in self.models:
            chunks=[]
            for i in range(0,len(pairs),self.batch_size):
                chunks.append(m({k:tf.constant(v[i:i+self.batch_size]) for k,v in x.items()},training=False).logits.numpy())
            heads.append(np.vstack(chunks))
        return np.stack(heads,axis=1)
