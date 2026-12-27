import torch
from torch import nn

TASKS = ["identification", "location", "guidance", "actionability"]
MAX_LENGTH = 384
WEIGHTS = [0.15032011980927976, 0.11987456345134674, 0.3658663388675549, 0.3639389778718186]

def encode(tokenizer, history, reply):
    h = tokenizer.encode(history, add_special_tokens=False, verbose=False)
    r = tokenizer.encode(reply, add_special_tokens=False, verbose=False)
    budget = MAX_LENGTH - tokenizer.num_special_tokens_to_add(pair=True)

    keep = min(len(r), budget - min(64, len(h)))
    if len(r) > keep:
        tail = min(64, keep // 2)
        r = r[:keep-tail] + (r[-tail:] if tail else [])

    remaining = budget - len(r)
    h = h[-remaining:] if remaining else []
    return tokenizer.build_inputs_with_special_tokens(h, r)


class Evaluator(nn.Module):
    def __init__(self, encoder, dropout=0.1):
        super().__init__()
        self.encoder = encoder
        self.dropout = nn.Dropout(dropout)
        hidden = encoder.config.hidden_size
        self.heads = nn.ModuleDict({t: nn.Linear(hidden, 3) for t in TASKS})

    def forward(self, ids, mask):
        hidden = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        first = self.dropout(hidden[:, 0])
        scores = [self.heads[t](first) for t in TASKS]
        return torch.stack(scores, dim=1)

def encode_batch(tokenizer, histories, replies):
    if len(histories) != len(replies): raise ValueError("Length mismatch")
    ids = [encode(tokenizer, h, r) for h,r in zip(histories,replies)]
    x = tokenizer.pad({"input_ids": ids}, padding="max_length", max_length=MAX_LENGTH, return_tensors="pt")
    return x["input_ids"], x["attention_mask"]

def masked_loss(logits, labels, class_weights=None, task_weights=WEIGHTS):
    # Same weighted sum as Member 4 notebook, plus optional class weighting.
    losses = []
    for i, weight in enumerate(task_weights):
        valid = labels[:, i] != -100
        if valid.any():
            cw = None if class_weights is None else class_weights[i]
            losses.append(weight * nn.functional.cross_entropy(logits[valid, i], labels[valid, i], weight=cw))
    return sum(losses) if losses else None
