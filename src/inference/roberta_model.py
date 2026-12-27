import torch
from torch import nn

MAX_LENGTH = 384
DEFAULT_TASKS = ("identification", "location", "guidance", "actionability")


def encode(tokenizer, history, reply):
    h = tokenizer.encode(history, add_special_tokens=False, verbose=False)
    r = tokenizer.encode(reply, add_special_tokens=False, verbose=False)
    budget = MAX_LENGTH - tokenizer.num_special_tokens_to_add(pair=True)

    keep = min(len(r), budget - min(64, len(h)))
    if len(r) > keep:
        tail = min(64, keep // 2)
        r = r[: keep - tail] + (r[-tail:] if tail else [])

    remaining = budget - len(r)
    h = h[-remaining:] if remaining else []
    if hasattr(tokenizer, "build_inputs_with_special_tokens"):
        return tokenizer.build_inputs_with_special_tokens(h, r)
    cls_id = tokenizer.cls_token_id if tokenizer.cls_token_id is not None else tokenizer.bos_token_id
    sep_id = tokenizer.sep_token_id if tokenizer.sep_token_id is not None else tokenizer.eos_token_id
    if tokenizer.num_special_tokens_to_add(pair=True) == 4:
        return [cls_id, *h, sep_id, sep_id, *r, sep_id]
    return [cls_id, *h, sep_id, *r, sep_id]


class Evaluator(nn.Module):
    def __init__(self, encoder, dropout=0.1, tasks=DEFAULT_TASKS):
        super().__init__()
        self.encoder = encoder
        self.dropout = nn.Dropout(dropout)
        self.tasks = list(tasks)
        hidden = encoder.config.hidden_size
        self.heads = nn.ModuleDict({t: nn.Linear(hidden, 3) for t in self.tasks})

    def forward(self, ids, mask):
        hidden = self.encoder(input_ids=ids, attention_mask=mask).last_hidden_state
        first = self.dropout(hidden[:, 0])
        scores = [self.heads[t](first) for t in self.tasks]
        return torch.stack(scores, dim=1)
