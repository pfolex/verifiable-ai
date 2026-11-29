"""Stable prompt-disjoint specialist development splits, not independent final tests."""
import hashlib
import json


def train_with_disjoint_validation(trainer, model, tokenizer, bank, **kwargs):
    rows = kwargs.pop("train_items")
    if "val_items" in kwargs:
        raise ValueError("Validation must be derived by the stable split")
    unique = {}
    for row in rows:
        prompt = row["prompt"].strip()
        if prompt in unique and any(unique[prompt].get(k) != row.get(k) for k in ("gold", "completion")):
            raise ValueError("Conflicting labels for duplicate specialist prompt")
        unique[prompt] = row
    train, validation = [], []
    for prompt, row in sorted(unique.items()):
        # Domain and cycle are intentionally absent: a repeated prompt never
        # changes sides as the daemon cycles or another cartridge is selected.
        bucket = int(hashlib.sha256(("aix-specialist-split-v1\0"+prompt).encode()).hexdigest(), 16) % 4
        (validation if bucket == 0 else train).append(row)
    report = dict(domain=kwargs.get("domain"), split_version=1,
                  training_count=len(train), validation_count=len(validation),
                  duplicates_removed=len(rows)-len(unique),
                  independent_final_test=False,
                  prior_checkpoint_exposure="unknown",
                  scope="specialist-local prompt disjointness; shared backbone and related templates may be exposed",
                  split_sha256=hashlib.sha256(json.dumps(
                      {"train": [r["prompt"] for r in train],
                       "validation": [r["prompt"] for r in validation]},
                      sort_keys=True).encode()).hexdigest())
    if len(train) < 2 or len(validation) < 2:
        return dict(report, status="SKIPPED_INSUFFICIENT_SPLIT")
    result = trainer(model, tokenizer, bank, train_items=train, val_items=validation, **kwargs)
    return dict(report, status="TRAINED", training_result=result)
