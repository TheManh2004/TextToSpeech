from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class TTSDataCollatorWithPadding:
    processor: Any
    reduction_factor: int = 2

    def __call__(self, features: list[dict]) -> dict:
        input_ids = [{"input_ids": f["input_ids"]} for f in features]
        label_features = [{"input_values": f["labels"]} for f in features]
        speaker_features = [f["speaker_embeddings"] for f in features]

        batch = self.processor.pad(input_ids=input_ids, labels=label_features, return_tensors="pt")

        # padded frames -> -100 so the loss ignores them
        batch["labels"] = batch["labels"].masked_fill(
            batch["decoder_attention_mask"].unsqueeze(-1).ne(1), -100
        )
        del batch["decoder_attention_mask"]

        # target length must be a multiple of the reduction factor
        if self.reduction_factor > 1:
            lengths = [len(f["input_values"]) for f in label_features]
            max_len = max(l - l % self.reduction_factor for l in lengths)
            batch["labels"] = batch["labels"][:, :max_len]

        batch["speaker_embeddings"] = torch.tensor(speaker_features, dtype=torch.float32)
        return batch
