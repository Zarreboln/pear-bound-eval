"""Logits at chosen positions, as Qwen3_5ForConditionalGeneration.forward computes them with logits_to_keep (hidden
states of the base model -> lm_head on the kept positions), but indexing the hidden states on the device they are on.
With the model split over GPUs (device_map auto), accelerate moves every forward input, logits_to_keep included, to the
first GPU, while the last layers and lm_head sit on another one."""


def logits_at(model, positions, **inputs):
    h = model.model(**inputs)[0][0]                    # [T, hidden], on the last layer's device
    return model.lm_head(h[positions.to(h.device)])    # [n, vocab]
