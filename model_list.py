"""Curated list of models this project actually calls, for the Gradio demo dropdown.

Two groups:
- Frontier API models, each pinned to a specific reasoning/thinking effort level.
- Custom surgical VLM finetuned checkpoints (SurgVLA-Foundry ablation runs).
"""

from __future__ import annotations

from typing import Any, NamedTuple


class ModelEntry(NamedTuple):
    backend: str
    model_id: str
    # Provider-specific reasoning/thinking-effort params, merged into the
    # request body as-is (api_backends.py). None for HF backends.
    extra_kwargs: dict[str, Any] | None = None


# Display name -> (backend, model_id, extra_kwargs). Dict preserves insertion
# order for gr.Dropdown(choices=list(MODEL_LIST)).
MODEL_LIST: dict[str, ModelEntry] = {
    # --- frontier API models, each pinned to a specific reasoning/thinking
    # effort level. Wire-format details (Gemini thinkingConfig nesting,
    # OpenAI reasoning_effort) are reconstructed from third-party sources,
    # not confirmed against Google's official docs - smoke-test before relying
    # on them. gemini-3.1-pro has no non-preview release yet (as of 2026-07),
    # so -preview is the only valid id.
    "claude-opus4 (frontier)": ModelEntry(
        "claude",
        "claude-opus-4-8",
        {"thinking": {"type": "adaptive"}, "output_config": {"effort": "max"}},
    ),
    "gemini-31pro (frontier)": ModelEntry(
        "gemini",
        "gemini-3.1-pro-preview",
        {"thinking_level": "MEDIUM"},
    ),
    "openai-gpt55 (frontier)": ModelEntry(
        "gpt",
        "gpt-5.5",
        {"reasoning_effort": "high"},
    ),
    # --- custom surgical VLM finetuned checkpoints (ablation runs) ---
    "Qwen3VL-32B LoRA FT": ModelEntry(
        "qwen3-32b",
        "SurgVLA-Foundry/Qwen3-VL-Ablation/qwen3vl-32b-Natural-lora-expansion-4096-max-len",
    ),
    "Cosmos-reason2-32b LoRA FT": ModelEntry(
        "cosmos-32b",
        "SurgVLA-Foundry/Cosmos-Reason2-Ablation/cosmos-reason2-32b-Natural-default",
    ),
    "InternVL3.5-38B LoRA FT": ModelEntry(
        "internvl3.5",
        "SurgVLA-Foundry/InternVL-Ablation/internvl35-38B-Natural-default",
    )
}