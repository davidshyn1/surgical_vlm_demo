"""Surgical VLM Gradio demo.

Wires model_list.MODEL_LIST (checkpoints already exercised by eval_0.sh -
eval_3.sh / eval_in-domain_*.sh) into a dropdown: pick a model, load it once,
then run inference. Loading and generation reuse this repo's own
backends.load_backend() / VLMBackend.generate() so behavior matches the eval
scripts exactly - this file adds no separate model code.

Two modes (tabs):
  - Infer : free-form. Upload any image + type any prompt -> model answer.
  - Eval  : pick one of the 8 eval tasks (task_examples.json). Default image
            + prompt + Ground Truth are auto-filled from the task example.
            Image / prompt / GT stay editable, so you can swap in your own
            input and its matching GT.

Run: python surgical_vlm_demo.py
Pick a GPU (masks CUDA before torch loads, same as grounding_task.sh):
  DEVICE_VISIBLE=2 python surgical_vlm_demo.py
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("DEVICE_VISIBLE", "0")

import gc
import json
import sys
from pathlib import Path

import gradio as gr
import torch
from PIL import Image

import eval_scoring
from backend_registry import resolve_hf_token
from backends import VLMBackend, load_backend
from model_list import MODEL_LIST
from utils import resolve_device

_SCRIPT_ROOT = Path(__file__).resolve().parent
_DEFAULT_HF_TOKEN = _SCRIPT_ROOT / ".hf_token"
_TASK_EXAMPLES_PATH = _SCRIPT_ROOT / "task_examples.json"
_DEVICE = resolve_device("0")  # index within CUDA_VISIBLE_DEVICES, see above

# ============================================================
# 1) Loading
# ============================================================

_STATE: dict[str, object] = {"name": None, "backend": None}


def _unload_current() -> None:
    if _STATE["backend"] is None:
        return
    _STATE["name"] = None
    _STATE["backend"] = None
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def load_model(display_name: str) -> str:
    """Load (or reuse) the backend for a MODEL_LIST entry. Returns a status string for the UI."""
    if not display_name:
        return "모델을 선택하세요."
    if _STATE["name"] == display_name:
        return f"이미 로드됨: {display_name}"

    entry = MODEL_LIST[display_name]
    _unload_current()
    print(
        f"[load_model] loading {display_name!r} (backend={entry.backend}, model_id={entry.model_id})",
        file=sys.stderr,
    )

    try:
        hf_token = resolve_hf_token(entry.backend, _DEFAULT_HF_TOKEN)
        backend, _meta = load_backend(
            entry.backend,
            model_id=entry.model_id,
            hf_token=hf_token,
            device=_DEVICE,
            extra_kwargs=entry.extra_kwargs,
        )
        backend.to(_DEVICE, dtype=torch.bfloat16)
    except Exception as exc:
        _unload_current()
        return f"로드 실패: {display_name}\n{exc}"

    _STATE["name"] = display_name
    _STATE["backend"] = backend
    return f"로드 완료: {display_name}  (backend={entry.backend}, model_id={entry.model_id})"


# ============================================================
# 2) Inference - kept independent of Gradio so it can be reused
#    behind e.g. FastAPI later.
# ============================================================

def infer(image: Image.Image | None, question: str, max_new_tokens: int) -> str:
    backend: VLMBackend | None = _STATE.get("backend")  # type: ignore[assignment]
    if backend is None:
        return "먼저 모델을 로드하세요."
    if not question or not question.strip():
        return "질문을 입력하세요."

    gen_kw = {
        "do_sample": False,  # greedy, for reproducibility
        "max_new_tokens": int(max_new_tokens),
    }
    prompt = question.strip()

    try:
        if image is None:
            generate_text = getattr(backend, "generate_text", None)
            if not callable(generate_text):
                return "이 모델은 텍스트-only 추론을 지원하지 않습니다."
            return generate_text(prompt, **gen_kw)

        return backend.generate(
            image.convert("RGB"),
            prompt,
            **gen_kw,
        )
    except Exception as exc:
        return f"추론 실패: {exc}"


# ============================================================
# 3) Eval task examples (task_examples.json)
#    Each task carries a default image + prompt + Ground Truth. Paths are
#    already pod-local (/home1/irteam/data-vol1/...), so they load directly.
# ============================================================

def _load_eval_tasks() -> tuple[dict[str, dict], list[str]]:
    """Return {display_label -> task dict} and the ordered list of labels."""
    if not _TASK_EXAMPLES_PATH.exists():
        print(f"[eval] task_examples.json not found at {_TASK_EXAMPLES_PATH}", file=sys.stderr)
        return {}, []
    with _TASK_EXAMPLES_PATH.open(encoding="utf-8") as f:
        data = json.load(f)
    tasks: dict[str, dict] = {}
    order: list[str] = []
    for t in data.get("tasks", []):
        label = f"{t.get('id')}. {t.get('name', t.get('task_key', 'task'))}"
        tasks[label] = t
        order.append(label)
    return tasks, order


_EVAL_TASKS, _EVAL_ORDER = _load_eval_tasks()


def _gt_text(task: dict) -> str:
    """Human-readable Ground Truth for the UI textbox."""
    gold = task.get("gold_answer", {}) or {}
    text = gold.get("text")
    if isinstance(text, str) and text.strip():
        return text
    # Fall back to the full gold_answer object if there is no flat `text`.
    return json.dumps(gold, ensure_ascii=False, indent=2)


def _task_info_md(task: dict) -> str:
    """Markdown summary block shown above the eval inputs."""
    media = task.get("media")
    lines = [
        f"**{task.get('name', '')}**  (`{task.get('task_key', '')}`)",
        f"- input_mode: `{task.get('input_mode', '')}`",
        f"- Task Summary: {task.get('summary', '')}",
    ]
    if media and media.get("path"):
        exists = "✅" if os.path.exists(media["path"]) else "❌ (경로 없음)"
        lines.append(f"- image: `{media['path']}` {exists}")
    elif task.get("input_mode") == "text_only":
        lines.append("- 이미지 없음 (text-only 태스크)")
    return "  \n".join(lines)


def _load_task_media(task: dict) -> Image.Image | None:
    media = task.get("media")
    if not media or media.get("type") != "image":
        return None
    path = media.get("path")
    if not path or not os.path.exists(path):
        return None
    try:
        return Image.open(path).convert("RGB")
    except Exception as exc:  # noqa: BLE001
        print(f"[eval] failed to open {path}: {exc}", file=sys.stderr)
        return None


def on_task_change(task_label: str):
    """Populate default image / prompt / GT / info when the task changes.

    Also clears any stale bbox visualization (5th output).
    """
    task = _EVAL_TASKS.get(task_label)
    if task is None:
        return None, "", "", "", None
    image = _load_task_media(task)
    prompt = task.get("prompt", "")
    gt = _gt_text(task)
    info = _task_info_md(task)
    return image, prompt, gt, info, None


# ------------------------------------------------------------
# 3b) Answer parsing + Ground-Truth comparison (auto scoring)
#     Parsing / comparison live in eval_scoring.py, which reuses the same
#     utils.py primitives as the surgical_vlm_test eval scripts.
#       - instrument localization -> parse both boxes into a 0-1000 space,
#         draw GT (green) + prediction (red), report IoU.
#       - every other task        -> canonical compare, Correct / Wrong.
# ------------------------------------------------------------


def eval_infer(
    image: Image.Image | None,
    prompt: str,
    gt: str,
    max_new_tokens: int,
    task_label: str,
):
    """Run the model, then parse + compare against GT.

    Returns (model_answer, eval_panel, bbox_visualization). The visualization is
    only produced for the instrument-localization (bbox) task; otherwise None.
    """
    answer = infer(image, prompt, max_new_tokens)
    task = _EVAL_TASKS.get(task_label) or {}
    panel, vis = eval_scoring.score_task(task, prompt or "", gt or "", answer, image)
    return answer, panel, vis


# ============================================================
# 4) UI
# ============================================================

_INITIAL_TASK = _EVAL_ORDER[0] if _EVAL_ORDER else None
if _INITIAL_TASK is not None:
    _init_img, _init_prompt, _init_gt, _init_info, _ = on_task_change(_INITIAL_TASK)
else:
    _init_img, _init_prompt, _init_gt, _init_info = None, "", "", "eval 태스크가 없습니다."

with gr.Blocks(title="Surgical VLM Demo") as demo:
    gr.Markdown("# Surgical VLM Demo")

    # --- shared model loader ---
    with gr.Row():
        model_dropdown = gr.Dropdown(choices=list(MODEL_LIST), label="모델 선택")
        load_btn = gr.Button("모델 불러오기", variant="primary")
    load_status = gr.Textbox(label="로드 상태", interactive=False)
    load_btn.click(fn=load_model, inputs=model_dropdown, outputs=load_status)

    with gr.Tabs():
        # ---------------- Infer mode ----------------
        with gr.Tab("Infer 모드"):
            gr.Markdown("외부 이미지와 프롬프트를 자유롭게 넣어 모델 답변을 확인합니다.")
            with gr.Row():
                image_input = gr.Image(type="pil", label="이미지 업로드 (선택)")
                with gr.Column():
                    question_input = gr.Textbox(label="질문", lines=3)
                    max_new_tokens_input = gr.Slider(
                        32, 1024, value=256, step=32, label="max_new_tokens"
                    )
                    submit_btn = gr.Button("질문하기", variant="primary")
                    answer_output = gr.Textbox(label="모델 답변", lines=8, interactive=False)
            submit_btn.click(
                fn=infer,
                inputs=[image_input, question_input, max_new_tokens_input],
                outputs=answer_output,
            )

        # ---------------- Eval mode ----------------
        with gr.Tab("Eval 모드"):
            gr.Markdown(
                "8개 eval 태스크 중 하나를 선택하면 기본 이미지 / 프롬프트 / Ground Truth가 "
                "자동으로 채워집니다. 세 항목 모두 편집 가능하며, 외부 이미지나 프롬프트로 "
                "교체하면 그에 맞는 GT도 직접 입력할 수 있습니다."
            )
            eval_task_dropdown = gr.Dropdown(
                choices=_EVAL_ORDER,
                value=_INITIAL_TASK,
                label="Eval Task 선택",
            )
            eval_task_info = gr.Markdown(_init_info)
            with gr.Row():
                eval_image_input = gr.Image(
                    type="pil", label="입력 이미지 (기본값 자동 로드 · 교체 가능)", value=_init_img
                )
                with gr.Column():
                    eval_prompt_input = gr.Textbox(
                        label="프롬프트 (편집 가능)", lines=8, value=_init_prompt
                    )
                    eval_gt_input = gr.Textbox(
                        label="Ground Truth (편집 가능)", lines=4, value=_init_gt
                    )
                    eval_max_new_tokens_input = gr.Slider(
                        32, 1024, value=256, step=32, label="max_new_tokens"
                    )
                    with gr.Row():
                        eval_reset_btn = gr.Button("기본값 다시 불러오기")
                        eval_submit_btn = gr.Button("평가 실행", variant="primary")
                    eval_answer_output = gr.Textbox(
                        label="모델 답변", lines=8, interactive=False
                    )
                    eval_result_output = gr.Textbox(
                        label="평가 (GT vs 파싱된 예측 · Correct/Wrong · localization은 IoU)",
                        lines=8,
                        interactive=False,
                    )
            eval_vis_output = gr.Image(
                type="pil",
                label="BBox 시각화 (GT=초록, 예측=빨강 · 0-1000 좌표계) — localization 태스크 전용",
            )

            # Task change / reset -> refill defaults.
            eval_task_dropdown.change(
                fn=on_task_change,
                inputs=eval_task_dropdown,
                outputs=[eval_image_input, eval_prompt_input, eval_gt_input,
                         eval_task_info, eval_vis_output],
            )
            eval_reset_btn.click(
                fn=on_task_change,
                inputs=eval_task_dropdown,
                outputs=[eval_image_input, eval_prompt_input, eval_gt_input,
                         eval_task_info, eval_vis_output],
            )
            eval_submit_btn.click(
                fn=eval_infer,
                inputs=[
                    eval_image_input,
                    eval_prompt_input,
                    eval_gt_input,
                    eval_max_new_tokens_input,
                    eval_task_dropdown,
                ],
                outputs=[eval_answer_output, eval_result_output, eval_vis_output],
            )

if __name__ == "__main__":
    demo.launch(share=True)
