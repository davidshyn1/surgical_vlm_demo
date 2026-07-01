"""Surgical VLM Gradio demo.

Wires model_list.MODEL_LIST (checkpoints already exercised by eval_0.sh -
eval_3.sh / eval_in-domain_*.sh) into a dropdown: pick a model, load it once,
then upload an image and ask a question. Loading and generation reuse this
repo's own backends.load_backend() / VLMBackend.generate() so behavior
matches the eval scripts exactly - this file adds no separate model code.

Run: python surgical_vlm_demo.py
Pick a GPU (masks CUDA before torch loads, same as grounding_task.sh):
  DEVICE_VISIBLE=2 python surgical_vlm_demo.py

Video tab requires torchcodec's NPP libs on the loader path - this MUST be
exported before the process starts (setting os.environ at runtime has no
effect on dlopen resolution, verified empirically):
  export LD_LIBRARY_PATH="$(python -c 'import nvidia.npp,os;print(os.path.join(os.path.dirname(nvidia.npp.__file__),"lib"))'):$LD_LIBRARY_PATH"
"""

import os

os.environ["CUDA_VISIBLE_DEVICES"] = os.environ.get("DEVICE_VISIBLE", "0")

import gc
import sys
from pathlib import Path

import gradio as gr
import torch
from PIL import Image

from backend_registry import resolve_hf_token
from backends import VLMBackend, load_backend
from model_list import MODEL_LIST
from utils import resolve_device

_SCRIPT_ROOT = Path(__file__).resolve().parent
_DEFAULT_HF_TOKEN = _SCRIPT_ROOT / ".hf_token"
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
    if image is None:
        return "이미지를 업로드하세요."
    if not question or not question.strip():
        return "질문을 입력하세요."

    try:
        return backend.generate(
            image.convert("RGB"),
            question.strip(),
            do_sample=False,  # greedy, for reproducibility
            max_new_tokens=int(max_new_tokens),
        )
    except Exception as exc:
        return f"추론 실패: {exc}"


def infer_video(video: str | None, question: str, num_frames: int, max_new_tokens: int) -> str:
    """Video Q&A - passes the video path straight to the processor's own chat
    template video handling (frame sampling happens inside transformers, not here).
    Only backends with a chat template support this (see VLMBackend.generate_video)."""
    backend: VLMBackend | None = _STATE.get("backend")  # type: ignore[assignment]
    if backend is None:
        return "먼저 모델을 로드하세요."
    if not video:
        return "비디오를 업로드하세요."
    if not question or not question.strip():
        return "질문을 입력하세요."

    try:
        return backend.generate_video(
            video,
            question.strip(),
            do_sample=False,  # greedy, for reproducibility
            num_frames=int(num_frames),
            max_new_tokens=int(max_new_tokens),
        )
    except Exception as exc:
        return f"추론 실패: {exc}"


# ============================================================
# 3) UI
# ============================================================

with gr.Blocks(title="Surgical VLM Demo") as demo:
    gr.Markdown("# Surgical VLM Demo")

    with gr.Row():
        model_dropdown = gr.Dropdown(choices=list(MODEL_LIST), label="모델 선택")
        load_btn = gr.Button("모델 불러오기", variant="primary")
    load_status = gr.Textbox(label="로드 상태", interactive=False)
    load_btn.click(fn=load_model, inputs=model_dropdown, outputs=load_status)

    with gr.Tabs():
        with gr.Tab("이미지"):
            with gr.Row():
                image_input = gr.Image(type="pil", label="이미지 업로드")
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

        with gr.Tab("비디오"):
            with gr.Row():
                video_input = gr.Video(label="비디오 업로드")
                with gr.Column():
                    video_question_input = gr.Textbox(label="질문", lines=3)
                    num_frames_input = gr.Slider(
                        4, 64, value=16, step=4, label="num_frames (샘플링 프레임 수)"
                    )
                    video_max_new_tokens_input = gr.Slider(
                        32, 1024, value=256, step=32, label="max_new_tokens"
                    )
                    video_submit_btn = gr.Button("질문하기", variant="primary")
                    video_answer_output = gr.Textbox(label="모델 답변", lines=8, interactive=False)
            video_submit_btn.click(
                fn=infer_video,
                inputs=[
                    video_input,
                    video_question_input,
                    num_frames_input,
                    video_max_new_tokens_input,
                ],
                outputs=video_answer_output,
            )

if __name__ == "__main__":
    demo.launch(share=True)
