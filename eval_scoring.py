"""Answer parsing + Ground-Truth comparison for the eval-mode demo.

Parsing mirrors the offline eval scripts under surgical_vlm_test: it reuses the
very same primitives from ``utils.py`` (``strip_lora_answer_tags`` for LoRA
``<answer>...</answer>`` extraction, ``parse_raw_bbox_xyxy`` for bounding-box
extraction, ``iou_xyxy`` for IoU) so a single-example demo scores exactly like
``grounding_task.sh``.

Two output styles:
  - Instrument localization (``bbox_xyxy_norm``): parse both GT and prediction,
    post-process every box into a 0-1000 coordinate space (models may emit
    0-1 normalized, 0-1000, or raw pixel coords), draw GT (green) + prediction
    (red) on the image, and report IoU instead of Correct/Wrong.
  - Every other task: canonicalize both sides and report Correct / Wrong.
"""

from __future__ import annotations

import re

from PIL import Image, ImageDraw

from utils import (  # same module the eval scripts use
    iou_xyxy,
    parse_raw_bbox_xyxy,
    strip_lora_answer_tags,
)

# Every bounding box (GT + prediction) is expressed in this square coord space.
BBOX_SPACE = 1000.0

# GT (green) vs. model prediction (red).
_GT_COLOR = (0, 200, 0)
_PRED_COLOR = (255, 40, 40)


# ---------------------------------------------------------------------------
# shared canonicalization (mirrors surgical_vlm_test `_canonical`)
# ---------------------------------------------------------------------------

def _canonical(s: str | None) -> str:
    t = (s or "").strip().lower()
    t = re.sub(r"[\s/\-]+", "_", t)
    t = re.sub(r"[^a-z0-9_]+", "", t)
    return t.strip("_")


# ---------------------------------------------------------------------------
# bounding box: parse -> 0-1000 -> IoU / visualization
# ---------------------------------------------------------------------------

def bbox_to_1000(
    raw: tuple[float, float, float, float] | list[float] | None,
    *,
    image_width: int | None = None,
    image_height: int | None = None,
) -> list[float] | None:
    """Post-process an xyxy box (any convention) into the 0-1000 space.

    - max |v| <= 1        -> treated as [0,1] normalized  -> x1000
    - 1 < max |v| <= 1000 -> already 0-1000               -> kept
    - max |v| > 1000      -> raw pixels -> normalized by image size -> x1000
    """
    if raw is None:
        return None
    vals = [float(v) for v in raw]
    m = max(abs(v) for v in vals)
    if m <= 1.0:
        box = [v * BBOX_SPACE for v in vals]
    elif m <= BBOX_SPACE + 1e-6:
        box = vals
    elif image_width and image_height:
        w, h = max(1, int(image_width)), max(1, int(image_height))
        box = [
            vals[0] / w * BBOX_SPACE,
            vals[1] / h * BBOX_SPACE,
            vals[2] / w * BBOX_SPACE,
            vals[3] / h * BBOX_SPACE,
        ]
    else:
        # Unknown large coords, no image size: fall back to the larger extent.
        scale = m
        box = [v / scale * BBOX_SPACE for v in vals]
    xs = sorted((box[0], box[2]))
    ys = sorted((box[1], box[3]))
    return [
        min(max(0.0, xs[0]), BBOX_SPACE),
        min(max(0.0, ys[0]), BBOX_SPACE),
        min(max(0.0, xs[1]), BBOX_SPACE),
        min(max(0.0, ys[1]), BBOX_SPACE),
    ]


def parse_bbox_1000(
    text: str,
    *,
    image_width: int | None = None,
    image_height: int | None = None,
) -> list[float] | None:
    """Extract an xyxy box from free text and return it in the 0-1000 space."""
    cleaned = strip_lora_answer_tags(text)
    if re.search(r"\bnot\s+present\b", cleaned, re.IGNORECASE):
        return None
    raw = parse_raw_bbox_xyxy(cleaned)
    if raw is None:
        return None
    return bbox_to_1000(raw, image_width=image_width, image_height=image_height)


def _fmt_box(box: list[float] | None) -> str:
    if not box:
        return "(no bbox / not present)"
    return "[" + ", ".join(f"{v:.1f}" for v in box) + "]"


def draw_boxes_1000(
    image: Image.Image | None,
    gt_box: list[float] | None,
    pred_box: list[float] | None,
) -> Image.Image | None:
    """Draw GT (green) + prediction (red) 0-1000 boxes onto the image."""
    if image is None:
        return None
    im = image.convert("RGB").copy()
    w, h = im.size
    draw = ImageDraw.Draw(im)
    lw = max(2, round(min(w, h) / 200))

    def to_px(b: list[float]) -> list[float]:
        return [b[0] / BBOX_SPACE * w, b[1] / BBOX_SPACE * h,
                b[2] / BBOX_SPACE * w, b[3] / BBOX_SPACE * h]

    if gt_box:
        draw.rectangle(to_px(gt_box), outline=_GT_COLOR, width=lw)
        draw.text((to_px(gt_box)[0] + 2, to_px(gt_box)[1] + 2), "GT", fill=_GT_COLOR)
    if pred_box:
        draw.rectangle(to_px(pred_box), outline=_PRED_COLOR, width=lw)
        draw.text((to_px(pred_box)[0] + 2, max(0, to_px(pred_box)[1] - 12)),
                  "Pred", fill=_PRED_COLOR)
    return im


# ---------------------------------------------------------------------------
# non-bbox parsers (canonical comparison, Correct/Wrong)
# ---------------------------------------------------------------------------

_ANGLE_TRIPLET_RE = re.compile(
    r"<\s*([^,<]+?)\s*,\s*([^,<]+?)\s*,\s*([^>]+?)\s*>", re.IGNORECASE
)


def _mcq_option_map(prompt: str) -> dict[str, str]:
    """Build {LETTER -> canonical(display name)} from 'A. Name' prompt lines."""
    out: dict[str, str] = {}
    for line in (prompt or "").splitlines():
        m = re.match(r"^\s*([A-Za-z])[.)]\s*(.+?)\s*$", line)
        if m:
            out[m.group(1).upper()] = _canonical(m.group(2))
    return out


def _norm_mcq(text: str, prompt: str) -> str:
    """Map an MCQ / action-name answer to a canonical option id.

    Prefers an explicit option letter, else matches the display-name text.
    Works for both 'B' and 'Calot Triangle Dissection' style answers.
    """
    raw = strip_lora_answer_tags(text)
    omap = _mcq_option_map(prompt)
    for m in re.finditer(r"\b([A-Za-z])\b", raw):
        letter = m.group(1).upper()
        if letter in omap:
            return omap[letter]
    craw = _canonical(raw)
    if craw:
        for name in omap.values():
            if name and (name in craw or craw in name):
                return name
    return craw


def _prompt_label_options(prompt: str) -> set[str]:
    """Canonical option vocabulary parsed from the prompt (for label filtering)."""
    opts: set[str] = set()
    for m in re.finditer(
        r"(?:options?(?:\s+are)?|instrument|verb|target)\s*[:\-]\s*(.+)",
        prompt or "",
        re.IGNORECASE,
    ):
        for tok in re.split(r"[,\n;]+", m.group(1)):
            c = _canonical(tok)
            if c:
                opts.add(c)
    return opts


def _norm_labels(text: str, options: set[str]) -> frozenset[str]:
    raw = strip_lora_answer_tags(text)
    out: set[str] = set()
    for part in re.split(r"[,;\n/]+", raw):
        s = re.sub(r"^[-*•]\s*", "", part.strip())
        s = re.sub(r"^\d+[.)]\s*", "", s).strip()
        c = _canonical(s)
        if not c:
            continue
        if options and c not in options:
            continue
        out.add(c)
    return frozenset(out)


def _norm_triplets(text: str) -> frozenset[tuple[str, str, str]]:
    raw = strip_lora_answer_tags(text)
    out: set[tuple[str, str, str]] = set()
    for m in _ANGLE_TRIPLET_RE.finditer(raw):
        out.add((_canonical(m.group(1)), _canonical(m.group(2)), _canonical(m.group(3))))
    return frozenset(out)


def _norm_cvs(text: str) -> dict[str, str]:
    raw = strip_lora_answer_tags(text)
    out: dict[str, str] = {}
    for cid in ("c1", "c2", "c3"):
        m = re.search(rf"{cid}\s*[:=\-]?\s*(yes|no)", raw, re.IGNORECASE)
        if m:
            out[cid] = m.group(1).lower()
    return out


def _fmt_triplets(s: frozenset[tuple[str, str, str]]) -> str:
    return ", ".join("<" + ", ".join(t) + ">" for t in sorted(s)) or "(none)"


# ---------------------------------------------------------------------------
# top-level dispatch
# ---------------------------------------------------------------------------

def score_task(
    task: dict,
    prompt: str,
    gt_text: str,
    model_answer: str,
    image: Image.Image | None,
) -> tuple[str, Image.Image | None]:
    """Return (eval_panel_text, annotated_image_or_None).

    GT is always taken from ``gt_text`` (the editable GT textbox) so user edits
    are respected; both sides are parsed with the same task parser.
    """
    gold = (task.get("gold_answer") or {}) if isinstance(task, dict) else {}
    fmt = gold.get("format")

    # -- Instrument localization: IoU + visualization, 0-1000 space --
    if fmt == "bbox_xyxy_norm":
        w = h = None
        if image is not None:
            w, h = image.size
        gt_box = parse_bbox_1000(gt_text, image_width=w, image_height=h)
        pred_box = parse_bbox_1000(model_answer, image_width=w, image_height=h)
        vis = draw_boxes_1000(image, gt_box, pred_box)
        if gt_box and pred_box:
            iou = iou_xyxy(tuple(gt_box), tuple(pred_box))
            iou_line = f"{iou:.4f}"
        else:
            iou_line = "N/A (bbox 파싱 실패 또는 not present)"
        panel = (
            "[Ground Truth bbox · 0-1000]\n"
            f"{_fmt_box(gt_box)}\n\n"
            "[Parsed Prediction bbox · 0-1000]\n"
            f"{_fmt_box(pred_box)}\n\n"
            "[IoU]\n"
            f"{iou_line}"
        )
        return panel, vis

    # -- Classification / text tasks: Correct / Wrong --
    if fmt == "triplet":
        p, g = _norm_triplets(model_answer), _norm_triplets(gt_text)
        pred_disp, gt_disp = _fmt_triplets(p), _fmt_triplets(g)
        ok = bool(g) and p == g
    elif fmt in ("comma_separated_labels", "comma_separated_keywords"):
        opts = _prompt_label_options(prompt)
        p, g = _norm_labels(model_answer, opts), _norm_labels(gt_text, opts)
        pred_disp = ", ".join(sorted(p)) or "(none)"
        gt_disp = ", ".join(sorted(g)) or "(none)"
        ok = bool(g) and p == g
    elif fmt == "cvs_yes_no":
        p, g = _norm_cvs(model_answer), _norm_cvs(gt_text)
        pred_disp = ", ".join(f"{k.upper()}: {p.get(k, '?')}" for k in ("c1", "c2", "c3"))
        gt_disp = ", ".join(f"{k.upper()}: {g.get(k, '?')}" for k in ("c1", "c2", "c3"))
        ok = len(g) == 3 and p == g
    elif fmt in ("mcq_letter", "action_name"):
        p, g = _norm_mcq(model_answer, prompt), _norm_mcq(gt_text, prompt)
        pred_disp = p or "(parse 실패)"
        gt_disp = g or gt_text
        ok = bool(g) and p == g
    else:
        panel = (
            "[Ground Truth]\n"
            f"{(gt_text or '').strip() or '(GT 없음)'}\n\n"
            "[Model Answer]\n"
            f"{(model_answer or '').strip()[:400] or '(empty)'}\n\n"
            "[Result]\nN/A (수동 확인 필요)"
        )
        return panel, None

    verdict = "Correct" if ok else "Wrong"
    panel = (
        "[Ground Truth]\n"
        f"{gt_disp}\n\n"
        "[Parsed Prediction]\n"
        f"{pred_disp}\n\n"
        "[Result]\n"
        f"{verdict}"
    )
    return panel, None
