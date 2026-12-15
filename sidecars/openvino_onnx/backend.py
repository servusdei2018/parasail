"""Model backend layer for the OpenVINO/ONNX sidecar."""

import json
import math
import re
from bisect import bisect_left
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

import numpy as np
from PIL import Image as PilImage

DEFAULT_PLANNER_MODEL = "OpenVINO/LFM3-1.7B-int4-ov"
DEFAULT_D1_MODEL = "LiquidAI/d1-2B-ONNX"
DECODER_FILE = "decoder_q4f16.onnx"
VISION_FILE = "vision_encoder_fp16.onnx"
SET_SIZE = 16
PATCH_SIZE = 16
MERGE_SIZE = 2
PATCH_DIM = 3 * 2 * PATCH_SIZE * PATCH_SIZE
VISION_MAX_PIXELS = 1_638_400
MIN_PIXELS = 65_536
MAX_PIXELS = 16_777_216
BOX_EDGES = ("top", "bottom", "left", "right")
THOUSANDTH_VALUES = tuple(i * 0.001 for i in range(999)) + (0.999,)
LEAD = "<think></think>"
IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
BREAK = "\u200b"


class Backend(Protocol):
    """The surface the server needs from a model backend."""

    status: str
    load_error: str | None
    planner_model_id: str
    d1_model_id: str

    @property
    def models_loaded(self) -> list[str]:
        """Model identifiers that finished loading, in load order."""

    @property
    def supports_box(self) -> bool:
        """Whether the d1 sessions are loaded."""

    @property
    def planner_loaded(self) -> bool:
        """Whether the planner pipeline finished loading."""

    @property
    def d1_loaded(self) -> bool:
        """Whether the d1 sessions finished loading."""

    def load_all(self, planner_model: str, d1_model: str) -> None:
        """Load the planner pipeline, then the d1 sessions, recording status."""

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float | None,
        max_tokens: int | None,
        json_schema: dict[str, Any] | None,
    ) -> tuple[str, int, int, str | None]:
        """Generate one completion from normalized text messages."""

    def system_one(
        self, image: PilImage.Image, native_questions: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Answer a batch of native questions over one image in one call."""


class TokenizerLike(Protocol):
    """Text encoding with offsets, as the packing code needs it."""

    bos_text: str
    pad_token_id: int
    specials: tuple[str, ...]

    def encode(self, text: str) -> list[int]:
        """Token ids for ``text`` with no added special tokens."""

    def encode_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        """Token ids plus each token's character offsets in ``text``."""


class TokenizersTokenizer:
    """TokenizerLike over a ``tokenizers`` tokenizer.json file."""

    def __init__(
        self,
        tokenizer: Any,
        *,
        bos_text: str,
        pad_token_id: int,
        specials: tuple[str, ...],
    ) -> None:
        self._tokenizer = tokenizer
        self.bos_text = bos_text
        self.pad_token_id = pad_token_id
        self.specials = specials

    @classmethod
    def from_file(cls, model_dir: Path) -> TokenizersTokenizer:
        from tokenizers import Tokenizer

        path = model_dir / "tokenizer.json"
        if not path.is_file():
            raise FileNotFoundError(f"missing tokenizer.json under {model_dir}")
        tokenizer = Tokenizer.from_file(str(path))
        config: dict[str, Any] = {}
        config_path = model_dir / "tokenizer_config.json"
        if config_path.is_file():
            config = json.loads(config_path.read_text())
        bos_text = str(config.get("bos_token") or "")
        if not bos_text and tokenizer.token_to_id("<|startoftext|>") is not None:
            bos_text = "<|startoftext|>"
        pad_text = str(config.get("pad_token") or "<|pad|>")
        pad_token_id = tokenizer.token_to_id(pad_text)
        specials: tuple[str, ...] = ()
        raw = json.loads(path.read_text())
        added = raw.get("added_tokens")
        if isinstance(added, list):
            specials = tuple(
                str(entry["content"])
                for entry in added
                if isinstance(entry, dict) and entry.get("special") and "content" in entry
            )
        return cls(
            tokenizer,
            bos_text=bos_text,
            pad_token_id=int(pad_token_id) if pad_token_id is not None else 0,
            specials=specials,
        )

    def encode(self, text: str) -> list[int]:
        return list(self._tokenizer.encode(text, add_special_tokens=False).ids)

    def encode_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        encoded = self._tokenizer.encode(text, add_special_tokens=False)
        return list(encoded.ids), [tuple(pair) for pair in encoded.offsets]


def resolve_model_dir(value: str, download: Callable[[str], str] | None = None) -> Path:
    """A local directory used as-is, otherwise a Hub snapshot path."""
    path = Path(value)
    if path.is_dir():
        return path
    if download is None:
        from huggingface_hub import snapshot_download

        download = snapshot_download
    return Path(download(value))


def find_model_file(model_dir: Path, filename: str) -> Path | None:
    """``filename`` at the model root or under its ``onnx/`` subfolder."""
    for candidate in (model_dir / filename, model_dir / "onnx" / filename):
        if candidate.is_file():
            return candidate
    return None


def provider_list(device: str, available: Sequence[str]) -> list[Any]:
    """ORT providers for a device string, restricted to registered providers."""
    present = set(available)
    cpu = "CPUExecutionProvider"
    wanted = (device or "AUTO").strip().upper()
    out: list[Any] = []

    def openvino(kind: str) -> None:
        if "OpenVINOExecutionProvider" in present:
            out.append(("OpenVINOExecutionProvider", {"device_type": kind}))

    if wanted == "NPU":
        openvino("NPU")
    elif wanted == "GPU":
        openvino("GPU")
        for name in ("DmlExecutionProvider", "CUDAExecutionProvider"):
            if name in present:
                out.append(name)
    elif wanted != "CPU":
        openvino("AUTO")
    if cpu in present:
        out.append(cpu)
    return out or [cpu]


@dataclass(frozen=True)
class Calibration:
    """Temperatures and probability tables from calibration.json."""

    temperatures: dict[str, float] = field(default_factory=dict)
    default: float = 1.0
    tables: dict[str, list[list[float]]] = field(default_factory=dict)

    @classmethod
    def load(cls, path: Path) -> Calibration:
        raw = json.loads(path.read_text())
        return cls(
            temperatures={str(k): float(v) for k, v in (raw.get("temperatures") or {}).items()},
            default=float(raw.get("default", 1.0)),
            tables={
                str(k): [[float(pair[0]), float(pair[1])] for pair in knots]
                for k, knots in (raw.get("tables") or {}).items()
            },
        )

    def temperature(self, kind: str, count: int) -> float:
        if kind == "noul":
            bucket = "noul"
        elif kind == "score":
            bucket = f"score:{count}"
        elif count <= 3:
            bucket = "choice:small"
        elif count <= 8:
            bucket = "choice:mid"
        elif count <= 26:
            bucket = "choice:large"
        else:
            bucket = "choice:inventory"
        return self.temperatures.get(bucket, self.default)

    def through(self, name: str, value: float) -> float:
        knots = self.tables.get(name)
        if not knots:
            return value
        index = bisect_left([pair[0] for pair in knots], value)
        if index == 0:
            return knots[0][1]
        if index == len(knots):
            return knots[-1][1]
        (a, pa), (b, pb) = knots[index - 1], knots[index]
        if b == a:
            return pb
        return pa + (value - a) * (pb - pa) / (b - a)


@dataclass(frozen=True)
class ReadoutTables:
    """Token groups the readout scores, built once from the tokenizer."""

    yes_ids: tuple[int, ...]
    no_ids: tuple[int, ...]
    number_groups: tuple[tuple[int, ...], ...]


def _single_ids(tokenizer: TokenizerLike, texts: Sequence[str]) -> tuple[int, ...]:
    seen: dict[int, None] = {}
    for text in texts:
        ids = tokenizer.encode(text)
        if len(ids) == 1 and ids[0] not in seen:
            seen[ids[0]] = None
    return tuple(seen)


def build_readout_tables(tokenizer: TokenizerLike) -> ReadoutTables:
    yes = _single_ids(tokenizer, ("yes", "Yes", "YES"))
    no = _single_ids(tokenizer, ("no", "No", "NO"))
    if not yes or not no:
        raise RuntimeError("tokenizer has no single-token yes/no forms")
    groups: list[tuple[int, ...]] = []
    for number in range(1000):
        group = _single_ids(tokenizer, (str(number), f" {number}"))
        plain = tokenizer.encode(str(number))
        if len(plain) != 1:
            raise RuntimeError("tokenizer lacks single-token thousandths for box edges")
        groups.append(group)
    return ReadoutTables(yes_ids=yes, no_ids=no, number_groups=tuple(groups))


@dataclass(frozen=True)
class QuestionSpec:
    """One typed question in backend-internal form."""

    kind: str
    instructions: str
    noul_criteria: Mapping[str, Any] | None = None
    choice_labels: tuple[str, ...] = ()
    choice_descriptions: tuple[str | None, ...] = ()
    score_levels: tuple[str, ...] = ()

    @classmethod
    def from_native(cls, question: Mapping[str, Any]) -> QuestionSpec:
        kind = str(question["type"])
        instructions = str(question["instructions"])
        if kind == "noul":
            criteria = question.get("criteria")
            return cls(
                kind,
                instructions,
                noul_criteria=criteria if isinstance(criteria, Mapping) else None,
            )
        if kind == "choice":
            criteria = question["criteria"]
            labels = tuple(str(label) for label in criteria)
            descriptions = tuple(criteria[label] for label in labels)
            return cls(
                kind,
                instructions,
                choice_labels=labels,
                choice_descriptions=descriptions,
            )
        if kind == "score":
            return cls(
                kind, instructions, score_levels=tuple(str(level) for level in question["criteria"])
            )
        return cls(kind, instructions)

    @property
    def slot_count(self) -> int:
        return 5 if self.kind == "box" else 1


def plain(text: str, tokenizer: TokenizerLike) -> str:
    """User text with special-token spellings broken so they tokenize as plain text."""
    if not tokenizer.specials:
        return text
    names = sorted((name for name in tokenizer.specials if len(name) > 1), key=len, reverse=True)
    if not names:
        return text
    pattern = re.compile("|".join(map(re.escape, names)))
    return pattern.sub(lambda match: match.group(0)[0] + BREAK + match.group(0)[1:], text)


_LETTERS = tuple(chr(ord("A") + i) for i in range(26))


def _option_codes(labels: Sequence[str]) -> list[str]:
    labs = [str(label).strip() for label in labels]
    if labs and all(len(label) == 1 and label.isalpha() for label in labs):
        return labs
    if len(labs) <= 26:
        return list(_LETTERS[: len(labs)])
    return (list(_LETTERS) + [first + second for first in _LETTERS for second in _LETTERS])[
        : len(labs)
    ]


def _fallback_pool() -> list[str]:
    pool: list[str] = []
    pool.extend(_LETTERS)
    pool.extend(f"{i:02d}" for i in range(100))
    pool.extend(chr(c) for c in range(ord("a"), ord("z") + 1))
    pool.extend(f"#{i}" for i in range(200))
    pool.extend(first + second for first in _LETTERS for second in _LETTERS)
    return pool


def choice_groups(labels: Sequence[str], tokenizer: TokenizerLike) -> list[list[int]]:
    """One token group per choice label: its code, plus a spaced form when single."""
    used: set[int] = set()
    groups: list[list[int]] = []

    def take(code: str) -> bool:
        ids = tokenizer.encode(code)
        if len(ids) != 1 or ids[0] in used:
            return False
        used.add(ids[0])
        extra = [tid for tid in _single_ids(tokenizer, (f" {code}",)) if tid != ids[0]]
        groups.append([ids[0], *extra])
        return True

    pool = _fallback_pool()
    for code in _option_codes(labels):
        if take(code):
            continue
        for candidate in pool:
            if take(candidate):
                break
        else:
            raise RuntimeError("no single-token alias left for the choice options")
    return groups


def question_block(spec: QuestionSpec) -> str:
    if spec.kind == "box":
        legend = (
            "Each edge is a number from 0 to 999, in thousandths of the picture: "
            "top and bottom from its top edge, left and right from its left edge."
        )
        return (
            f"{spec.instructions}\n\nPresence is yes or no. {legend} "
            "Reply with yes or no at present, then one number at top, bottom, left and right."
        )
    if spec.kind == "noul":
        extra = ""
        if spec.noul_criteria:
            extra = (
                f"\nYes: {spec.noul_criteria.get('true')}\nNo: {spec.noul_criteria.get('false')}"
            )
        return f"{spec.instructions}{extra}\n\nReply with yes or no only."
    if spec.kind == "choice":
        lines = []
        for code, label, description in zip(
            _option_codes(spec.choice_labels),
            spec.choice_labels,
            spec.choice_descriptions,
            strict=True,
        ):
            lines.append(f"{code} {description or label.replace('_', ' ')}")
        joined = "\n".join(lines)
        return f"{spec.instructions}\n\nOptions:\n{joined}\n\nReply with the option code only."
    legend = "\n".join(f"{i} {name}" for i, name in enumerate(spec.score_levels))
    return (
        f"{spec.instructions}\n\n{legend}\n\n"
        f"Reply with a single digit 0-{len(spec.score_levels) - 1} only."
    )


def _marked_suffix(
    body: str, names: Sequence[str], tokenizer: TokenizerLike
) -> tuple[str, list[int]]:
    text = f"{plain(body, tokenizer)}{IM_END}\n{IM_START}assistant\n{LEAD}"
    ends: list[int] = []
    for i, name in enumerate(names):
        text += ("\n" if i else "") + plain(name, tokenizer) + ":"
        ends.append(len(text))
    ids, offsets = tokenizer.encode_offsets(text)
    slots: list[int] = []
    for chars in ends:
        matching = [at for at, (start, stop) in enumerate(offsets) if start <= chars - 1 < stop]
        if len(matching) != 1:
            raise ValueError("a slot marker has no exact colon token position")
        slots.append(matching[0] - len(ids) + 1)
    return text, slots


def suffix_layout(spec: QuestionSpec, tokenizer: TokenizerLike) -> tuple[str, list[int]]:
    """A question's suffix text and its answer-slot offsets from its last token."""
    body = question_block(spec)
    if spec.kind == "box":
        return _marked_suffix(body, ("present", *BOX_EDGES), tokenizer)
    text = f"{plain(body, tokenizer)}{IM_END}\n{IM_START}assistant\n{LEAD}"
    return text, [0]


def prefix_text(tokenizer: TokenizerLike, num_image_tokens: int) -> str:
    markup = "<|vision_start|>" + "<|image|>" * num_image_tokens + "<|vision_end|>"
    return f"{tokenizer.bos_text}{IM_START}user\n{markup}"


@dataclass(frozen=True)
class PackedQuestions:
    """One packed decoder row and where its answer slots fall."""

    input_ids: np.ndarray
    attention_mask: np.ndarray
    position_ids: np.ndarray
    question_ids: np.ndarray
    slot_positions: np.ndarray
    slot_questions: tuple[int, ...]


def pack_questions(
    specs: Sequence[QuestionSpec],
    tokenizer: TokenizerLike,
    num_image_tokens: int,
) -> PackedQuestions:
    """Pack up to SET_SIZE questions after the shared image prefix."""
    if not specs:
        raise ValueError("a question set cannot be empty")
    prefix = prefix_text(tokenizer, num_image_tokens)
    suffixes: list[str] = []
    layouts: list[list[int]] = []
    for spec in specs:
        text, slots = suffix_layout(spec, tokenizer)
        suffixes.append(text)
        layouts.append(slots)
    ids = tokenizer.encode(prefix + suffixes[0])
    state_len = len(ids) - len(tokenizer.encode(suffixes[0]))
    question: list[int] = [-1] * state_len + [1] * (len(ids) - state_len)
    ends: list[list[int]] = [[len(ids) - 1 + offset for offset in layouts[0]]]
    for index, suffix in enumerate(suffixes[1:], start=2):
        own = tokenizer.encode(suffix)
        ids += own
        question += [index] * len(own)
        ends.append([len(ids) - 1 + offset for offset in layouts[index - 1]])
    flat = [position for group in ends for position in group]
    slot_questions = tuple(index for index, group in enumerate(ends) for _ in group)
    total = len(ids)
    return PackedQuestions(
        input_ids=np.asarray([ids], dtype=np.int64),
        attention_mask=np.ones((1, total), dtype=np.int64),
        position_ids=np.arange(total, dtype=np.int64)[None, :],
        question_ids=np.asarray([question], dtype=np.int64),
        slot_positions=np.asarray(flat, dtype=np.int64),
        slot_questions=slot_questions,
    )


def smart_resize(
    height: int,
    width: int,
    *,
    factor: int = 32,
    min_pixels: int = MIN_PIXELS,
    max_pixels: int = MAX_PIXELS,
) -> tuple[int, int]:
    """Resize target dimensions rounded to a multiple of ``factor``."""
    if max(height, width) / min(height, width) > 200:
        raise ValueError("absolute aspect ratio must be smaller than 200")
    h_bar = round(height / factor) * factor
    w_bar = round(width / factor) * factor
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = math.ceil(height * beta / factor) * factor
        w_bar = math.ceil(width * beta / factor) * factor
    return h_bar, w_bar


def resized_image(image: PilImage.Image) -> PilImage.Image:
    """Cap the picture budget, then the processor's smart resize."""
    image = image.convert("RGB")
    width, height = image.size
    if width * height > VISION_MAX_PIXELS:
        scale = math.sqrt(VISION_MAX_PIXELS / (width * height))
        image = image.resize(
            (max(1, int(width * scale)), max(1, int(height * scale))),
            PilImage.Resampling.BICUBIC,
        )
        width, height = image.size
    target_h, target_w = smart_resize(height, width)
    if (target_h, target_w) != (height, width):
        image = image.resize((target_w, target_h), PilImage.Resampling.BICUBIC)
    return image


def patchify(normalized: np.ndarray) -> np.ndarray:
    """Normalized [3, H, W] to [grid_h/2, grid_w/2, 2, 2, 1536] blocks."""
    if normalized.ndim != 3 or normalized.shape[0] != 3:
        raise ValueError(f"expected a [3, H, W] array, got {normalized.shape}")
    _, height, width = normalized.shape
    if height % (PATCH_SIZE * MERGE_SIZE) or width % (PATCH_SIZE * MERGE_SIZE):
        raise ValueError("image dimensions must be multiples of 32")
    grid_h, grid_w = height // PATCH_SIZE, width // PATCH_SIZE
    blocks_h, blocks_w = grid_h // MERGE_SIZE, grid_w // MERGE_SIZE
    x = normalized.reshape(3, blocks_h, MERGE_SIZE, PATCH_SIZE, blocks_w, MERGE_SIZE, PATCH_SIZE)
    x = x.transpose(1, 4, 2, 5, 0, 3, 6)
    doubled = np.stack([x, x], axis=-3)
    return np.ascontiguousarray(
        doubled.reshape(blocks_h, blocks_w, MERGE_SIZE, MERGE_SIZE, PATCH_DIM),
        dtype=np.float32,
    )


def pixel_values_for_image(image: PilImage.Image) -> tuple[np.ndarray, int]:
    """The vision encoder input blocks and the image placeholder count."""
    resized = resized_image(image)
    pixels = np.asarray(resized, dtype=np.float32)
    normalized = ((pixels / 255.0 - 0.5) / 0.5).transpose(2, 0, 1)
    blocks = patchify(normalized)
    num_tokens = blocks.shape[0] * blocks.shape[1]
    return blocks, num_tokens


def option_probs(
    row: Sequence[float], groups: Sequence[Sequence[int]], temperature: float
) -> list[float]:
    """Softmax over each group's best-scoring token, temperature-scaled."""
    scores = [max(float(row[token]) for token in group) / temperature for group in groups]
    peak = max(scores)
    exps = [math.exp(score - peak) for score in scores]
    total = sum(exps)
    return [value / total for value in exps]


def median_level(probs: Sequence[float]) -> int:
    """First level whose cumulative probability reaches one half."""
    total = sum(probs) or 1.0
    mass = 0.0
    for index, prob in enumerate(probs):
        mass += prob / total
        if mass >= 0.5:
            return index
    return len(probs) - 1


def _ordered_pair(a: float, b: float) -> tuple[float, float]:
    if a < b:
        return a, b
    half = 0.0005
    middle = min(1 - half, max(half, (a + b) / 2))
    return middle - half, middle + half


def _rectangle(edges: Sequence[float]) -> dict[str, float]:
    top, bottom = _ordered_pair(edges[0], edges[1])
    left, right = _ordered_pair(edges[2], edges[3])
    return {"top": top, "bottom": bottom, "left": left, "right": right}


def _iou(a: Mapping[str, float], b: Mapping[str, float]) -> float:
    overlap = max(0.0, min(a["bottom"], b["bottom"]) - max(a["top"], b["top"])) * max(
        0.0, min(a["right"], b["right"]) - max(a["left"], b["left"])
    )
    area_a = (a["bottom"] - a["top"]) * (a["right"] - a["left"])
    area_b = (b["bottom"] - b["top"]) * (b["right"] - b["left"])
    union = area_a + area_b - overlap
    return overlap / union if union > 0 else 0.0


@lru_cache(maxsize=1)
def _halton_samples() -> tuple[tuple[float, ...], ...]:
    def radical_inverse(i: int, base: int) -> float:
        value, scale = 0.0, 1.0
        while i:
            i, digit = divmod(i, base)
            scale /= base
            value += digit * scale
        return value

    return tuple(tuple(radical_inverse(i, base) for base in (2, 3, 5, 7)) for i in range(1, 513))


def _edge_median(probs: Sequence[float]) -> float:
    total = math.fsum(probs)
    mass = 0.0
    for value, prob in zip(THOUSANDTH_VALUES, probs, strict=True):
        mass += prob / total
        if mass >= 0.5:
            return value
    return THOUSANDTH_VALUES[-1]


def _box_confidence(edge_probs: Sequence[Sequence[float]], box: Mapping[str, float]) -> float:
    cdfs: list[list[float]] = []
    for row in edge_probs:
        total = math.fsum(row)
        running = 0.0
        cdf = []
        for prob in row:
            running += prob / total
            cdf.append(running)
        cdfs.append(cdf)
    hits = 0
    for point in _halton_samples():
        edges = [
            THOUSANDTH_VALUES[min(len(THOUSANDTH_VALUES) - 1, bisect_left(cdf, u))]
            for cdf, u in zip(cdfs, point, strict=True)
        ]
        if _iou(_rectangle(edges), box) >= 0.5:
            hits += 1
    return hits / len(_halton_samples())


def box_answer(
    presence: Sequence[float],
    edge_probs: Sequence[Sequence[float]],
    calibration: Calibration,
) -> dict[str, Any]:
    """Native box result: calibrated presence, median edges, sampled confidence."""
    found = calibration.through("found:box", float(presence[0]))
    if found < 0.5:
        return {"type": "box", "box": None, "found": found, "confidence": 0.0}
    box = _rectangle([_edge_median(row) for row in edge_probs])
    return {
        "type": "box",
        "box": box,
        "found": found,
        "confidence": calibration.through("box", _box_confidence(edge_probs, box)),
    }


def readout_question(
    spec: QuestionSpec,
    rows: np.ndarray,
    tokenizer: TokenizerLike,
    tables: ReadoutTables,
    calibration: Calibration,
) -> dict[str, Any]:
    """One native-shaped result from the question's slot logit rows."""
    if spec.kind == "noul":
        probs = option_probs(
            rows[0], [tables.yes_ids, tables.no_ids], calibration.temperature("noul", 2)
        )
        return {"type": "noul", "noul": probs[0]}
    if spec.kind == "choice":
        probs = option_probs(
            rows[0],
            choice_groups(spec.choice_labels, tokenizer),
            calibration.temperature("choice", len(spec.choice_labels)),
        )
        pick = max(range(len(probs)), key=probs.__getitem__)
        return {
            "type": "choice",
            "choice": spec.choice_labels[pick],
            "confidence": probs[pick],
            "probabilities": dict(zip(spec.choice_labels, probs, strict=True)),
        }
    if spec.kind == "score":
        groups = [_single_ids(tokenizer, (str(i),)) for i in range(len(spec.score_levels))]
        if any(not group for group in groups):
            raise RuntimeError("score levels need single-token digits")
        probs = option_probs(
            rows[0], groups, calibration.temperature("score", len(spec.score_levels))
        )
        level = median_level(probs)
        return {
            "type": "score",
            "score": float(level),
            "confidence": max(probs),
            "probabilities": {str(i): prob for i, prob in enumerate(probs)},
            "legend": {str(i): text for i, text in enumerate(spec.score_levels)},
        }
    presence = option_probs(rows[0], [tables.yes_ids, tables.no_ids], 1.0)
    edge_probs = [option_probs(rows[i + 1], tables.number_groups, 1.0) for i in range(4)]
    return box_answer(presence, edge_probs, calibration)


def _session_output(session: Any, inputs: dict[str, Any], name: str, index: int) -> Any:
    outputs = session.run(None, inputs)
    get_outputs = getattr(session, "get_outputs", None)
    if callable(get_outputs):
        try:
            names = [str(entry.name) for entry in get_outputs()]
        except Exception:  # noqa: BLE001 - fall back to graph output order
            names = []
        if name in names:
            return outputs[names.index(name)]
    return outputs[index]


@dataclass(frozen=True)
class D1Runner:
    """The d1 pieces a systemone call needs."""

    tokenizer: TokenizerLike
    tables: ReadoutTables
    calibration: Calibration
    vision_session: Any
    decoder_session: Any

    def run(
        self, image: PilImage.Image, native_questions: Sequence[Mapping[str, Any]]
    ) -> list[dict[str, Any]]:
        """Vision session, then packed decoder chunks, then per-question readout."""
        specs = [QuestionSpec.from_native(question) for question in native_questions]
        pixels, num_image_tokens = pixel_values_for_image(image)
        image_features = np.asarray(
            _session_output(self.vision_session, {"pixel_values": pixels}, "image_features", 0),
            dtype=np.float32,
        )
        empty_video = np.empty((0, image_features.shape[1]), dtype=np.float32)
        results: list[dict[str, Any] | None] = [None] * len(specs)
        for start in range(0, len(specs), SET_SIZE):
            chunk = specs[start : start + SET_SIZE]
            packed = pack_questions(chunk, self.tokenizer, num_image_tokens)
            inputs = {
                "input_ids": packed.input_ids,
                "attention_mask": packed.attention_mask,
                "position_ids": packed.position_ids,
                "image_features": image_features,
                "video_features": empty_video,
                "question_ids": packed.question_ids,
                "slot_positions": packed.slot_positions,
            }
            logits = np.asarray(
                _session_output(self.decoder_session, inputs, "logits", 0), dtype=np.float64
            )
            cursor = 0
            for offset, spec in enumerate(chunk):
                rows = logits[cursor : cursor + spec.slot_count]
                cursor += spec.slot_count
                results[start + offset] = readout_question(
                    spec, rows, self.tokenizer, self.tables, self.calibration
                )
        return [result for result in results if result is not None]


def _metric_value(value: Any) -> int:
    if isinstance(value, (tuple, list)):
        value = value[0] if value else 0
    if value is None:
        return 0
    return int(round(float(value)))


class OpenVinoOnnxBackend:
    """Real backend over OpenVINO GenAI and ONNX Runtime sessions."""

    def __init__(
        self,
        planner_model: str = DEFAULT_PLANNER_MODEL,
        d1_model: str = DEFAULT_D1_MODEL,
        device: str = "AUTO",
    ) -> None:
        self.planner_model_id = planner_model
        self.d1_model_id = d1_model
        self.device = device
        self.status = "loading"
        self.load_error: str | None = None
        self._models_loaded: list[str] = []
        self._planner_loaded = False
        self._d1_loaded = False
        self._planner_pipeline: Any = None
        self._vision_session: Any = None
        self._decoder_session: Any = None
        self._tokenizer: TokenizerLike | None = None
        self._tables: ReadoutTables | None = None
        self._calibration = Calibration()

    @property
    def models_loaded(self) -> list[str]:
        return list(self._models_loaded)

    @property
    def supports_box(self) -> bool:
        return self._d1_loaded

    @property
    def planner_loaded(self) -> bool:
        return self._planner_loaded

    @property
    def d1_loaded(self) -> bool:
        return self._d1_loaded

    def load_all(self, planner_model: str, d1_model: str) -> None:
        self.planner_model_id = planner_model
        self.d1_model_id = d1_model
        self.status = "loading"
        self.load_error = None
        try:
            import onnxruntime as ort
            import openvino_genai

            planner_dir = resolve_model_dir(planner_model)
            self._planner_pipeline = openvino_genai.LLMPipeline(str(planner_dir), str(self.device))
            self._planner_loaded = True
            self._models_loaded.append(planner_model)

            d1_dir = resolve_model_dir(d1_model)
            self._tokenizer = TokenizersTokenizer.from_file(d1_dir)
            self._tables = build_readout_tables(self._tokenizer)
            calibration_path = d1_dir / "calibration.json"
            self._calibration = (
                Calibration.load(calibration_path) if calibration_path.is_file() else Calibration()
            )
            decoder_file = find_model_file(d1_dir, DECODER_FILE)
            if decoder_file is None:
                raise FileNotFoundError(f"missing {DECODER_FILE} under {d1_dir}")
            vision_file = find_model_file(d1_dir, VISION_FILE)
            if vision_file is None:
                raise FileNotFoundError(f"missing {VISION_FILE} under {d1_dir}")
            providers = provider_list(self.device, ort.get_available_providers())
            self._vision_session = ort.InferenceSession(str(vision_file), providers=providers)
            self._decoder_session = ort.InferenceSession(str(decoder_file), providers=providers)
            self._d1_loaded = True
            self._models_loaded.append(d1_model)
            self.status = "ok"
        except Exception as exc:  # noqa: BLE001 - recorded, then surfaced via health
            self.status = "error"
            self.load_error = str(exc) or exc.__class__.__name__

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float | None,
        max_tokens: int | None,
        json_schema: dict[str, Any] | None,
    ) -> tuple[str, int, int, str | None]:
        if not self._planner_loaded or self._planner_pipeline is None:
            raise RuntimeError("planner model is not loaded")
        import openvino_genai

        tokenizer = self._planner_pipeline.get_tokenizer()
        # Some builds reject extra_context; plain rendering is the fallback.
        try:
            prompt = tokenizer.apply_chat_template(
                messages, True, extra_context={"enable_thinking": False}
            )
        except TypeError:
            prompt = tokenizer.apply_chat_template(messages, True)
        config = openvino_genai.GenerationConfig()
        if temperature is not None:
            config.temperature = float(temperature)
            config.do_sample = float(temperature) > 0
        if max_tokens is not None:
            config.max_new_tokens = int(max_tokens)
        if json_schema is not None:
            # If guided setup fails, generate plainly; Go validates the reply.
            try:
                structured = openvino_genai.StructuredOutputConfig()
                structured.json_schema = json.dumps(json_schema)
                config.structured_output_config = structured
            except Exception:  # noqa: BLE001 - plain generation is the fallback
                config.structured_output_config = None
        result = self._planner_pipeline.generate(prompt, config)
        if isinstance(result, str):
            return result, 0, 0, "stop"
        texts = getattr(result, "texts", None)
        text = str(texts[0]) if texts else ""
        perf = getattr(result, "perf_metrics", None)
        prompt_tokens = _metric_value(perf.get_num_input_tokens() if perf is not None else 0)
        completion_tokens = _metric_value(
            perf.get_num_generated_tokens() if perf is not None else 0
        )
        finish_reason: str | None = "stop"
        reasons = getattr(result, "finish_reasons", None)
        if reasons:
            name = getattr(reasons[0], "name", None) or str(reasons[0])
            lowered = str(name).lower()
            finish_reason = lowered if lowered else "stop"
        return text, prompt_tokens, completion_tokens, finish_reason

    def system_one(
        self, image: PilImage.Image, native_questions: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        if not self._d1_loaded or self._decoder_session is None or self._vision_session is None:
            raise RuntimeError("d1 model is not loaded")
        if self._tokenizer is None or self._tables is None:
            raise RuntimeError("d1 tokenizer is not loaded")
        runner = D1Runner(
            tokenizer=self._tokenizer,
            tables=self._tables,
            calibration=self._calibration,
            vision_session=self._vision_session,
            decoder_session=self._decoder_session,
        )
        return runner.run(image, native_questions)
