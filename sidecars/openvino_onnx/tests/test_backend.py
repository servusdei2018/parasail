"""Packing and readout tests with a fake tokenizer and fake sessions."""

import math
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
from PIL import Image as PilImage

from backend import (
    Calibration,
    D1Runner,
    OpenVinoOnnxBackend,
    QuestionSpec,
    build_readout_tables,
    option_probs,
    pack_questions,
    patchify,
    pixel_values_for_image,
    plain,
    prefix_text,
    provider_list,
    readout_question,
    resolve_model_dir,
    smart_resize,
)

SPECIALS = (
    "<|pad|>",
    "<|startoftext|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|image|>",
)


class FakeTokenizer:
    """Word/number/character tokenizer with atomic special tokens."""

    def __init__(self) -> None:
        self.bos_text = "<|startoftext|>"
        self.pad_token_id = 900
        self.specials = SPECIALS
        self._special_ids = {name: 900 + index for index, name in enumerate(SPECIALS)}
        self._ids: dict[str, int] = {}
        self._by_id: dict[int, str] = {}

    def _id_for(self, token: str) -> int:
        if token in self._special_ids:
            return self._special_ids[token]
        if token not in self._ids:
            new_id = len(self._ids) + 1
            self._ids[token] = new_id
            self._by_id[new_id] = token
        return self._ids[token]

    def max_id(self) -> int:
        return max([*self._special_ids.values(), *self._ids.values()], default=0)

    def _scan(self, text: str) -> list[tuple[str, int, int]]:
        out: list[tuple[str, int, int]] = []
        index = 0
        ordered = sorted(SPECIALS, key=len, reverse=True)
        while index < len(text):
            matched = next((name for name in ordered if text.startswith(name, index)), None)
            if matched is not None:
                out.append((matched, index, index + len(matched)))
                index += len(matched)
                continue
            char = text[index]
            if char.isalpha():
                end = index
                while end < len(text) and text[end].isalpha():
                    end += 1
                out.append((text[index:end], index, end))
                index = end
            elif char.isdigit():
                end = index
                while end < len(text) and text[end].isdigit():
                    end += 1
                out.append((text[index:end], index, end))
                index = end
            else:
                out.append((char, index, index + 1))
                index += 1
        return out

    def encode(self, text: str) -> list[int]:
        return [self._id_for(token) for token, _, _ in self._scan(text)]

    def encode_offsets(self, text: str) -> tuple[list[int], list[tuple[int, int]]]:
        scanned = self._scan(text)
        return [self._id_for(token) for token, _, _ in scanned], [
            (start, end) for _, start, end in scanned
        ]

    def decode(self, ids: list[int]) -> str:
        reverse = {value: key for key, value in self._special_ids.items()}
        return "".join(reverse.get(token_id) or self._by_id.get(token_id, "") for token_id in ids)


class FakeVisionSession:
    def __init__(self) -> None:
        self.seen_pixels: np.ndarray | None = None
        self.returned: np.ndarray | None = None

    def run(self, _outputs: Any, inputs: dict[str, Any]) -> list[np.ndarray]:
        self.seen_pixels = inputs["pixel_values"]
        rows = int(np.prod(self.seen_pixels.shape[:2])) * 4
        self.returned = np.full((rows, 2048), 0.25, dtype=np.float32)
        return [self.returned]


class FakeDecoderSession:
    def __init__(self, tokenizer: FakeTokenizer) -> None:
        self.tokenizer = tokenizer
        self.seen: dict[str, Any] = {}
        self.peaks: dict[int, dict[int, float]] = {}

    def run(self, _outputs: Any, inputs: dict[str, Any]) -> list[np.ndarray]:
        self.seen = dict(inputs)
        slots = len(inputs["slot_positions"])
        vocab = self.tokenizer.max_id() + 16
        logits = np.zeros((slots, vocab), dtype=np.float32)
        for slot, peaks in self.peaks.items():
            for token_id, value in peaks.items():
                logits[slot, token_id] = value
        hidden = np.zeros((1, int(inputs["input_ids"].shape[1]), 2048), dtype=np.float32)
        return [logits, hidden]


def token_id(tokenizer: FakeTokenizer, text: str) -> int:
    ids = tokenizer.encode(text)
    assert len(ids) == 1
    return ids[0]


# --- image packing ----------------------------------------------------------


def test_patchify_block_values() -> None:
    arr = np.zeros((3, 32, 32), dtype=np.float32)
    for channel in range(3):
        for y in range(32):
            for x in range(32):
                arr[channel, y, x] = channel * 10000 + y * 100 + x
    blocks = patchify(arr)
    assert blocks.shape == (1, 1, 2, 2, 1536)
    assert blocks[0, 0, 0, 0, 0] == arr[0, 0, 0]
    assert blocks[0, 0, 0, 1, 0] == arr[0, 0, 16]
    assert blocks[0, 0, 1, 0, 0] == arr[0, 16, 0]
    assert blocks[0, 0, 1, 1, -1] == arr[2, 31, 31]
    # Temporal copies sit next to each other within a channel's slab.
    assert blocks[0, 0, 0, 0, 256] == arr[0, 0, 0]
    assert blocks[0, 0, 0, 0, 512] == arr[1, 0, 0]


def test_smart_resize_and_pixel_values() -> None:
    assert smart_resize(32, 64) == (192, 384)
    image = PilImage.new("RGB", (64, 32), "blue")
    blocks, num_tokens = pixel_values_for_image(image)
    assert blocks.shape == (6, 12, 2, 2, 1536)
    assert num_tokens == 72
    assert blocks.dtype == np.float32


def test_pack_questions_shapes_and_slots() -> None:
    tokenizer = FakeTokenizer()
    specs = [
        QuestionSpec.from_native({"type": "noul", "instructions": "Is it visible?"}),
        QuestionSpec.from_native({"type": "box", "instructions": "Where is it?"}),
    ]
    packed = pack_questions(specs, tokenizer, num_image_tokens=4)
    total = int(packed.input_ids.shape[1])
    assert packed.attention_mask.shape == (1, total)
    assert packed.attention_mask.all()
    assert (packed.position_ids[0] == np.arange(total)).all()
    assert packed.question_ids.shape == (1, total)
    prefix_len = len(tokenizer.encode(prefix_text(tokenizer, 4)))
    questions = packed.question_ids[0]
    assert (questions[:prefix_len] == -1).all()
    assert set(questions[prefix_len:].tolist()) == {1, 2}
    image_id = tokenizer.encode("<|image|>")[0]
    assert int((packed.input_ids[0] == image_id).sum()) == 4

    assert len(packed.slot_positions) == 6
    assert packed.slot_questions == (0, 1, 1, 1, 1, 1)
    slots = packed.slot_positions.tolist()
    assert slots == sorted(slots)
    assert slots[-1] == total - 1
    colon_id = token_id(tokenizer, ":")
    for slot in slots[1:]:
        assert int(packed.input_ids[0, slot]) == colon_id


def test_plain_escapes_specials() -> None:
    tokenizer = FakeTokenizer()
    assert "<\u200b|im_end|>" in plain("a <|im_end|> b", tokenizer)


# --- readout ----------------------------------------------------------------


def test_option_probs_pair_softmax() -> None:
    row = [0.0] * 32
    row[10] = 2.0
    probs = option_probs(row, [[10], [20]], 1.0)
    expected = math.exp(2.0) / (math.exp(2.0) + 1.0)
    assert probs[0] == pytest.approx(expected)
    assert probs[1] == pytest.approx(1.0 - expected)


def test_choice_and_score_readout() -> None:
    tokenizer = FakeTokenizer()
    tables = build_readout_tables(tokenizer)
    calibration = Calibration()
    vocab = tokenizer.max_id() + 64

    choice = QuestionSpec.from_native(
        {
            "type": "choice",
            "instructions": "Which?",
            "criteria": {"Export": "", "Cancel": "", "Delete": ""},
        }
    )
    row = np.zeros((1, vocab), dtype=np.float64)
    row[0, token_id(tokenizer, "A")] = 1.0
    row[0, token_id(tokenizer, "B")] = 3.0
    result = readout_question(choice, row, tokenizer, tables, calibration)
    assert result["choice"] == "Cancel"
    probs = [result["probabilities"][label] for label in ("Export", "Cancel", "Delete")]
    assert probs[1] == max(probs)
    assert probs[0] > probs[2]

    score = QuestionSpec.from_native(
        {"type": "score", "instructions": "How much?", "criteria": ["a", "b", "c", "d"]}
    )
    row = np.zeros((1, vocab), dtype=np.float64)
    for level, prob in enumerate((0.1, 0.2, 0.3, 0.4)):
        row[0, token_id(tokenizer, str(level))] = math.log(prob)
    result = readout_question(score, row, tokenizer, tables, calibration)
    # Median level, not the argmax level 3.
    assert result["score"] == 2.0
    assert result["confidence"] == pytest.approx(0.4)


def test_calibration_through_interpolation() -> None:
    calibration = Calibration(tables={"found:box": [[0.0, 0.0], [0.5, 0.25], [1.0, 1.0]]})
    assert calibration.through("found:box", 0.0) == 0.0
    assert calibration.through("found:box", 0.25) == pytest.approx(0.125)
    assert calibration.through("found:box", 0.75) == pytest.approx(0.625)
    assert calibration.through("missing", 0.3) == 0.3


# --- two-session plumbing ---------------------------------------------------


def small_image() -> PilImage.Image:
    return PilImage.new("RGB", (64, 32), (240, 240, 240))


def test_run_d1_vision_plumbing_and_box() -> None:
    tokenizer = FakeTokenizer()
    tables = build_readout_tables(tokenizer)
    vision = FakeVisionSession()
    decoder = FakeDecoderSession(tokenizer)
    yes = token_id(tokenizer, "yes")
    decoder.peaks = {
        0: {yes: 6.0},
        1: {yes: 6.0},
        2: {token_id(tokenizer, "250"): 8.0},
        3: {token_id(tokenizer, "600"): 8.0},
        4: {token_id(tokenizer, "100"): 8.0},
        5: {token_id(tokenizer, "400"): 8.0},
    }
    questions = [
        {"type": "noul", "instructions": "Is the Export button visible?"},
        {"type": "box", "instructions": "Where is the Export button?"},
    ]
    results = D1Runner(tokenizer, tables, Calibration(), vision, decoder).run(
        small_image(), questions
    )
    assert vision.seen_pixels is not None
    assert np.array_equal(decoder.seen["image_features"], vision.returned)
    assert decoder.seen["video_features"].shape == (0, 2048)
    assert results[0]["noul"] > 0.99
    box = results[1]
    assert box["box"] is not None
    assert box["found"] > 0.5
    assert box["box"]["top"] == pytest.approx(0.25, abs=0.002)
    assert box["box"]["bottom"] == pytest.approx(0.6, abs=0.002)
    assert box["box"]["left"] == pytest.approx(0.1, abs=0.002)
    assert box["box"]["right"] == pytest.approx(0.4, abs=0.002)
    assert box["confidence"] > 0.1


def test_run_d1_box_not_found() -> None:
    tokenizer = FakeTokenizer()
    tables = build_readout_tables(tokenizer)
    vision = FakeVisionSession()
    decoder = FakeDecoderSession(tokenizer)
    decoder.peaks = {0: {token_id(tokenizer, "no"): 6.0}}
    results = D1Runner(tokenizer, tables, Calibration(), vision, decoder).run(
        small_image(), [{"type": "box", "instructions": "Where is the Delete button?"}]
    )
    assert results[0]["box"] is None
    assert results[0]["found"] < 0.5
    assert results[0]["confidence"] == 0.0


# --- providers and model resolution -----------------------------------------


FULL_PROVIDERS = [
    "OpenVINOExecutionProvider",
    "DmlExecutionProvider",
    "CUDAExecutionProvider",
    "CPUExecutionProvider",
]


@pytest.mark.parametrize(
    ("device", "available", "expected"),
    [
        (
            "NPU",
            FULL_PROVIDERS,
            [("OpenVINOExecutionProvider", {"device_type": "NPU"}), "CPUExecutionProvider"],
        ),
        (
            "GPU",
            FULL_PROVIDERS,
            [
                ("OpenVINOExecutionProvider", {"device_type": "GPU"}),
                "DmlExecutionProvider",
                "CUDAExecutionProvider",
                "CPUExecutionProvider",
            ],
        ),
        (
            "AUTO",
            FULL_PROVIDERS,
            [("OpenVINOExecutionProvider", {"device_type": "AUTO"}), "CPUExecutionProvider"],
        ),
        ("CPU", FULL_PROVIDERS, ["CPUExecutionProvider"]),
        (
            "TPU",
            FULL_PROVIDERS,
            [("OpenVINOExecutionProvider", {"device_type": "AUTO"}), "CPUExecutionProvider"],
        ),
        (
            "GPU",
            ["OpenVINOExecutionProvider", "CPUExecutionProvider"],
            [("OpenVINOExecutionProvider", {"device_type": "GPU"}), "CPUExecutionProvider"],
        ),
        ("AUTO", ["CoreMLExecutionProvider", "CPUExecutionProvider"], ["CPUExecutionProvider"]),
    ],
)
def test_provider_list(device: str, available: list[str], expected: list[Any]) -> None:
    assert provider_list(device, available) == expected


def test_resolve_model_dir_local_and_download(tmp_path: Path) -> None:
    local = tmp_path / "local-model"
    local.mkdir()
    assert resolve_model_dir(str(local)) == local
    remote = tmp_path / "snapshot"
    remote.mkdir()
    assert resolve_model_dir("Some/model", download=lambda _value: str(remote)) == remote


def test_find_model_file(tmp_path: Path) -> None:
    from backend import find_model_file

    (tmp_path / "decoder_q4f16.onnx").write_bytes(b"x")
    onnx_dir = tmp_path / "onnx"
    onnx_dir.mkdir()
    (onnx_dir / "vision_encoder_fp16.onnx").write_bytes(b"x")
    assert find_model_file(tmp_path, "decoder_q4f16.onnx") == tmp_path / "decoder_q4f16.onnx"
    assert (
        find_model_file(tmp_path, "vision_encoder_fp16.onnx")
        == onnx_dir / "vision_encoder_fp16.onnx"
    )
    assert find_model_file(tmp_path, "missing.onnx") is None


# --- planner chat -----------------------------------------------------------


class FakePlannerTokenizer:
    def __init__(self) -> None:
        self.calls: list[Any] = []

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        _add_generation_prompt: bool,
        extra_context: dict[str, Any] | None = None,
    ) -> str:
        self.calls.append(extra_context)
        if extra_context is not None:
            raise TypeError("extra_context is not supported by this build")
        return "PROMPT:" + messages[-1]["content"]


class FakePipeline:
    def __init__(self, tokenizer: FakePlannerTokenizer) -> None:
        self.tokenizer = tokenizer
        self.seen_prompt: str | None = None
        self.seen_config: Any = None

    def get_tokenizer(self) -> FakePlannerTokenizer:
        return self.tokenizer

    def generate(self, prompt: str, config: Any) -> Any:
        self.seen_prompt = prompt
        self.seen_config = config
        perf = SimpleNamespace(
            get_num_input_tokens=lambda: (11, 0.0),
            get_num_generated_tokens=lambda: (7, 0.0),
        )
        return SimpleNamespace(
            texts=['{"action": "click", "target": "Export"}'],
            perf_metrics=perf,
            finish_reasons=[SimpleNamespace(name="STOP")],
        )


def chat_backend(pipeline: FakePipeline) -> OpenVinoOnnxBackend:
    backend = OpenVinoOnnxBackend()
    backend._planner_pipeline = pipeline  # noqa: SLF001 - test seam
    backend._planner_loaded = True
    return backend


def test_chat_falls_back_without_extra_context() -> None:
    tokenizer = FakePlannerTokenizer()
    pipeline = FakePipeline(tokenizer)
    backend = chat_backend(pipeline)
    schema = {"type": "object", "properties": {"action": {"const": "click"}}}
    text, prompt_tokens, completion_tokens, finish = backend.chat(
        [{"role": "user", "content": "Click Export"}], 0.0, 128, schema
    )
    assert text == '{"action": "click", "target": "Export"}'
    assert (prompt_tokens, completion_tokens, finish) == (11, 7, "stop")
    assert tokenizer.calls == [{"enable_thinking": False}, None]
    assert pipeline.seen_prompt == "PROMPT:Click Export"
    config = pipeline.seen_config
    assert config.max_new_tokens == 128
    assert config.temperature == 0.0
    assert config.do_sample is False
    assert config.structured_output_config is not None
    assert "click" in config.structured_output_config.json_schema


def test_chat_guided_setup_failure_falls_back(monkeypatch: pytest.MonkeyPatch) -> None:
    import openvino_genai

    class BrokenStructured:
        def __init__(self) -> None:
            raise RuntimeError("guided decoding unavailable")

    monkeypatch.setattr(openvino_genai, "StructuredOutputConfig", BrokenStructured)
    pipeline = FakePipeline(FakePlannerTokenizer())
    backend = chat_backend(pipeline)
    text, _, _, _ = backend.chat(
        [{"role": "user", "content": "hi"}], None, None, {"type": "object"}
    )
    assert text.startswith('{"action": "click"')
    assert pipeline.seen_config.structured_output_config is None
