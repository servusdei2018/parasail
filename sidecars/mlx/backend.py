"""Model backend layer for the MLX sidecar.

``MlxBackend`` wraps the installed ``mlx-vlm`` 0.8.4 API. Heavy imports are
deferred to method bodies so tests can import this module and substitute a
fake backend without loading any model.

Threading note: none of these methods acquire a lock. The server owns the
single lock that serializes every model operation and calls these methods
only while holding it. ``load_all`` is likewise called by the server
startup thread while holding that same lock.
"""

from collections.abc import Mapping
from typing import Any, Protocol

from PIL import Image as PilImage

DEFAULT_PLANNER_MODEL = "LiquidAI/LFM3-1.7B-MLX-4bit"
DEFAULT_D1_MODEL = "LiquidAI/d1-2B-MLX-4bit"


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
        """Whether the d1 model is loaded and can serve box queries."""

    @property
    def planner_loaded(self) -> bool:
        """Whether the planner model finished loading."""

    @property
    def d1_loaded(self) -> bool:
        """Whether the d1 model finished loading."""

    def load_all(self, planner_model: str, d1_model: str) -> None:
        """Load the planner model, then the d1 model, recording status."""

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


class MlxBackend:
    """Real backend over ``mlx_vlm``. Callers serialize access with a lock."""

    def __init__(
        self,
        planner_model: str = DEFAULT_PLANNER_MODEL,
        d1_model: str = DEFAULT_D1_MODEL,
    ) -> None:
        self.planner_model_id = planner_model
        self.d1_model_id = d1_model
        self.status = "loading"
        self.load_error: str | None = None
        self._models_loaded: list[str] = []
        self._planner_loaded = False
        self._d1_loaded = False
        self._planner_model: Any = None
        self._planner_processor: Any = None
        self._d1_model: Any = None
        self._d1_processor: Any = None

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
        # Record the configured identifiers up front so requests can be
        # matched against them even while loading is still in progress.
        self.planner_model_id = planner_model
        self.d1_model_id = d1_model
        self.status = "loading"
        self.load_error = None
        try:
            import mlx_vlm

            planner_model_obj, planner_processor = mlx_vlm.load(planner_model)
            self._planner_model = planner_model_obj
            self._planner_processor = planner_processor
            self._planner_loaded = True
            self._models_loaded.append(planner_model)

            d1_model_obj, d1_processor = mlx_vlm.load(d1_model)
            self._d1_model = d1_model_obj
            self._d1_processor = d1_processor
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
        if not self._planner_loaded or self._planner_model is None:
            raise RuntimeError("planner model is not loaded")
        import mlx_vlm
        from mlx_vlm.structured import build_json_schema_logits_processor

        processor = self._planner_processor
        tokenizer = getattr(processor, "tokenizer", processor)
        # Installed apply_chat_template forwards enable_thinking=False to
        # the processor tokenizer template, closing the think block.
        prompt = mlx_vlm.apply_chat_template(
            processor,
            self._planner_model.config,
            messages,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        kwargs: dict[str, Any] = {"enable_thinking": False}
        if temperature is not None:
            kwargs["temperature"] = temperature
        if max_tokens is not None:
            kwargs["max_tokens"] = max_tokens
        if json_schema is not None:
            # Fresh processor per call: it is stateful per request.
            kwargs["logits_processors"] = [
                build_json_schema_logits_processor(tokenizer, json_schema)
            ]
        result = mlx_vlm.generate(self._planner_model, processor, prompt, **kwargs)
        if isinstance(result, str):
            return result, 0, 0, "stop"
        text = getattr(result, "text", "") or ""
        if not isinstance(text, str):
            text = str(text)
        prompt_tokens = int(getattr(result, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(result, "generation_tokens", 0) or 0)
        finish_reason = getattr(result, "finish_reason", None)
        if not isinstance(finish_reason, str) or not finish_reason:
            finish_reason = "stop"
        return text, prompt_tokens, completion_tokens, finish_reason

    def system_one(
        self, image: PilImage.Image, native_questions: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        if not self._d1_loaded or self._d1_model is None:
            raise RuntimeError("d1 model is not loaded")
        names = [f"q{index}" for index in range(len(native_questions))]
        questions = dict(zip(names, native_questions, strict=True))
        result = self._d1_model.system_one(None, questions, media=[image])
        if not isinstance(result, Mapping):
            raise RuntimeError("d1 system_one returned no answers mapping")
        answers = result.get("answers")
        if not isinstance(answers, Mapping):
            raise RuntimeError("d1 system_one returned no answers mapping")
        missing = [name for name in names if name not in answers]
        if missing:
            raise RuntimeError(f"d1 system_one missing answers for {missing}")
        return [answers[name] for name in names]
