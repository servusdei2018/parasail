"""Litestar server for the OpenVINO/ONNX sidecar."""

import argparse
import base64
import binascii
import io
import json
import math
import threading
import time
import uuid
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import anyio
import uvicorn
from litestar import Litestar, Request, get, post
from litestar.response import Response
from PIL import Image as PilImage

from backend import (
    DEFAULT_D1_MODEL,
    DEFAULT_PLANNER_MODEL,
    Backend,
    OpenVinoOnnxBackend,
)

SIDECAR_VERSION = "0.1.0"
BACKEND_NAME = "onnx-openvino"
BASE_SYSTEMONE_KINDS = ["noul", "choice", "score"]
QUERY_KINDS = {"noul", "choice", "score", "box"}
ALLOWED_MEDIA_TYPES = {"image/png", "image/jpeg", "image/webp"}
ROLES = {"system", "user", "assistant"}


def call_under_lock[T](lock: threading.Lock, fn: Callable[..., T], *args: Any) -> T:
    """Run ``fn(*args)`` while holding ``lock`` and return its result."""
    with lock:
        return fn(*args)


def _call_system_one_locked(
    lock: threading.Lock,
    backend: Backend,
    image: PilImage.Image,
    native_questions: list[dict[str, Any]],
) -> tuple[list[dict[str, Any]], float]:
    with lock:
        started = time.perf_counter()
        results = backend.system_one(image, native_questions)
        latency_ms = round((time.perf_counter() - started) * 1000, 3)
    return list(results), float(latency_ms)


def _json_response(payload: dict[str, Any], status_code: int) -> Response:
    return Response(content=payload, status_code=status_code, media_type="application/json")


def _chat_error(status_code: int, code: str, message: str) -> Response:
    error_type = (
        "api_error" if code in {"planner_error", "not_ready"} else ("invalid_request_error")
    )
    return _json_response(
        {"error": {"message": message, "type": error_type, "code": code}},
        status_code,
    )


def _systemone_error(
    status_code: int, code: str, message: str, query_id: str | None = None
) -> Response:
    return _json_response(
        {"error": {"code": code, "message": message, "query_id": query_id}},
        status_code,
    )


def _loads_json_object(body: bytes) -> dict[str, Any] | None:
    try:
        parsed = json.loads(body)
    except json.JSONDecodeError, UnicodeDecodeError, ValueError:
        return None
    if not isinstance(parsed, dict):
        return None
    return parsed


def _normalize_messages(
    payload: dict[str, Any],
) -> tuple[list[dict[str, str]] | None, Response | None]:
    messages = payload.get("messages")
    if not isinstance(messages, list) or len(messages) == 0:
        return None, _chat_error(400, "invalid_request", "messages must be a non-empty array")
    normalized: list[dict[str, str]] = []
    for entry in messages:
        if not isinstance(entry, dict):
            return None, _chat_error(400, "invalid_request", "each message must be an object")
        role = entry.get("role")
        if not isinstance(role, str) or role not in ROLES:
            return None, _chat_error(
                400, "invalid_request", "message role must be system, user, or assistant"
            )
        content = entry.get("content")
        if isinstance(content, str):
            normalized.append({"role": role, "content": content})
            continue
        if isinstance(content, list):
            texts: list[str] = []
            for part in content:
                if not isinstance(part, dict):
                    return None, _chat_error(
                        400, "invalid_request", "each content part must be an object"
                    )
                part_type = part.get("type")
                if part_type == "image_url":
                    return None, _chat_error(
                        400,
                        "unsupported_parameter",
                        "planner model is text-only and does not accept image parts",
                    )
                if part_type != "text":
                    return None, _chat_error(
                        400, "invalid_request", f"unsupported content part type {part_type!r}"
                    )
                text = part.get("text")
                if not isinstance(text, str):
                    return None, _chat_error(
                        400, "invalid_request", "text content parts require a string text field"
                    )
                texts.append(text)
            normalized.append({"role": role, "content": "".join(texts)})
            continue
        return None, _chat_error(
            400, "invalid_request", "message content must be a string or an array of parts"
        )
    return normalized, None


def _extract_json_schema(payload: dict[str, Any]) -> tuple[dict[str, Any] | None, Response | None]:
    response_format = payload.get("response_format")
    if response_format is None:
        return None, None
    if not isinstance(response_format, dict):
        return None, _chat_error(400, "invalid_request", "response_format must be an object")
    if response_format.get("type") != "json_schema":
        return None, _chat_error(
            400, "invalid_request", "only response_format type json_schema is supported"
        )
    inner = response_format.get("json_schema")
    if not isinstance(inner, dict):
        return None, _chat_error(
            400, "invalid_request", "response_format.json_schema must be an object"
        )
    schema = inner.get("schema")
    if not isinstance(schema, dict):
        return None, _chat_error(
            400, "invalid_request", "response_format.json_schema.schema must be an object"
        )
    return schema, None


def _validate_queries(
    raw: Any,
) -> tuple[list[dict[str, Any]] | None, Response | None]:
    if not isinstance(raw, list) or len(raw) == 0:
        return None, _systemone_error(400, "invalid_request", "queries must be a non-empty array")
    seen: set[str] = set()
    queries: list[dict[str, Any]] = []
    for entry in raw:
        if not isinstance(entry, dict):
            return None, _systemone_error(400, "invalid_request", "each query must be an object")
        query_id = entry.get("id")
        if not isinstance(query_id, str) or query_id == "":
            return None, _systemone_error(
                400, "invalid_request", "query id must be a non-empty string"
            )
        if query_id in seen:
            return None, _systemone_error(
                400, "invalid_request", f"duplicate query id {query_id!r}", query_id
            )
        seen.add(query_id)
        instructions = entry.get("instructions")
        if not isinstance(instructions, str) or instructions == "":
            return None, _systemone_error(
                400,
                "invalid_request",
                "query instructions must be a non-empty string",
                query_id,
            )
        queries.append(entry)
    for query in queries:
        kind = query.get("kind")
        if not isinstance(kind, str) or kind not in QUERY_KINDS:
            return None, _systemone_error(
                400, "unknown_query_kind", f"unknown query kind {kind!r}", query["id"]
            )
    for query in queries:
        error = _validate_criteria(query)
        if error is not None:
            return None, error
    return queries, None


def _validate_criteria(query: dict[str, Any]) -> Response | None:
    kind = query["kind"]
    query_id = query["id"]
    if kind == "box":
        if "criteria" in query and query["criteria"] is not None:
            return _systemone_error(
                400, "invalid_request", "box queries must not carry criteria", query_id
            )
        return None
    if kind == "noul":
        return _validate_noul_criteria(query)
    if kind == "choice":
        return _validate_choice_criteria(query)
    return _validate_score_criteria(query)


def _validate_noul_criteria(query: dict[str, Any]) -> Response | None:
    criteria = query.get("criteria")
    if criteria is None:
        return None
    if not isinstance(criteria, dict):
        return _systemone_error(
            400,
            "invalid_request",
            "noul criteria must be an object with true/false keys",
            query["id"],
        )
    for key, value in criteria.items():
        if key not in {"true", "false"} or not isinstance(value, str):
            return _systemone_error(
                400,
                "invalid_request",
                "noul criteria keys must be true/false with string values",
                query["id"],
            )
    return None


def _validate_choice_criteria(query: dict[str, Any]) -> Response | None:
    query_id = query["id"]
    if "criteria" not in query:
        return _systemone_error(400, "invalid_request", "choice queries require criteria", query_id)
    criteria = query["criteria"]
    if not isinstance(criteria, list):
        return _systemone_error(
            400, "invalid_request", "choice criteria must be an array", query_id
        )
    if len(criteria) < 2:
        return _systemone_error(
            400,
            "invalid_option_count",
            "choice criteria require at least 2 options",
            query_id,
        )
    seen: set[str] = set()
    for option in criteria:
        if not isinstance(option, dict):
            return _systemone_error(
                400, "invalid_request", "each choice option must be an object", query_id
            )
        label = option.get("label")
        if not isinstance(label, str):
            return _systemone_error(
                400, "invalid_request", "each choice option requires a string label", query_id
            )
        if label == "" or label in seen:
            return _systemone_error(
                400,
                "invalid_option_count",
                "choice labels must be non-empty and unique",
                query_id,
            )
        seen.add(label)
        description = option.get("description")
        if description is not None and not isinstance(description, str):
            return _systemone_error(
                400,
                "invalid_request",
                "choice option description must be a string or null",
                query_id,
            )
    return None


def _validate_score_criteria(query: dict[str, Any]) -> Response | None:
    query_id = query["id"]
    if "criteria" not in query:
        return _systemone_error(400, "invalid_request", "score queries require criteria", query_id)
    criteria = query["criteria"]
    if not isinstance(criteria, list):
        return _systemone_error(400, "invalid_request", "score criteria must be an array", query_id)
    if not 2 <= len(criteria) <= 10:
        return _systemone_error(
            400,
            "invalid_option_count",
            "score criteria require between 2 and 10 levels",
            query_id,
        )
    if any(not isinstance(level, str) for level in criteria):
        return _systemone_error(400, "invalid_request", "score criteria must be strings", query_id)
    return None


def _decode_image(
    payload: dict[str, Any],
) -> tuple[PilImage.Image | None, Response | None]:
    image_obj = payload.get("image")
    if not isinstance(image_obj, dict):
        return None, _systemone_error(
            400, "bad_image", "image must be an object with data and media_type"
        )
    data = image_obj.get("data")
    if not isinstance(data, str) or data == "":
        return None, _systemone_error(
            400, "bad_image", "image.data must be a non-empty base64 string"
        )
    if data.startswith("data:"):
        return None, _systemone_error(
            400, "bad_image", "image.data must be raw base64 without a data: prefix"
        )
    media_type = image_obj.get("media_type")
    if not isinstance(media_type, str) or media_type not in ALLOWED_MEDIA_TYPES:
        return None, _systemone_error(400, "bad_image", f"unsupported media_type {media_type!r}")
    try:
        raw = base64.b64decode(data, validate=True)
    except binascii.Error, ValueError:
        return None, _systemone_error(400, "bad_image", "image.data is not valid standard base64")
    try:
        with PilImage.open(io.BytesIO(raw)) as opened:
            opened.load()
            decoded = opened.copy()
    except Exception:  # noqa: BLE001 - any decode failure is a bad image
        return None, _systemone_error(400, "bad_image", "image bytes do not decode as an image")
    return decoded, None


def _to_native_questions(queries: list[dict[str, Any]]) -> list[dict[str, Any]]:
    native: list[dict[str, Any]] = []
    for query in queries:
        kind = query["kind"]
        instructions = query["instructions"]
        if kind == "noul":
            entry: dict[str, Any] = {"type": "noul", "instructions": instructions}
            criteria = query.get("criteria")
            if isinstance(criteria, dict) and len(criteria) > 0:
                entry["criteria"] = {
                    key: value for key, value in criteria.items() if key in {"true", "false"}
                }
            native.append(entry)
        elif kind == "choice":
            mapping = {
                option["label"]: (option.get("description") or "") for option in query["criteria"]
            }
            native.append({"type": "choice", "instructions": instructions, "criteria": mapping})
        elif kind == "score":
            native.append(
                {
                    "type": "score",
                    "instructions": instructions,
                    "criteria": list(query["criteria"]),
                }
            )
        else:
            native.append({"type": "box", "instructions": instructions})
    return native


class _MappingError(Exception):
    def __init__(self, query_id: str | None, message: str) -> None:
        super().__init__(message)
        self.query_id = query_id


def _finite_float(value: Any, query_id: str, field: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise _MappingError(query_id, f"native result field {field} is missing or not a number")
    number = float(value)
    if not math.isfinite(number):
        raise _MappingError(query_id, f"native result field {field} is not finite")
    return number


def _prob(value: Any, query_id: str, field: str) -> float:
    number = _finite_float(value, query_id, field)
    if number < 0.0 or number > 1.0:
        raise _MappingError(query_id, f"native result field {field} is outside [0,1]")
    return number


def _choice_probs(native: Mapping[str, Any], labels: list[str], query_id: str) -> list[float]:
    raw = native.get("probabilities")
    if isinstance(raw, Mapping):
        probs: list[float] = []
        for label in labels:
            if label not in raw:
                raise _MappingError(query_id, f"native choice probabilities missing {label!r}")
            probs.append(_prob(raw[label], query_id, "probabilities"))
        return probs
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        if len(raw) != len(labels):
            raise _MappingError(query_id, "native choice probabilities have the wrong length")
        return [_prob(value, query_id, "probabilities") for value in raw]
    raise _MappingError(query_id, "native choice result is missing probabilities")


def _score_probs(native: Mapping[str, Any], count: int, query_id: str) -> list[float]:
    raw = native.get("probabilities")
    if isinstance(raw, Mapping):
        probs: list[float] = []
        for index in range(count):
            if str(index) in raw:
                value = raw[str(index)]
            elif index in raw:
                value = raw[index]
            else:
                raise _MappingError(query_id, f"native score probabilities missing level {index}")
            probs.append(_prob(value, query_id, "probabilities"))
        return probs
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        if len(raw) != count:
            raise _MappingError(query_id, "native score probabilities have the wrong length")
        return [_prob(value, query_id, "probabilities") for value in raw]
    raise _MappingError(query_id, "native score result is missing probabilities")


def _map_native_result(query: dict[str, Any], native: Any) -> dict[str, Any]:
    query_id = query["id"]
    kind = query["kind"]
    if not isinstance(native, Mapping):
        raise _MappingError(query_id, "native result is not an object")
    native_type = native.get("type")
    if native_type is not None and native_type != kind:
        raise _MappingError(query_id, f"native result type {native_type!r} does not match {kind!r}")
    if kind == "noul":
        return {"id": query_id, "kind": "noul", "prob": _prob(native.get("noul"), query_id, "noul")}
    if kind == "choice":
        labels = [option["label"] for option in query["criteria"]]
        probs = _choice_probs(native, labels, query_id)
        index = max(range(len(probs)), key=probs.__getitem__)
        return {
            "id": query_id,
            "kind": "choice",
            "choice_index": index,
            "choice_label": labels[index],
            "choice_probs": probs,
            "confidence": probs[index],
        }
    if kind == "score":
        levels = query["criteria"]
        probs = _score_probs(native, len(levels), query_id)
        score = _finite_float(native.get("score"), query_id, "score")
        if score < 0 or score > len(levels) - 1:
            raise _MappingError(query_id, "native score is outside the level range")
        return {
            "id": query_id,
            "kind": "score",
            "score": score,
            "confidence": max(probs),
            "score_probs": probs,
        }
    found_prob = _prob(native.get("found"), query_id, "found")
    confidence = _prob(native.get("confidence"), query_id, "confidence")
    found = found_prob >= 0.5
    box: dict[str, float] | None = None
    if found:
        raw_box = native.get("box")
        if not isinstance(raw_box, Mapping):
            raise _MappingError(query_id, "native box result is found but carries no box")
        box = {
            "left": _prob(raw_box.get("left"), query_id, "box.left"),
            "top": _prob(raw_box.get("top"), query_id, "box.top"),
            "right": _prob(raw_box.get("right"), query_id, "box.right"),
            "bottom": _prob(raw_box.get("bottom"), query_id, "box.bottom"),
        }
        if box["left"] > box["right"] or box["top"] > box["bottom"]:
            raise _MappingError(query_id, "native box edges are crossed")
    return {
        "id": query_id,
        "kind": "box",
        "found": found,
        "found_prob": found_prob,
        "confidence": confidence,
        "box": box,
    }


def create_app(backend: Backend, model_lock: threading.Lock | None = None) -> Litestar:
    """Build the Litestar app around ``backend``.

    ``model_lock`` defaults to a fresh lock. ``main`` passes the same lock
    it gives to the startup loader thread, so loading also runs under it.
    """
    lock = model_lock if model_lock is not None else threading.Lock()

    @get("/health")
    async def health() -> Response:
        supports_box = bool(backend.supports_box)
        kinds = list(BASE_SYSTEMONE_KINDS)
        if supports_box:
            kinds.append("box")
        status = backend.status if backend.status in {"ok", "loading", "error"} else "loading"
        return _json_response(
            {
                "status": status,
                "backend": BACKEND_NAME,
                "sidecar_version": SIDECAR_VERSION,
                "models_loaded": list(backend.models_loaded),
                "supports_box": supports_box,
                "systemone_kinds": kinds,
            },
            200,
        )

    @post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        payload = _loads_json_object(await request.body())
        if payload is None:
            return _chat_error(400, "invalid_request", "request body must be a JSON object")
        stream_value = payload.get("stream")
        if stream_value is True:
            return _chat_error(400, "unsupported_parameter", "streaming is not supported")
        if "stream" in payload and stream_value is not False and stream_value is not None:
            return _chat_error(400, "invalid_request", "stream must be a boolean")
        if "model" in payload and payload["model"] is not None:
            model_value = payload["model"]
            if not isinstance(model_value, str) or model_value == "":
                return _chat_error(400, "invalid_request", "model must be a non-empty string")
            if model_value != backend.planner_model_id:
                return _chat_error(404, "model_not_found", f"unknown model {model_value!r}")
        temperature: float | None = None
        if "temperature" in payload and payload["temperature"] is not None:
            raw_temperature = payload["temperature"]
            if isinstance(raw_temperature, bool) or not isinstance(raw_temperature, (int, float)):
                return _chat_error(400, "invalid_request", "temperature must be a number")
            temperature = float(raw_temperature)
            if not math.isfinite(temperature) or temperature < 0:
                return _chat_error(
                    400, "invalid_request", "temperature must be finite and non-negative"
                )
        max_tokens: int | None = None
        if "max_tokens" in payload and payload["max_tokens"] is not None:
            raw_max = payload["max_tokens"]
            if isinstance(raw_max, bool) or not isinstance(raw_max, int) or raw_max <= 0:
                return _chat_error(400, "invalid_request", "max_tokens must be a positive integer")
            max_tokens = raw_max
        messages, messages_error = _normalize_messages(payload)
        if messages_error is not None:
            return messages_error
        assert messages is not None  # noqa: S101 - narrowed by the check above
        json_schema, schema_error = _extract_json_schema(payload)
        if schema_error is not None:
            return schema_error
        if not backend.planner_loaded:
            return _chat_error(503, "not_ready", "planner model is not loaded")

        def run_chat() -> tuple[str, int, int, str | None]:
            return call_under_lock(
                lock, backend.chat, messages, temperature, max_tokens, json_schema
            )

        try:
            text, prompt_tokens, completion_tokens, finish_reason = await anyio.to_thread.run_sync(
                run_chat
            )
        except Exception as exc:  # noqa: BLE001 - surfaced as planner_error
            return _chat_error(502, "planner_error", f"planner generation failed: {exc}")
        return _json_response(
            {
                "id": f"chatcmpl-{uuid.uuid4().hex}",
                "object": "chat.completion",
                "created": int(time.time()),
                "model": backend.planner_model_id,
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": text},
                        "finish_reason": finish_reason or "stop",
                    }
                ],
                "usage": {
                    "prompt_tokens": int(prompt_tokens),
                    "completion_tokens": int(completion_tokens),
                    "total_tokens": int(prompt_tokens) + int(completion_tokens),
                },
            },
            200,
        )

    @post("/v1/systemone")
    async def system_one(request: Request) -> Response:
        payload = _loads_json_object(await request.body())
        if payload is None:
            return _systemone_error(400, "invalid_request", "request body must be a JSON object")
        queries, queries_error = _validate_queries(payload.get("queries"))
        if queries_error is not None:
            return queries_error
        assert queries is not None  # noqa: S101 - narrowed by the check above
        image, image_error = _decode_image(payload)
        if image_error is not None:
            return image_error
        assert image is not None  # noqa: S101 - narrowed by the check above
        supports_box = bool(backend.supports_box)
        if not supports_box:
            box_query = next((q for q in queries if q["kind"] == "box"), None)
            if box_query is not None:
                return _systemone_error(
                    400,
                    "box_unsupported",
                    "backend does not support box queries",
                    box_query["id"],
                )
        if not backend.d1_loaded:
            return _systemone_error(503, "not_ready", "d1 model is not loaded")
        native_questions = _to_native_questions(queries)

        def run_system_one() -> tuple[list[dict[str, Any]], float]:
            return _call_system_one_locked(lock, backend, image, native_questions)

        try:
            native_results, latency_ms = await anyio.to_thread.run_sync(run_system_one)
        except Exception as exc:  # noqa: BLE001 - surfaced as inference_error
            return _systemone_error(502, "inference_error", f"inference failed: {exc}")
        if len(native_results) != len(queries):
            return _systemone_error(
                502, "inference_error", "backend returned the wrong number of results"
            )
        results: dict[str, Any] = {}
        try:
            for query, native in zip(queries, native_results, strict=True):
                results[query["id"]] = _map_native_result(query, native)
        except _MappingError as mapped_error:
            return _systemone_error(
                502, "inference_error", str(mapped_error), mapped_error.query_id
            )
        return _json_response(
            {
                "supports_box": supports_box,
                "latency_ms": latency_ms,
                "results": results,
            },
            200,
        )

    return Litestar([health, chat_completions, system_one])


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="parasail OpenVINO/ONNX inference sidecar")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8080)
    parser.add_argument("--device", default="AUTO")
    parser.add_argument("--planner-model", default=DEFAULT_PLANNER_MODEL)
    parser.add_argument("--d1-model", default=DEFAULT_D1_MODEL)
    args = parser.parse_args(argv)
    backend = OpenVinoOnnxBackend(
        planner_model=args.planner_model, d1_model=args.d1_model, device=args.device
    )
    lock = threading.Lock()
    app = create_app(backend, model_lock=lock)

    def load_models() -> None:
        with lock:
            backend.load_all(args.planner_model, args.d1_model)

    threading.Thread(target=load_models, name="model-loader", daemon=True).start()
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
