"""Server tests against a fake backend. No models are loaded here."""

import base64
import io
import threading
import time
from typing import Any

import pytest
from litestar.testing import TestClient
from PIL import Image as PilImage

from server import _call_system_one_locked, call_under_lock, create_app

PLANNER_ID = "fake-planner"
D1_ID = "fake-d1"


def png_b64() -> str:
    buffer = io.BytesIO()
    PilImage.new("RGB", (8, 8), "blue").save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode("ascii")


def image_payload(data: str | None = None, media_type: str = "image/png") -> dict[str, Any]:
    return {"data": png_b64() if data is None else data, "media_type": media_type}


class FakeBackend:
    """Canned backend implementing the server-facing backend surface."""

    def __init__(self) -> None:
        self.status = "loading"
        self.load_error: str | None = None
        self.planner_model_id = PLANNER_ID
        self.d1_model_id = D1_ID
        self.models_loaded: list[str] = []
        self.planner_loaded = False
        self.d1_loaded = False
        self.supports_box = False
        self.chat_calls: list[dict[str, Any]] = []
        self.systemone_calls: list[dict[str, Any]] = []
        self.chat_result: tuple[str, int, int, str | None] = (
            '{"action": "click", "target": "Export"}',
            11,
            7,
            "stop",
        )
        self.chat_error: Exception | None = None
        self.chat_delay = 0.0
        self.native_results: list[dict[str, Any]] = []
        self.systemone_error: Exception | None = None
        self.systemone_delay = 0.0
        self._counter_lock = threading.Lock()
        self._inflight = 0
        self.max_concurrency = 0

    def mark_ready(self) -> None:
        self.status = "ok"
        self.planner_loaded = True
        self.d1_loaded = True
        self.supports_box = True
        self.models_loaded = [PLANNER_ID, D1_ID]

    def mark_planner_only(self) -> None:
        self.status = "ok"
        self.planner_loaded = True
        self.d1_loaded = False
        self.supports_box = False
        self.models_loaded = [PLANNER_ID]

    def mark_loading(self) -> None:
        self.status = "loading"
        self.planner_loaded = False
        self.d1_loaded = False
        self.supports_box = False
        self.models_loaded = []

    def mark_error(self) -> None:
        self.status = "error"
        self.load_error = "load failed"
        self.planner_loaded = False
        self.d1_loaded = False
        self.supports_box = False
        self.models_loaded = []

    def _enter(self) -> None:
        with self._counter_lock:
            self._inflight += 1
            self.max_concurrency = max(self.max_concurrency, self._inflight)

    def _exit(self) -> None:
        with self._counter_lock:
            self._inflight -= 1

    def load_all(self, planner_model: str, d1_model: str) -> None:
        self.planner_model_id = planner_model
        self.d1_model_id = d1_model
        self.mark_ready()

    def chat(
        self,
        messages: list[dict[str, str]],
        temperature: float | None,
        max_tokens: int | None,
        json_schema: dict[str, Any] | None,
    ) -> tuple[str, int, int, str | None]:
        self.chat_calls.append(
            {
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "json_schema": json_schema,
            }
        )
        self._enter()
        try:
            if self.chat_delay > 0:
                time.sleep(self.chat_delay)
            if self.chat_error is not None:
                raise self.chat_error
            return self.chat_result
        finally:
            self._exit()

    def system_one(
        self, image: PilImage.Image, native_questions: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        self.systemone_calls.append({"image_size": image.size, "questions": list(native_questions)})
        self._enter()
        try:
            if self.systemone_delay > 0:
                time.sleep(self.systemone_delay)
            if self.systemone_error is not None:
                raise self.systemone_error
            return list(self.native_results)
        finally:
            self._exit()


@pytest.fixture
def fake() -> FakeBackend:
    return FakeBackend()


@pytest.fixture
def client(fake: FakeBackend):
    with TestClient(create_app(fake)) as test_client:
        yield test_client


def chat_payload(**overrides: Any) -> dict[str, Any]:
    payload: dict[str, Any] = {
        "messages": [{"role": "user", "content": "Click Export"}],
        "temperature": 0.0,
    }
    payload.update(overrides)
    return payload


def systemone_payload(
    queries: list[dict[str, Any]], image: dict[str, Any] | None = None
) -> dict[str, Any]:
    return {
        "image": image_payload() if image is None else image,
        "queries": queries,
    }


def ready_fake(fake: FakeBackend) -> None:
    fake.mark_ready()


# --- health ---------------------------------------------------------------


def test_health_loading(client: TestClient, fake: FakeBackend) -> None:
    fake.mark_loading()
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "loading",
        "backend": "onnx-openvino",
        "sidecar_version": "0.1.0",
        "models_loaded": [],
        "supports_box": False,
        "systemone_kinds": ["noul", "choice", "score"],
    }


def test_health_ok_with_box(client: TestClient, fake: FakeBackend) -> None:
    ready_fake(fake)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "backend": "onnx-openvino",
        "sidecar_version": "0.1.0",
        "models_loaded": [PLANNER_ID, D1_ID],
        "supports_box": True,
        "systemone_kinds": ["noul", "choice", "score", "box"],
    }


def test_health_planner_only_has_no_box(client: TestClient, fake: FakeBackend) -> None:
    fake.mark_planner_only()
    body = client.get("/health").json()
    assert body["status"] == "ok"
    assert body["supports_box"] is False
    assert body["systemone_kinds"] == ["noul", "choice", "score"]
    assert body["models_loaded"] == [PLANNER_ID]


def test_health_error(client: TestClient, fake: FakeBackend) -> None:
    fake.mark_error()
    response = client.get("/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "error"
    assert body["supports_box"] is False
    assert body["systemone_kinds"] == ["noul", "choice", "score"]


# --- chat -----------------------------------------------------------------


def test_chat_success_plain(client: TestClient, fake: FakeBackend) -> None:
    ready_fake(fake)
    response = client.post(
        "/v1/chat/completions",
        json=chat_payload(temperature=0.25, max_tokens=42),
    )
    assert response.status_code == 200
    body = response.json()
    assert body["id"].startswith("chatcmpl-")
    assert body["object"] == "chat.completion"
    assert isinstance(body["created"], int)
    assert body["model"] == PLANNER_ID
    assert body["choices"] == [
        {
            "index": 0,
            "message": {
                "role": "assistant",
                "content": '{"action": "click", "target": "Export"}',
            },
            "finish_reason": "stop",
        }
    ]
    assert body["usage"] == {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}
    assert len(fake.chat_calls) == 1
    call = fake.chat_calls[0]
    assert call["messages"] == [{"role": "user", "content": "Click Export"}]
    assert call["temperature"] == 0.25
    assert call["max_tokens"] == 42
    assert call["json_schema"] is None


def test_chat_success_guided_forwards_schema(client: TestClient, fake: FakeBackend) -> None:
    ready_fake(fake)
    schema = {
        "type": "object",
        "additionalProperties": False,
        "required": ["action", "target"],
        "properties": {
            "action": {"const": "click"},
            "target": {"type": "string", "minLength": 1},
        },
    }
    response = client.post(
        "/v1/chat/completions",
        json=chat_payload(
            model=PLANNER_ID,
            response_format={
                "type": "json_schema",
                "json_schema": {"name": "parasail_action", "strict": True, "schema": schema},
            },
        ),
    )
    assert response.status_code == 200
    assert fake.chat_calls[0]["json_schema"] == schema
    assert fake.chat_calls[0]["temperature"] == 0.0


def test_chat_text_parts_are_joined(client: TestClient, fake: FakeBackend) -> None:
    ready_fake(fake)
    response = client.post(
        "/v1/chat/completions",
        json={
            "messages": [
                {"role": "system", "content": "Be brief."},
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Click "},
                        {"type": "text", "text": "Export"},
                    ],
                },
            ]
        },
    )
    assert response.status_code == 200
    assert fake.chat_calls[0]["messages"] == [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "Click Export"},
    ]
    assert fake.chat_calls[0]["temperature"] is None
    assert fake.chat_calls[0]["max_tokens"] is None


def test_chat_stream_true_is_unsupported(client: TestClient, fake: FakeBackend) -> None:
    ready_fake(fake)
    response = client.post("/v1/chat/completions", json=chat_payload(stream=True))
    assert response.status_code == 400
    error = response.json()["error"]
    assert error["code"] == "unsupported_parameter"
    assert error["type"] == "invalid_request_error"
    assert fake.chat_calls == []


def test_chat_unknown_model_is_404(client: TestClient, fake: FakeBackend) -> None:
    ready_fake(fake)
    response = client.post("/v1/chat/completions", json=chat_payload(model="nope"))
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "model_not_found"
    assert fake.chat_calls == []


def test_chat_image_part_is_unsupported(client: TestClient, fake: FakeBackend) -> None:
    ready_fake(fake)
    response = client.post(
        "/v1/chat/completions",
        json={
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "Click Export"},
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:image/png;base64,{png_b64()}"},
                        },
                    ],
                }
            ]
        },
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "unsupported_parameter"
    assert fake.chat_calls == []


def test_chat_not_ready_is_503(client: TestClient, fake: FakeBackend) -> None:
    fake.mark_loading()
    response = client.post("/v1/chat/completions", json=chat_payload())
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "not_ready"
    assert response.json()["error"]["type"] == "api_error"
    assert fake.chat_calls == []


def test_chat_backend_error_is_502(client: TestClient, fake: FakeBackend) -> None:
    ready_fake(fake)
    fake.chat_error = RuntimeError("boom")
    response = client.post("/v1/chat/completions", json=chat_payload())
    assert response.status_code == 502
    assert response.json()["error"]["code"] == "planner_error"
    assert response.json()["error"]["type"] == "api_error"


@pytest.mark.parametrize(
    "response_format",
    [
        {"type": "json_schema", "json_schema": {"name": "x", "strict": True}},
        {"type": "json_schema"},
        {"type": "text"},
        "json_schema",
    ],
)
def test_chat_malformed_response_format_is_400(
    client: TestClient, fake: FakeBackend, response_format: Any
) -> None:
    ready_fake(fake)
    response = client.post(
        "/v1/chat/completions", json=chat_payload(response_format=response_format)
    )
    assert response.status_code == 400
    error = response.json()["error"]
    assert error["code"] == "invalid_request"
    assert error["type"] == "invalid_request_error"
    assert fake.chat_calls == []


def test_chat_empty_messages_is_400(client: TestClient, fake: FakeBackend) -> None:
    ready_fake(fake)
    response = client.post("/v1/chat/completions", json={"messages": []})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_request"


def test_chat_malformed_json_is_400(client: TestClient, fake: FakeBackend) -> None:
    ready_fake(fake)
    response = client.post(
        "/v1/chat/completions",
        content=b"{not json",
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_request"


# --- systemone success ----------------------------------------------------


def batched_queries() -> list[dict[str, Any]]:
    return [
        {
            "id": "q-noul",
            "kind": "noul",
            "instructions": "Is the Export button visible?",
            "criteria": {"true": "visible", "false": "not visible"},
        },
        {
            "id": "q-choice",
            "kind": "choice",
            "instructions": "Which button should be clicked to export the file?",
            "criteria": [
                {"label": "Export", "description": "the blue export button"},
                {"label": "Cancel", "description": None},
                {"label": "Delete"},
            ],
        },
        {
            "id": "q-score",
            "kind": "score",
            "instructions": "How visible is the Export button?",
            "criteria": ["not visible", "unsure", "visible", "clearly visible"],
        },
        {"id": "q-box", "kind": "box", "instructions": "Where is the Export button?"},
        {"id": "q-box-missing", "kind": "box", "instructions": "Where is the Delete button?"},
    ]


def batched_native() -> list[dict[str, Any]]:
    return [
        {"type": "noul", "noul": 0.99},
        {
            "type": "choice",
            "choice": "Export",
            "confidence": 0.9,
            # Scrambled on purpose: mapping must reorder to criteria order.
            "probabilities": {"Delete": 0.05, "Export": 0.9, "Cancel": 0.05},
        },
        {
            "type": "score",
            "score": 3.0,
            "confidence": 0.75,
            "probabilities": {"3": 0.75, "0": 0.01, "1": 0.04, "2": 0.2},
            "legend": {"0": "not visible", "3": "clearly visible"},
        },
        {
            "type": "box",
            "box": {"top": 0.5, "bottom": 0.634, "left": 0.601, "right": 0.851},
            "found": 0.99,
            "confidence": 0.87,
        },
        {"type": "box", "box": None, "found": 0.01, "confidence": 0.0},
    ]


def test_systemone_batched_all_kinds(client: TestClient, fake: FakeBackend) -> None:
    ready_fake(fake)
    fake.native_results = batched_native()
    response = client.post("/v1/systemone", json=systemone_payload(batched_queries()))
    assert response.status_code == 200
    body = response.json()
    assert body["supports_box"] is True
    assert isinstance(body["latency_ms"], float)
    assert body["latency_ms"] >= 0
    assert list(body["results"]) == [
        "q-noul",
        "q-choice",
        "q-score",
        "q-box",
        "q-box-missing",
    ]
    assert body["results"]["q-noul"] == {"id": "q-noul", "kind": "noul", "prob": 0.99}
    assert body["results"]["q-choice"] == {
        "id": "q-choice",
        "kind": "choice",
        "choice_index": 0,
        "choice_label": "Export",
        "choice_probs": [0.9, 0.05, 0.05],
        "confidence": 0.9,
    }
    assert body["results"]["q-score"] == {
        "id": "q-score",
        "kind": "score",
        "score": 3.0,
        "confidence": 0.75,
        "score_probs": [0.01, 0.04, 0.2, 0.75],
    }
    assert body["results"]["q-box"] == {
        "id": "q-box",
        "kind": "box",
        "found": True,
        "found_prob": 0.99,
        "confidence": 0.87,
        "box": {"left": 0.601, "top": 0.5, "right": 0.851, "bottom": 0.634},
    }
    assert body["results"]["q-box-missing"] == {
        "id": "q-box-missing",
        "kind": "box",
        "found": False,
        "found_prob": 0.01,
        "confidence": 0.0,
        "box": None,
    }
    assert len(fake.systemone_calls) == 1
    call = fake.systemone_calls[0]
    assert call["image_size"] == (8, 8)
    assert call["questions"] == [
        {
            "type": "noul",
            "instructions": "Is the Export button visible?",
            "criteria": {"true": "visible", "false": "not visible"},
        },
        {
            "type": "choice",
            "instructions": "Which button should be clicked to export the file?",
            "criteria": {"Export": "the blue export button", "Cancel": "", "Delete": ""},
        },
        {
            "type": "score",
            "instructions": "How visible is the Export button?",
            "criteria": ["not visible", "unsure", "visible", "clearly visible"],
        },
        {"type": "box", "instructions": "Where is the Export button?"},
        {"type": "box", "instructions": "Where is the Delete button?"},
    ]


def test_systemone_noul_without_criteria_omits_native_criteria(
    client: TestClient, fake: FakeBackend
) -> None:
    ready_fake(fake)
    fake.native_results = [{"type": "noul", "noul": 0.25}]
    response = client.post(
        "/v1/systemone",
        json=systemone_payload(
            [{"id": "n1", "kind": "noul", "instructions": "Is a button visible?"}]
        ),
    )
    assert response.status_code == 200
    assert fake.systemone_calls[0]["questions"] == [
        {"type": "noul", "instructions": "Is a button visible?"}
    ]
    assert response.json()["results"]["n1"] == {"id": "n1", "kind": "noul", "prob": 0.25}


def test_systemone_noul_partial_criteria_passthrough(client: TestClient, fake: FakeBackend) -> None:
    ready_fake(fake)
    fake.native_results = [{"type": "noul", "noul": 0.75}]
    response = client.post(
        "/v1/systemone",
        json=systemone_payload(
            [
                {
                    "id": "n1",
                    "kind": "noul",
                    "instructions": "Is a button visible?",
                    "criteria": {"true": "a button is showing"},
                }
            ]
        ),
    )
    assert response.status_code == 200
    assert fake.systemone_calls[0]["questions"][0]["criteria"] == {"true": "a button is showing"}


def test_systemone_choice_argmax_uses_criteria_order(client: TestClient, fake: FakeBackend) -> None:
    ready_fake(fake)
    fake.native_results = [
        {
            "type": "choice",
            "choice": "Cancel",
            "confidence": 0.6,
            "probabilities": {"Export": 0.1, "Cancel": 0.6, "Delete": 0.3},
        }
    ]
    response = client.post(
        "/v1/systemone",
        json=systemone_payload(
            [
                {
                    "id": "c1",
                    "kind": "choice",
                    "instructions": "Which button?",
                    "criteria": [
                        {"label": "Export"},
                        {"label": "Cancel"},
                        {"label": "Delete"},
                    ],
                }
            ]
        ),
    )
    assert response.status_code == 200
    result = response.json()["results"]["c1"]
    assert result["choice_index"] == 1
    assert result["choice_label"] == "Cancel"
    assert result["choice_probs"] == [0.1, 0.6, 0.3]
    assert result["confidence"] == 0.6


# --- systemone validation -------------------------------------------------

VALID_NOUL = {"id": "n1", "kind": "noul", "instructions": "Is a button visible?"}


def validation_cases() -> list[tuple[str, dict[str, Any], str, str | None]]:
    undecodable = base64.b64encode(b"this is not an image").decode("ascii")
    return [
        (
            "duplicate ids",
            systemone_payload([VALID_NOUL, dict(VALID_NOUL)]),
            "invalid_request",
            "n1",
        ),
        (
            "empty id",
            systemone_payload([{**VALID_NOUL, "id": ""}]),
            "invalid_request",
            None,
        ),
        (
            "empty instructions",
            systemone_payload([{**VALID_NOUL, "instructions": ""}]),
            "invalid_request",
            "n1",
        ),
        (
            "empty queries",
            systemone_payload([]),
            "invalid_request",
            None,
        ),
        (
            "unknown kind",
            systemone_payload([{**VALID_NOUL, "kind": "rank"}]),
            "unknown_query_kind",
            "n1",
        ),
        (
            "choice one option",
            systemone_payload(
                [
                    {
                        "id": "c1",
                        "kind": "choice",
                        "instructions": "Which?",
                        "criteria": [{"label": "Only"}],
                    }
                ]
            ),
            "invalid_option_count",
            "c1",
        ),
        (
            "choice duplicate labels",
            systemone_payload(
                [
                    {
                        "id": "c1",
                        "kind": "choice",
                        "instructions": "Which?",
                        "criteria": [{"label": "A"}, {"label": "A"}],
                    }
                ]
            ),
            "invalid_option_count",
            "c1",
        ),
        (
            "choice empty label",
            systemone_payload(
                [
                    {
                        "id": "c1",
                        "kind": "choice",
                        "instructions": "Which?",
                        "criteria": [{"label": ""}, {"label": "B"}],
                    }
                ]
            ),
            "invalid_option_count",
            "c1",
        ),
        (
            "score eleven levels",
            systemone_payload(
                [
                    {
                        "id": "s1",
                        "kind": "score",
                        "instructions": "How much?",
                        "criteria": [f"level {i}" for i in range(11)],
                    }
                ]
            ),
            "invalid_option_count",
            "s1",
        ),
        (
            "score one level",
            systemone_payload(
                [
                    {
                        "id": "s1",
                        "kind": "score",
                        "instructions": "How much?",
                        "criteria": ["only"],
                    }
                ]
            ),
            "invalid_option_count",
            "s1",
        ),
        (
            "box with criteria",
            systemone_payload(
                [
                    {
                        "id": "b1",
                        "kind": "box",
                        "instructions": "Where?",
                        "criteria": {"true": "here"},
                    }
                ]
            ),
            "invalid_request",
            "b1",
        ),
        (
            "data prefixed image",
            systemone_payload(
                [VALID_NOUL],
                image=image_payload(data=f"data:image/png;base64,{png_b64()}"),
            ),
            "bad_image",
            None,
        ),
        (
            "bad base64",
            systemone_payload([VALID_NOUL], image=image_payload(data="!!! not base64 !!!")),
            "bad_image",
            None,
        ),
        (
            "undecodable bytes",
            systemone_payload([VALID_NOUL], image=image_payload(data=undecodable)),
            "bad_image",
            None,
        ),
        (
            "bad media type",
            systemone_payload([VALID_NOUL], image=image_payload(media_type="image/gif")),
            "bad_image",
            None,
        ),
        (
            "empty image data",
            systemone_payload([VALID_NOUL], image=image_payload(data="")),
            "bad_image",
            None,
        ),
    ]


@pytest.mark.parametrize(
    ("name", "payload", "code", "query_id"),
    validation_cases(),
    ids=[case[0] for case in validation_cases()],
)
def test_systemone_validation_table(
    client: TestClient,
    fake: FakeBackend,
    name: str,
    payload: dict[str, Any],
    code: str,
    query_id: str | None,
) -> None:
    ready_fake(fake)
    response = client.post("/v1/systemone", json=payload)
    assert response.status_code == 400, name
    error = response.json()["error"]
    assert error["code"] == code, name
    assert error["query_id"] == query_id, name
    assert fake.systemone_calls == []


def test_systemone_malformed_json(client: TestClient, fake: FakeBackend) -> None:
    ready_fake(fake)
    response = client.post(
        "/v1/systemone",
        content=b"[1, 2",
        headers={"Content-Type": "application/json"},
    )
    assert response.status_code == 400
    error = response.json()["error"]
    assert error["code"] == "invalid_request"
    assert error["query_id"] is None


def test_systemone_box_unsupported(client: TestClient, fake: FakeBackend) -> None:
    fake.mark_planner_only()
    response = client.post(
        "/v1/systemone",
        json=systemone_payload([{"id": "b1", "kind": "box", "instructions": "Where is Export?"}]),
    )
    assert response.status_code == 400
    error = response.json()["error"]
    assert error["code"] == "box_unsupported"
    assert error["query_id"] == "b1"
    assert fake.systemone_calls == []


def test_systemone_not_ready_is_503(client: TestClient, fake: FakeBackend) -> None:
    fake.mark_loading()
    response = client.post("/v1/systemone", json=systemone_payload([VALID_NOUL]))
    assert response.status_code == 503
    error = response.json()["error"]
    assert error["code"] == "not_ready"
    assert error["query_id"] is None
    assert fake.systemone_calls == []


def test_systemone_backend_error_is_502(client: TestClient, fake: FakeBackend) -> None:
    ready_fake(fake)
    fake.systemone_error = RuntimeError("boom")
    response = client.post("/v1/systemone", json=systemone_payload([VALID_NOUL]))
    assert response.status_code == 502
    error = response.json()["error"]
    assert error["code"] == "inference_error"
    assert error["query_id"] is None


def test_systemone_found_without_box_is_502(client: TestClient, fake: FakeBackend) -> None:
    ready_fake(fake)
    fake.native_results = [{"type": "box", "box": None, "found": 0.9, "confidence": 0.5}]
    response = client.post(
        "/v1/systemone",
        json=systemone_payload([{"id": "b1", "kind": "box", "instructions": "Where is Export?"}]),
    )
    assert response.status_code == 502
    error = response.json()["error"]
    assert error["code"] == "inference_error"
    assert error["query_id"] == "b1"


# --- locking --------------------------------------------------------------


def test_lock_wrapper_serializes_chat_calls(fake: FakeBackend) -> None:
    # Genuinely races four threads through the same helper the chat
    # handler uses; without the lock the fake would record overlap.
    fake.chat_delay = 0.05
    lock = threading.Lock()
    errors: list[Exception] = []

    def run() -> None:
        try:
            call_under_lock(
                lock,
                fake.chat,
                [{"role": "user", "content": "hi"}],
                0.0,
                None,
                None,
            )
        except Exception as exc:  # pragma: no cover - failure path
            errors.append(exc)

    threads = [threading.Thread(target=run) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert fake.max_concurrency == 1


def test_lock_wrapper_serializes_systemone_calls(fake: FakeBackend) -> None:
    fake.systemone_delay = 0.05
    fake.native_results = [{"type": "noul", "noul": 0.5}]
    lock = threading.Lock()
    image = PilImage.new("RGB", (4, 4), "white")
    questions = [{"type": "noul", "instructions": "Visible?"}]
    errors: list[Exception] = []

    def run() -> None:
        try:
            _call_system_one_locked(lock, fake, image, questions)
        except Exception as exc:  # pragma: no cover - failure path
            errors.append(exc)

    threads = [threading.Thread(target=run) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert fake.max_concurrency == 1


def test_lock_serializes_parallel_http_requests(client: TestClient, fake: FakeBackend) -> None:
    ready_fake(fake)
    fake.chat_delay = 0.08
    statuses: list[int] = []
    errors: list[Exception] = []

    def run() -> None:
        try:
            response = client.post("/v1/chat/completions", json=chat_payload())
            statuses.append(response.status_code)
        except Exception as exc:  # pragma: no cover - failure path
            errors.append(exc)

    threads = [threading.Thread(target=run) for _ in range(4)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert statuses == [200, 200, 200, 200]
    assert fake.max_concurrency == 1
