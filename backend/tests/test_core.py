"""Tests for SEDG backend core logic.

Covers: pid sorting, persona sampling, prompt construction,
answer parsing, context-window estimation, and timing history.
No outside network calls are made; load_dataset and the Ollama API are never invoked. The tests for other
engines talk to a stand-in server on this computer.
"""

import json
import socket
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Thread

import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import app
from app import (
    _sort_by_pid,
    build_prompt,
    estimate_num_ctx,
    get_average_seconds_per_respondent,
    origin_allowed,
    parse_answers,
    sample_personas,
    Question,
)


# ── _sort_by_pid ──────────────────────────────────────────────────────────────

class TestSortByPid:
    def _df(self, pids):
        return pd.DataFrame({"pid": pids, "persona_summary": ["x"] * len(pids)})

    def test_numeric_ids_sorted_as_integers(self):
        result = _sort_by_pid(self._df(["10", "2", "1"]))
        assert list(result["pid"]) == ["1", "2", "10"]

    def test_alphabetic_ids_sorted_as_strings(self):
        result = _sort_by_pid(self._df(["c", "a", "b"]))
        assert list(result["pid"]) == ["a", "b", "c"]

    def test_index_reset_after_sort(self):
        result = _sort_by_pid(self._df(["3", "1", "2"]))
        assert list(result.index) == [0, 1, 2]

    def test_single_row_unchanged(self):
        result = _sort_by_pid(self._df(["42"]))
        assert list(result["pid"]) == ["42"]


# ── sample_personas ───────────────────────────────────────────────────────────

class TestSamplePersonas:
    def _df(self, n):
        return pd.DataFrame({
            "pid": [str(i) for i in range(1, n + 1)],
            "persona_summary": [f"p{i}" for i in range(1, n + 1)],
        })

    def test_sequential_exact_count(self):
        result = sample_personas(self._df(5), 5, sequential=True)
        assert len(result) == 5
        assert list(result["pid"]) == ["1", "2", "3", "4", "5"]

    def test_sequential_cyclic_wrap(self):
        result = sample_personas(self._df(3), 7, sequential=True)
        assert len(result) == 7
        assert list(result["pid"]) == ["1", "2", "3", "1", "2", "3", "1"]

    def test_sequential_index_reset(self):
        result = sample_personas(self._df(2), 5, sequential=True)
        assert list(result.index) == list(range(5))

    def test_random_returns_correct_count(self):
        result = sample_personas(self._df(10), 6, sequential=False)
        assert len(result) == 6

    def test_random_with_replacement_when_pool_smaller(self):
        result = sample_personas(self._df(3), 10, sequential=False)
        assert len(result) == 10

    def test_random_pids_come_from_source(self):
        source_pids = {"1", "2", "3", "4", "5"}
        result = sample_personas(self._df(5), 5, sequential=False)
        assert set(result["pid"]).issubset(source_pids)


# ── estimate_num_ctx ──────────────────────────────────────────────────────────

class TestEstimateNumCtx:
    def test_returns_integer(self):
        assert isinstance(estimate_num_ctx("hello world"), int)

    def test_known_calculation(self):
        # 4 words: (4 + 500 + 3061) * 2 = 7130
        assert estimate_num_ctx("one two three four") == 7130

    def test_longer_prompt_yields_larger_ctx(self):
        short = estimate_num_ctx("word")
        long = estimate_num_ctx(" ".join(["word"] * 500))
        assert long > short


# ── parse_answers ─────────────────────────────────────────────────────────────

def _q(number, scale_type, scale_points, scale_start=1, max_words=0):
    return Question(
        question_number=number,
        question_text=f"Q{number} text",
        scale_type=scale_type,
        scale_points=scale_points,
        scale_start=scale_start,
        max_words=max_words,
    )


class TestParseAnswers:
    def test_discrete_valid(self):
        q = _q(1, "discrete", ["Low", "Medium", "High"])
        answers, validation, invalid = parse_answers("Q1=2", [q])
        assert answers["Q1"] == 2
        assert validation == "valid"
        assert invalid == []

    def test_discrete_out_of_range_is_invalid(self):
        q = _q(1, "discrete", ["A", "B"])
        _, validation, invalid = parse_answers("Q1=9", [q])
        assert validation == "invalid"
        assert "Q1" in invalid

    def test_discrete_missing_is_invalid(self):
        q = _q(1, "discrete", ["A", "B"])
        answers, validation, invalid = parse_answers("no answer here", [q])
        assert answers["Q1"] == ""
        assert "Q1" in invalid

    def test_continuous_float_valid(self):
        q = _q(1, "continuous", ["1", "2", "3", "4", "5"])
        answers, validation, _ = parse_answers("Q1=3.5", [q])
        assert answers["Q1"] == 3.5
        assert validation == "valid"

    def test_text_quoted(self):
        q = _q(1, "text", [], max_words=50)
        answers, validation, _ = parse_answers('Q1="Great product"', [q])
        assert answers["Q1"] == "Great product"
        assert validation == "valid"

    def test_boundary_min_and_max_are_valid(self):
        q = _q(1, "discrete", ["A", "B", "C", "D", "E"], scale_start=1)
        _, v1, _ = parse_answers("Q1=1", [q])
        _, v5, _ = parse_answers("Q1=5", [q])
        assert v1 == "valid"
        assert v5 == "valid"

    def test_multiple_questions_partial_invalid(self):
        q1 = _q(1, "discrete", ["Low", "High"])
        q2 = _q(2, "discrete", ["Low", "High"])
        answers, validation, invalid = parse_answers("Q1=1\nQ2=99", [q1, q2])
        assert answers["Q1"] == 1
        assert validation == "invalid"
        assert "Q2" in invalid
        assert "Q1" not in invalid


# ── build_prompt ──────────────────────────────────────────────────────────────

class TestBuildPrompt:
    def _questions(self):
        return [_q(1, "discrete", ["Low", "Medium", "High"])]

    def test_persona_appears_in_prompt(self):
        prompt = build_prompt("Experienced teacher", "Rate this {Q1}", self._questions())
        assert "Experienced teacher" in prompt

    def test_no_persona_excludes_persona_section(self):
        prompt = build_prompt("", "Rate {Q1}", self._questions(), include_persona=False)
        assert "Respondent persona" not in prompt

    def test_question_placeholder_replaced(self):
        prompt = build_prompt("persona", "Intro {Q1} outro", self._questions())
        assert "{Q1}" not in prompt
        assert "Q1" in prompt

    def test_answer_template_in_prompt(self):
        prompt = build_prompt("persona", "Rate {Q1}", self._questions())
        assert "Q1=?" in prompt

    def test_custom_instruction_replaces_default(self):
        custom = "Custom: {embedded_stimuli} / {answer_template}"
        prompt = build_prompt("p", "stimuli {Q1}", self._questions(), generic_instruction=custom)
        assert "Custom:" in prompt
        assert "simulating one synthetic survey respondent" not in prompt

    def test_stimuli_content_present(self):
        prompt = build_prompt("p", "Buy this widget. {Q1}", self._questions())
        assert "Buy this widget." in prompt

    def test_unlabelled_scale_points_not_listed(self):
        slider = _q(1, "continuous", ["0%"] + [""] * 99 + ["100%"], scale_start=0)
        prompt = build_prompt("p", "Rate {Q1}", [slider])
        assert "Allowed response range: 0 to 100" in prompt
        assert "Response scale:\n0 = 0%\n100 = 100%\n[/Q1]" in prompt

    def test_labelled_scale_points_keep_their_codes(self):
        prompt = build_prompt("p", "Rate {Q1}", [_q(1, "discrete", ["Low", "", "High"])])
        assert "Allowed response codes: 1 to 3" in prompt
        assert "Response scale:\n1 = Low\n3 = High\n[/Q1]" in prompt


# ── history and timing average ─────────────────────────────────────────────────

class TestHistoryAverage:
    def test_missing_file_returns_none(self, tmp_path, monkeypatch):
        monkeypatch.setattr(app, "HISTORY_FILE", tmp_path / "no_file.json")
        assert get_average_seconds_per_respondent("llama3") is None

    def test_empty_history_returns_none(self, tmp_path, monkeypatch):
        hfile = tmp_path / "history.json"
        hfile.write_text("[]")
        monkeypatch.setattr(app, "HISTORY_FILE", hfile)
        assert get_average_seconds_per_respondent("llama3") is None

    def test_average_computed_correctly(self, tmp_path, monkeypatch):
        hfile = tmp_path / "history.json"
        hfile.write_text(json.dumps([
            {"model_name": "llama3", "seconds_taken": 10},
            {"model_name": "llama3", "seconds_taken": 20},
            {"model_name": "other",  "seconds_taken": 99},
        ]))
        monkeypatch.setattr(app, "HISTORY_FILE", hfile)
        assert get_average_seconds_per_respondent("llama3") == 15.0

    def test_unknown_model_returns_none(self, tmp_path, monkeypatch):
        hfile = tmp_path / "history.json"
        hfile.write_text(json.dumps([{"model_name": "llama3", "seconds_taken": 5}]))
        monkeypatch.setattr(app, "HISTORY_FILE", hfile)
        assert get_average_seconds_per_respondent("gpt4") is None


# ── origin_allowed ─────────────────────────────────────────────────────────────

def test_origin_allowed():
    assert origin_allowed("https://synthstudy.vercel.app") is True
    assert origin_allowed("https://evil.example.com") is False
    assert origin_allowed(None) is True


# ── Other engines (OpenAI-style API), against a small stand-in server ─────────

class FakeEngine:
    """Counts one token per word plus 5 per request. `window`: larger inputs are refused, or cut if `cuts`."""
    def __init__(self, window=10_000, cuts=False, refuses=(), content="Q1=3", reply=None, busy=0):
        self.requests, self.models, engine = [], None, self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def send(self, status, body, headers=()):
                raw = json.dumps(body).encode()
                self.send_response(status)
                for name, value in (("Content-Length", str(len(raw))), *headers):
                    self.send_header(name, value)
                self.end_headers()
                self.wfile.write(raw)

            def do_GET(self):
                self.send(200, {"data": engine.models or [{"id": "m1", "max_model_len": window, "input_modalities": ["text", "image"]},
                                         {"id": "m2", "meta": {"n_ctx": 6144, "n_ctx_train": 40960, "ftype": "Q4_K"}},
                                         {"id": "m3"}]})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                engine.requests.append((self.path, self.headers.get("Authorization"), body))
                if len(engine.requests) <= busy:
                    return self.send(503, {"error": "loading"}, [("Retry-After", "0")])
                if any(field in body for field in refuses):
                    return self.send(400, {"error": {"message": "unknown field"}})
                content_sent = body["messages"][0]["content"]
                tokens = 5 + len(str(content_sent).split())
                if tokens > window:
                    if not cuts:
                        return self.send(400, {"error": {"code": "context_length_exceeded", "message":
                                         f"prompt exceeds the context window: {tokens} tokens > {window} maximum input tokens"}})
                    tokens = window
                self.send(200, reply or {"model": "m1", "usage": {"prompt_tokens": tokens},
                                         "choices": [{"finish_reason": "stop", "message": {"content": content}}]})

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        Thread(target=self.httpd.serve_forever, daemon=True).start()
        self.server = app.LocalServer(name="Splash", url=f"localhost:{self.httpd.server_port}")

    def __enter__(self):
        return self

    def __exit__(self, *args):
        self.httpd.shutdown()
        self.httpd.server_close()


LONG = "word " * 400


class TestServerAddress:
    @pytest.mark.parametrize("typed, address", [
        ("localhost:1234", "http://localhost:1234/v1"),
        (" http://127.0.0.1:1337/v1/ ", "http://127.0.0.1:1337/v1"),
        ("http://localhost:1234/v1/chat/completions", "http://localhost:1234/v1"),
        ("http://[::1]:9931", "http://[::1]:9931/v1"),
    ])
    def test_completed(self, typed, address):
        assert app.server_address(app.LocalServer(url=typed)) == address

    @pytest.mark.parametrize("typed", ["", "localhost", "http://localhost:x/v1", "file:///etc/passwd", "ftp://localhost:21",
                                       "http://example.com:8000/v1", "http://192.168.1.5:8000/v1", "http://localhost@example.com:80",
                                       "http://localhost.example.com:80/v1"])
    def test_only_this_computer(self, typed):
        with pytest.raises(ValueError):
            app.server_address(app.LocalServer(url=typed))

    def test_the_helpers_own_port_is_explained(self):
        with pytest.raises(ValueError, match="used by the OLSEDG Helper itself.*8001"):
            app.server_address(app.LocalServer(name="Splash", url="localhost:8000"))


class TestSplitThinking:
    @pytest.mark.parametrize("content, reasoning, expected", [
        ("Q1=3", None, ("Q1=3", "")),
        ("Q1=3", "maybe Q1=5", ("Q1=3", "maybe Q1=5")),
        ("<think>maybe Q1=5</think>\n\nQ1=3", None, ("Q1=3", "maybe Q1=5")),
        ("maybe Q1=5</think>Q1=3", None, ("Q1=3", "maybe Q1=5")),     # the chat template already wrote <think>
        ("<think>maybe Q1=5", None, ("", "maybe Q1=5")),              # cut off while thinking: no answer
        ([{"type": "text", "text": "Q1=3"}], None, ("Q1=3", "")),
        (None, None, ("", "")),
    ])
    def test_split(self, content, reasoning, expected):
        assert app.split_thinking(content, reasoning) == expected


class TestOtherEngines:
    def test_models(self):
        with FakeEngine() as engine:
            models = app.list_server_models(engine.server)
            assert [(m["id"], m["context"]) for m in models] == [("m1", 10_000), ("m2", 6144), ("m3", 0)]
            assert models[0]["inputs"] == ["text", "image"] and models[1]["quantization"] == "Q4_K"

    def test_unknown_model_is_refused(self):
        with FakeEngine() as engine, pytest.raises(RuntimeError, match="no model named nope. It offers: m1, m2, m3"):
            app.find_server_model(engine.server, "nope")

    def test_engine_not_running(self):
        with pytest.raises(RuntimeError, match="Splash did not answer at http://localhost:9/v1"):
            app.list_server_models(app.LocalServer(name="Splash", url="localhost:9"))

    def test_off_is_sent_and_key_is_used(self):
        with FakeEngine() as engine:
            engine.server.api_key = " secret "
            fields, size = app.prepare_server(engine.server, "m1", False, LONG)
            assert size == 405 and fields["thinking_token_budget"] == 0
            path, key, body = engine.requests[0]
            assert (path, key, body["max_tokens"]) == ("/v1/chat/completions", "Bearer secret", 1)
            assert body["reasoning_effort"] == "none" and body["chat_template_kwargs"] == {"enable_thinking": False}

    def test_simpler_way_to_say_off(self):
        with FakeEngine(refuses=["thinking_token_budget", "reasoning_effort"]) as engine:
            assert app.prepare_server(engine.server, "m1", False, LONG)[0] == {"chat_template_kwargs": {"enable_thinking": False}}

    def test_no_run_when_the_setting_is_refused(self):
        with FakeEngine(refuses=["reasoning_effort", "chat_template_kwargs"]) as engine:
            with pytest.raises(RuntimeError, match="did not accept the Reasoning"):
                app.prepare_server(engine.server, "m1", False, LONG)
            assert app.prepare_server(engine.server, "m1", None, LONG) == ({}, 405)   # nothing sent: fine

    def test_too_long_input_refused_by_the_engine(self):
        with FakeEngine(window=300) as engine, pytest.raises(app.InputTooLong) as error:
            app.prepare_server(engine.server, "m1", None, LONG)
        assert error.value.tokens == 405

    @pytest.mark.parametrize("window", [100, 250, 370])
    def test_silently_cut_input_is_noticed(self, window):
        with FakeEngine(window=window, cuts=True) as engine, pytest.raises(app.InputTooLong):
            app.prepare_server(engine.server, "m1", None, LONG)

    def test_reply_facts(self):
        reply = {"usage": {"prompt_tokens": 9, "completion_tokens_details": {"reasoning_tokens": 40}},
                 "choices": [{"finish_reason": "length", "message": {"content": "", "reasoning_content": "hm"}}]}
        with FakeEngine(reply=reply, busy=2) as engine:   # busy twice, then it answers
            assert app.call_server(engine.server, "m1", "x", 0.5) == ("", "hm")
            assert (app._WORKER.input_tokens, app._WORKER.thinking_tokens, app._WORKER.cut_off) == (9, 40, True)
            assert len(engine.requests) == 3

    def test_cut_off_reply_gives_no_answer(self):
        reply = {"choices": [{"finish_reason": "length", "message": {"content": "Perhaps Q1=5, but the person is"}}]}
        question = app.Question(question_number=1, question_text="Good?", scale_points=["No", "", "", "", "Yes"])
        with FakeEngine(reply=reply) as engine:
            app._WORKER.retry_reasons = []
            answers, validation, invalid, *_ = app.get_valid_response_with_retries(
                "m1", "x", 0.5, [question], max_retries=2, ask=lambda p, t, i: app.call_server(engine.server, "m1", p, t))
        assert (answers, validation, invalid) == ({}, "invalid", ["Q1"])

    def test_refused_prompt_is_not_blamed_on_thinking(self, monkeypatch):
        def call(server, model, prompt, *args, **kwargs):
            if prompt != "Hi":
                raise app.ServerRefused("prompt has too much text", 400)
        monkeypatch.setattr(app, "call_server", call)
        with pytest.raises(app.ServerRefused, match="too much text"):
            app.prepare_server(app.LocalServer(url="localhost:9"), "m1", False, LONG)

    def test_cut_is_noticed_without_spaces(self, monkeypatch):
        def call(server, model, prompt, *args, **kwargs):
            app._WORKER.input_tokens = min(5 + len(prompt), 300)
        monkeypatch.setattr(app, "call_server", call)
        with pytest.raises(app.InputTooLong):
            app.prepare_server(app.LocalServer(url="localhost:9"), "m1", None, "\u6587" * 500)

    def test_model_list_skips_the_proxy_and_takes_plain_text_fields(self, monkeypatch):
        monkeypatch.setenv("HTTP_PROXY", "http://127.0.0.1:9")
        monkeypatch.delenv("NO_PROXY", raising=False)
        monkeypatch.delenv("no_proxy", raising=False)
        with FakeEngine() as engine:
            engine.models = [{"id": "m", "architecture": "llama", "meta": "x"}]
            assert [m["id"] for m in app.list_server_models(engine.server)] == ["m"]

    def test_error_inside_a_200_reply(self):
        with FakeEngine(reply={"error": "model crashed"}) as engine, pytest.raises(app.ServerRefused, match="model crashed"):
            app.call_server(engine.server, "m1", "x", 0.5)


class TestHelperPort:
    def test_taken_port_is_not_free(self):
        with socket.socket() as other:
            other.bind(("127.0.0.1", 0))
            other.listen()
            assert not app.port_is_free(other.getsockname()[1])
        assert app.port_is_free(other_port()) is True

    def test_origins_follow_the_port(self):
        app.use_port(8017)
        try:
            assert origin_allowed("http://localhost:8017") and not origin_allowed("http://localhost:8000")
            assert origin_allowed("https://synthstudy.vercel.app")
        finally:
            app.use_port(8000)
        assert origin_allowed("http://localhost:8000") and not origin_allowed("http://localhost:8017")


def other_port():
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        return probe.getsockname()[1]
