"""Shared test helpers: a tiny Excel catalogue and an offline stand-in for the OpenAI client."""

import json
from types import SimpleNamespace

import pandas as pd
import pytest

LEVELS = ["Translation Level 1", "Translation Level 2", "Translation Level 3"]


class FakeOpenAI:
    """Takes the place of the `OpenAI` class: same calls and response shapes, no network.

    A test fills `vectors` (input text -> embedding) and `picked_path` (the chat model's answer).
    """

    def __init__(self):
        self.vectors = {}
        self.picked_path = "NONE"
        self.clients_created = 0
        self.embedding_inputs = []
        self.chat_requests = []
        self.embeddings = SimpleNamespace(create=self._embed)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._complete))

    def __call__(self, api_key=None):
        self.clients_created += 1
        return self

    def _embed(self, model, input, dimensions=None):
        self.embedding_inputs.append(list(input))
        data = [SimpleNamespace(embedding=self.vectors[text]) for text in input]
        assert all(dimensions in (None, len(item.embedding)) for item in data)
        return SimpleNamespace(data=data)

    def _complete(self, **request):
        self.chat_requests.append(request)
        arguments = json.dumps({"path": self.picked_path})
        tool_call = SimpleNamespace(function=SimpleNamespace(arguments=arguments))
        message = SimpleNamespace(tool_calls=[tool_call])
        return SimpleNamespace(choices=[SimpleNamespace(message=message)])


@pytest.fixture
def fake_openai(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "test-key")
    return FakeOpenAI()


@pytest.fixture
def write_catalogue(tmp_path):
    """Write "Level1 > Level2 > Level3" paths to a small xlsx file and return its location."""

    def write(paths):
        rows = [(path.split(" > ") + [None, None])[:3] for path in paths]
        xlsx = tmp_path / "categories.xlsx"
        pd.DataFrame(rows, columns=LEVELS).to_excel(xlsx, index=False)
        return str(xlsx)

    return write
