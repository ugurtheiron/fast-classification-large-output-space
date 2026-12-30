"""Offline tests for merlin.categorizer_top_k (real FAISS, fake OpenAI client, no network)."""

import json
import math

import pytest

pytest.importorskip("faiss")  # optional extra: pip install -e ".[faiss]"

from merlin import categorizer_top_k

SHOES = "Sports > Running > Shoes"
SOCKS = "Sports > Running > Socks"
TENTS = "Outdoor > Camping > Tents"
# Cosine similarity of each category to the query [1, 0]. File order differs from the ranking.
SIMILARITY = {TENTS: 0.3, SHOES: 0.9, SOCKS: 0.7}
DIMS = 2


@pytest.fixture(autouse=True)
def offline(monkeypatch, fake_openai, tmp_path):
    monkeypatch.setattr(categorizer_top_k, "OpenAI", fake_openai)
    monkeypatch.chdir(tmp_path)  # the default index path is relative
    fake_openai.vectors = {path: [c, math.sqrt(1 - c**2)] for path, c in SIMILARITY.items()}
    # The worst match gets the longest vector: ranking by raw dot product would put it first.
    fake_openai.vectors[TENTS] = [10 * x for x in fake_openai.vectors[TENTS]]
    fake_openai.vectors["trail runner"] = [1.0, 0.0]


@pytest.fixture
def categories(write_catalogue):
    return categorizer_top_k.load_category_file(write_catalogue(list(SIMILARITY)))


@pytest.fixture
def index_path(categories, tmp_path):
    path = str(tmp_path / "index" / "cat.faiss")
    categorizer_top_k.ensure_category_index(categories, dims=DIMS, index_path=path)
    return path


def test_index_is_written_with_its_path_map_and_then_reused(categories, fake_openai, tmp_path):
    path = tmp_path / "index" / "cat.faiss"
    categorizer_top_k.ensure_category_index(categories, dims=DIMS, index_path=str(path))

    assert path.is_file()
    path_map = path.with_name("cat.faiss.json")
    assert json.loads(path_map.read_text(encoding="utf-8")) == list(SIMILARITY)

    reused = categorizer_top_k.ensure_category_index(categories, dims=DIMS, index_path=str(path))
    assert reused.ntotal == 3
    assert fake_openai.embedding_inputs == [list(SIMILARITY)]  # no second embedding call


def test_top_k_paths_are_ordered_by_similarity(index_path):
    paths = categorizer_top_k.get_top_k_paths(
        "Trail Runner", None, k=3, dims=DIMS, index_path=index_path
    )

    assert paths == [SHOES, SOCKS, TENTS]


def test_guess_category_returns_the_nearest_path_without_a_chat_call(index_path, fake_openai):
    guess = categorizer_top_k.guess_category("Trail Runner", None, dims=DIMS, index_path=index_path)

    assert guess == SHOES
    assert fake_openai.chat_requests == []


@pytest.mark.parametrize(("answer", "expected"), [(SOCKS, SOCKS), ("NONE", None)])
def test_pick_best_category_returns_the_model_answer(fake_openai, answer, expected):
    fake_openai.picked_path = answer

    assert categorizer_top_k.pick_best_category("Trail Runner.", [SHOES, SOCKS]) == expected


def test_pick_best_category_without_candidates_creates_no_client(fake_openai):
    assert categorizer_top_k.pick_best_category("Trail Runner.", []) is None
    assert fake_openai.clients_created == 0


def test_categorize_product_offers_the_nearest_paths_to_the_model(categories, fake_openai):
    categorizer_top_k.ensure_category_index(categories, dims=DIMS)
    fake_openai.vectors["trail runner waterproof"] = [1.0, 0.0]
    fake_openai.picked_path = SOCKS  # the model may overrule the nearest neighbour

    result = categorizer_top_k.categorize_product("Trail Runner", "Waterproof", k=2, dims=DIMS)

    assert result == SOCKS
    [request] = fake_openai.chat_requests
    prompt = request["messages"][-1]["content"]
    assert "Trail Runner. Waterproof" in prompt
    assert f"- {SHOES}\n- {SOCKS}" in prompt
    assert TENTS not in prompt


def test_missing_faiss_raises_import_error(monkeypatch, categories):
    monkeypatch.setattr(categorizer_top_k, "faiss", None)

    with pytest.raises(ImportError, match="faiss"):
        categorizer_top_k.ensure_category_index(categories, dims=DIMS)
    with pytest.raises(ImportError, match="faiss"):
        categorizer_top_k.get_top_k_paths("Trail Runner", None, k=2, dims=DIMS)
