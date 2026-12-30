"""Offline tests for merlin.categorizer_single (fake OpenAI client, no key, no network)."""

import math

import pytest

from merlin import categorizer_single

SHOES = "Sports > Running > Shoes"
TENTS = "Outdoor > Camping > Tents"
BOOKS = "Books"
CATEGORIES = [SHOES, TENTS, BOOKS]
NOT_SUITABLE = "not suitable for this category list"


def towards(category, cosine):
    """Embedding with the given cosine similarity to `category` and 0 to the other categories."""
    vector = [0.0, 0.0, 0.0, math.sqrt(1 - cosine**2)]  # the last axis belongs to no category
    vector[CATEGORIES.index(category)] = cosine
    return vector


def levels(first, second=None, third=None):
    return {
        "Translation Level 1": first,
        "Translation Level 2": second,
        "Translation Level 3": third,
    }


@pytest.fixture(autouse=True)
def offline(monkeypatch, fake_openai):
    monkeypatch.setattr(categorizer_single, "OpenAI", fake_openai)
    monkeypatch.setattr(categorizer_single, "load_dotenv", lambda: False)  # ignore a local .env
    # Category vectors are longer than 1 on purpose: scores must be cosines, not raw dot products.
    fake_openai.vectors = {path: [2 * x for x in towards(path, 1.0)] for path in CATEGORIES}


@pytest.fixture
def make_classifier(tmp_path, write_catalogue):
    def make(paths=CATEGORIES):
        return categorizer_single.CategoryClassifier(
            write_catalogue(paths), cache_path=str(tmp_path / "embeddings.pkl")
        )

    return make


@pytest.mark.parametrize(
    ("cosine", "expected"),
    [
        (0.9, levels("Sports", "Running", "Shoes")),  # 0.8 and above: the whole path
        (0.7, levels("Sports", "Running")),  # 0.6 to 0.8: level 3 is dropped
        (0.3, NOT_SUITABLE),  # below 0.6: no match
    ],
)
def test_score_decides_how_much_of_the_path_is_returned(
    make_classifier, fake_openai, cosine, expected
):
    fake_openai.vectors["trail runner"] = towards(SHOES, cosine)

    assert make_classifier().classify("Trail Runner!") == expected


@pytest.mark.parametrize("cosine", [0.9, 0.7])
def test_single_level_path_is_padded_with_none(make_classifier, fake_openai, cosine):
    fake_openai.vectors["novel"] = towards(BOOKS, cosine)

    assert make_classifier().classify("Novel") == levels("Books")


def test_embedding_cache_is_reused_until_the_category_list_changes(make_classifier, fake_openai):
    make_classifier()
    cached = make_classifier()
    assert fake_openai.embedding_inputs == [CATEGORIES]  # embedded once, then read from disk

    fake_openai.vectors["tent"] = towards(TENTS, 0.9)
    assert cached.classify("Tent") == levels("Outdoor", "Camping", "Tents")

    fake_openai.embedding_inputs.clear()
    make_classifier([SHOES, TENTS])
    assert fake_openai.embedding_inputs == [[SHOES, TENTS]]


def test_classify_batch_returns_one_result_per_input_in_order(make_classifier, fake_openai):
    fake_openai.vectors.update(
        {
            "gnome": towards(SHOES, 0.3),
            "tent": towards(TENTS, 0.9),
            "sandal": towards(SHOES, 0.7),
            "novel": towards(BOOKS, 0.7),
        }
    )

    assert make_classifier().classify_batch(["Gnome", "Tent", "Sandal", "Novel"]) == [
        NOT_SUITABLE,
        levels("Outdoor", "Camping", "Tents"),
        levels("Sports", "Running"),
        levels("Books"),
    ]


def test_classify_batch_sends_at_most_100_inputs_per_request(make_classifier, fake_openai):
    names = [f"item {i}" for i in range(101)]
    fake_openai.vectors.update({name: towards(SHOES, 0.9) for name in names[:100]})
    fake_openai.vectors[names[100]] = towards(TENTS, 0.9)
    classifier = make_classifier()
    fake_openai.embedding_inputs.clear()

    results = classifier.classify_batch(names)

    assert fake_openai.embedding_inputs == [names[:100], names[100:]]
    assert len(results) == 101
    assert results[100] == levels("Outdoor", "Camping", "Tents")


def test_input_that_is_empty_after_cleanup_is_rejected(make_classifier, fake_openai):
    classifier = make_classifier()

    with pytest.raises(ValueError):
        classifier.classify("!!! ???")
    assert fake_openai.embedding_inputs == [CATEGORIES]  # nothing was sent for the input


def test_missing_api_key_raises(monkeypatch, make_classifier, fake_openai):
    monkeypatch.delenv("OPENAI_API_KEY")

    with pytest.raises(RuntimeError, match="OPENAI_API_KEY"):
        make_classifier()
    assert fake_openai.clients_created == 0
