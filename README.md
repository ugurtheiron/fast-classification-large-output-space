# Fast classification with a large output space

Classifies short texts when the list of possible labels is too long to put in a single prompt. Labels are embedded once and cached; each input is then matched by cosine similarity, or narrowed to a few candidates with FAISS and decided by GPT.

The example in this repository maps product titles to a three-level category tree. The Python package is called `merlin`.

- [Fast classification with a large output space](#fast-classification-with-a-large-output-space)
  - [How it works](#how-it-works)
    - [Single Similarity (The Fast Way)](#single-similarity-the-fast-way)
    - [Top-K + GPT (The Accurate Way)](#top-k--gpt-the-accurate-way)
  - [What's included](#whats-included)
  - [Getting started](#getting-started)


## How it works

There are two ways to classify an input (a product title in the example); which one you choose depends on what you need:

### Single Similarity (The Fast Way)
This is my go-to for bulk processing. Here's what happens:

![Cosine Similarity](./drawio/Cosine.png)

- First, we create embeddings for all your categories (this happens once and gets cached)
- When you throw a product name at it, we embed that too
- Then it's just math - find the category with the highest cosine similarity
- Based on confidence thresholds, you get either the full category path, a partial match, or "nope, doesn't fit"

this approach:
- Lightning fast once set up
- Only one embedding request per product (or per batch of 100), no GPT call
- Predictable results every time
- Perfect when you need to process thousands of products

### Top-K + GPT (The Accurate Way)
When accuracy matters more than speed, this is the way to go:

![Top-K + GPT pipeline](./drawio/knn+gpt.png)

- Same embedding setup, but we store everything in a FAISS index for faster searching
- For each product, we find the 15 most similar categories using vector search
- Here's the magic: we send those 15 candidates along with the product to GPT and let it decide
- GPT understands context way better than pure similarity matching

This works better because:
- GPT catches nuances that similarity scores miss
- Handles edge cases beautifully
- More accurate overall, especially for tricky products
- Worth the extra API cost for high-value items

## What's included
- Two different classification approaches (pick your poison!)
- Embeddings get cached so you don't waste time/money regenerating them
- Works with single products or batch processing
- You can tweak the similarity thresholds to be more or less picky
- Just drop your OpenAI key in a `.env` file and you're good to go

## Getting started
```bash
# (Recommended) Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate  # On Windows use: .venv\Scripts\activate

# Install the thing (+ dev tools). The Top-K + GPT method also needs FAISS:
# pip install -e ".[dev,faiss]"
pip install -e ".[dev]"

# Add your OpenAI key (you know the drill)
echo 'OPENAI_API_KEY="sk-your-key-here"' > .env

# Lint and run the offline test suite (no API key or network needed)
ruff check .
pytest
```

Your category file is an Excel sheet with three columns: `Translation Level 1`, `Translation Level 2` and `Translation Level 3` (for example: Sports | Running | Shoes).

Use the helpers directly from Python:

```python
# Method 1: Single Similarity (Fast)
from merlin.categorizer_single import CategoryClassifier

classifier = CategoryClassifier("categories.xlsx")
result = classifier.classify("Camo Hunting Shirt")
print(result)

# Method 2: Top-K + GPT Selection (Accurate)
from merlin.categorizer_top_k import load_category_file, ensure_category_index, categorize_product

categories = load_category_file("categories.xlsx")
ensure_category_index(categories)
result = categorize_product("Camo Hunting Shirt", None)
print(result)
```

## License

Released under the MIT License — see [LICENSE](LICENSE).
