"""Reproduce final DATA304 predictions using saved encoder embeddings and XGBoost model."""
import argparse
import json
import os
import random
from pathlib import Path
import numpy as np
import pandas as pd
import bm25s
import faiss
import xgboost as xgb
from sklearn.model_selection import train_test_split

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--data-dir', type=Path, default=Path('data'))
parser.add_argument('--artifacts-dir', type=Path, default=Path('artifacts'))
parser.add_argument('--output', type=Path, default=Path('2026962024_final.csv'))
parser.add_argument('--validate', action='store_true', help='Also evaluate the saved validation embeddings')
args = parser.parse_args()
random.seed(42)
np.random.seed(42)

def load_json(name):
    with (args.data_dir / name).open(encoding='utf-8') as f:
        return json.load(f)

def load_array(name, rows):
    a = np.load(args.artifacts_dir / name, allow_pickle=False)
    assert a.shape == (rows, 768), (name, a.shape)
    assert np.isfinite(a).all(), name
    return np.ascontiguousarray(a, dtype=np.float32)


def normalize_text(value):
    """Convert text fields or lists into a clean string."""
    if value is None:
        return ""
    if isinstance(value, list):
        return " ".join(normalize_text(v) for v in value)
    if isinstance(value, dict):
        return " ".join(normalize_text(v) for v in value.values())
    return str(value)

def make_product_text(product):
    title = normalize_text(product.get("title", ""))
    store = normalize_text(product.get("store", ""))
    features = normalize_text(product.get("features", ""))
    description = normalize_text(product.get("description", ""))

    return " ".join([
        title,
        store,
        features,
        description
    ]).strip()



def make_review_query(example):
    reviews = example["reviews"]

    if not isinstance(reviews, list):
        raise TypeError(
            "Expected reviews to be a list. "
            "Check the dataset structure."
        )

    return " ".join(
        normalize_text(review)
        for review in reviews
    ).strip()


catalog = load_json('catalog.json')
test = load_json('test_queries.json')
product_ids = [p['item_id'] for p in catalog]
product_texts = [make_product_text(p) for p in catalog]
assert len(product_ids) == len(set(product_ids)) == 50000
assert len(test) == 19858
saved_ids = np.load(args.artifacts_dir / 'product_ids.npy', allow_pickle=False)
assert saved_ids.tolist() == product_ids, 'Catalog order does not match saved embeddings'

v1_products = load_array('ft_product_embeddings.npy', 50000)
v2_product_embeddings = load_array('v2_product_embeddings.npy', 50000)
v1_index = faiss.IndexFlatIP(768)
v1_index.add(v1_products)
v2_index = faiss.IndexFlatIP(768)
v2_index.add(v2_product_embeddings)

print('Building BM25 index')
retriever = bm25s.BM25()
retriever.index(bm25s.tokenize(product_texts, stopwords='en', show_progress=True))


import re
import math
import numpy as np

from collections import Counter

def lexical_tokens(text):
    return set(re.findall(
        r"[a-z0-9]+",
        str(text).lower()
    ))

assert [p["item_id"] for p in catalog] == product_ids

product_titles = [
    normalize_text(p.get("title", ""))
    for p in catalog
]

title_token_sets = [
    lexical_tokens(title)
    for title in product_titles
]

title_df = Counter()

for tokens in title_token_sets:
    title_df.update(tokens)

N = len(product_titles)

title_idf = {
    token: math.log((N + 1) / (count + 1)) + 1
    for token, count in title_df.items()
}

title_number_sets = [
    {t for t in tokens if t.isdigit()}
    for tokens in title_token_sets
]

print("Product titles processed:", len(product_titles))
print("Unique title vocabulary:", len(title_idf))
print("Lexical features ready!")


def build_enhanced_features(
    bm_idx, bm_scores,
    v1_idx, v2_idx,
    q1_embedding, q2_embedding,
    query_text
):
    bm = {
        int(idx): (rank + 1, float(score))
        for rank, (idx, score) in enumerate(
            zip(bm_idx, bm_scores)
        )
    }

    v1 = {
        int(idx): rank + 1
        for rank, idx in enumerate(v1_idx)
    }

    v2 = {
        int(idx): rank + 1
        for rank, idx in enumerate(v2_idx)
    }

    candidates = np.array(
        sorted(set(bm) | set(v1) | set(v2)),
        dtype=np.int32
    )

    # Exact semantic similarity for every candidate,
    # even if a particular model did not retrieve it.
    sim1 = np.einsum(
        "ij,j->i",
        v1_products[candidates],
        q1_embedding
    )

    sim2 = np.einsum(
        "ij,j->i",
        v2_product_embeddings[candidates],
        q2_embedding
    )

    q_tokens = lexical_tokens(query_text)
    q_numbers = {
        t for t in q_tokens if t.isdigit()
    }

    bm_max = max(
        max((x[1] for x in bm.values()), default=0),
        1e-8
    )

    features = []

    for j, idx in enumerate(candidates):

        idx = int(idx)

        br, bs = bm.get(idx, (101, 0.0))
        r1 = v1.get(idx, 101)
        r2 = v2.get(idx, 101)

        tokens = title_token_sets[idx]
        overlap = q_tokens & tokens

        title_coverage = (
            len(overlap) / max(len(tokens), 1)
        )

        jaccard = (
            len(overlap)
            / max(len(q_tokens | tokens), 1)
        )

        weighted_overlap = sum(
            title_idf.get(t, 0.0)
            for t in overlap
        )

        total_title_weight = sum(
            title_idf.get(t, 0.0)
            for t in tokens
        )

        weighted_coverage = (
            weighted_overlap
            / max(total_title_weight, 1e-8)
        )

        number_matches = len(
            q_numbers & title_number_sets[idx]
        )

        agreement = (
            int(idx in bm)
            + int(idx in v1)
            + int(idx in v2)
        )

        rrf = (
            (1 / (30 + br) if idx in bm else 0)
            + (1 / (30 + r1) if idx in v1 else 0)
            + (1 / (30 + r2) if idx in v2 else 0)
        )

        features.append([
            bs,
            bs / bm_max,
            float(sim1[j]),
            float(sim2[j]),
            1 / br if idx in bm else 0,
            1 / r1 if idx in v1 else 0,
            1 / r2 if idx in v2 else 0,
            int(idx in bm),
            int(idx in v1),
            int(idx in v2),
            agreement,
            rrf,
            len(overlap),
            title_coverage,
            jaccard,
            weighted_overlap,
            weighted_coverage,
            number_matches,
            len(tokens),
            float(sim2[j] - sim1[j])
        ])

    return candidates, np.asarray(
        features, dtype=np.float32
    )


ranker = xgb.XGBRanker()
ranker.load_model(str(args.artifacts_dir / 'enhanced_ensemble_ranker.json'))
assert ranker.n_features_in_ == 20

def predict(queries, q1, q2):
    tokens = bm25s.tokenize(queries, stopwords='en', show_progress=True)
    bm_indices, bm_scores = retriever.retrieve(tokens, k=100, show_progress=True)
    _, i1 = v1_index.search(q1, 100)
    _, i2 = v2_index.search(q2, 100)
    predictions = []
    for j, query in enumerate(queries):
        candidates, features = build_enhanced_features(
            bm_indices[j], bm_scores[j], i1[j], i2[j], q1[j], q2[j], query)
        scores = ranker.predict(features)
        order = np.argsort(-scores, kind='stable')[:10]
        predictions.append([product_ids[int(i)] for i in candidates[order]])
        if (j+1) % 2000 == 0:
            print(f'Ranked {j+1}/{len(queries)}')
    return predictions

if args.validate:
    train = load_json('train_gold.json')
    _, val_indices = train_test_split(np.arange(len(train)), test_size=0.10, random_state=42)
    val = [train[int(i)] for i in val_indices]
    val_preds = predict([make_review_query(q) for q in val],
                        load_array('ft_val_embeddings.npy', len(val)),
                        load_array('v2_val_embeddings.npy', len(val)))
    hits = [q['item_id'] in pred for q, pred in zip(val, val_preds)]
    print(f'Validation Recall@10: {np.mean(hits):.4f} (reported: 0.5835)')

preds = predict([make_review_query(q) for q in test],
                load_array('ft_test_embeddings.npy', len(test)),
                load_array('v2_test_embeddings.npy', len(test)))
assert len(preds) == 19858
assert all(len(row) == len(set(row)) == 10 for row in preds)
frame = pd.DataFrame({'query_id': [q['query_id'] for q in test]})
for rank in range(10):
    frame[f'item_id_{rank+1}'] = [row[rank] for row in preds]
assert frame.shape == (19858, 11) and not frame.isna().any().any()
args.output.parent.mkdir(parents=True, exist_ok=True)
frame.to_csv(args.output, index=False)
print(f'Saved {args.output}')
reference = args.artifacts_dir / 'enhanced_ranker_submission.csv'
if reference.exists():
    original = pd.read_csv(reference, dtype=str)
    generated = pd.read_csv(args.output, dtype=str)
    if not generated.equals(original):
        raise RuntimeError('Generated predictions differ from archived submission. Check package versions and artifact alignment.')
    print('Verified: predictions exactly match archived submission.')
