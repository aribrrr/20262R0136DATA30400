# DATA304 Final Project: Product Retrieval from Customer Reviews

Ariba Noman | 2026962024 | Korea University | Fall 2026  
Kaggle team: `korea-dt-98`

## Overview

Given five reviews, retrieve ten distinct product IDs from a catalog of 50,000 items. The final model combines BM25 with two fine-tuned Contriever encoders and an XGBoost ranker with 20 semantic, lexical and retrieval-agreement features. The best confirmed validation Recall@10 is **0.5835** and the reported public Kaggle score is **0.60791**.

## Results

| Method | Validation Recall@10 | Public Kaggle Recall@10 |
|---|---:|---:|
| BM25 | 0.3315 | 0.35723 |
| Original Contriever | 0.3305 | 0.33920 |
| Hybrid RRF | 0.3980 | 0.41716 |
| Original XGBoost | 0.4030 | 0.42954 |
| Fine-tuned V1 | 0.4340 | — |
| Hard-negative V2 | 0.3910 | — |
| Three-model RRF ensemble | 0.5240 | — |
| Enhanced ensemble ranker | 0.5835 | 0.60791 |

Candidate coverage on validation: 0.9245. This is an upper bound for reranking, not Recall@10. Dashes denote unconfirmed public scores.

## Repository contents

- `DATA304_Final_Project.ipynb`: original experiment and training notebook, including exploratory and runtime recovery cells.
- `predict.py`: standalone final inference pipeline using the saved embeddings and trained ranker.
- `run.sh`: executes the final inference pipeline.
- `requirements.txt`: final inference dependencies, pinned to the versions recorded in Colab.

**Google Colab notebook:** [Open the project notebook in Colab](https://colab.research.google.com/drive/1TKcg8rDk8TckKNUwg8LF1-YiZH3SI9BY)

## Data and artifacts

Obtain the original course files from the authorized course distribution and place `catalog.json`, `train_gold.json`, `test_queries.json` and `category_taxonomy.txt` in `data/`. Do not redistribute the dataset publicly.

**Trained model / artifact download:** [Download saved model artifacts from Google Drive](https://drive.google.com/drive/folders/1I4tZunwM6AEXpZ-Bjo3_-EPLuygFYdXx?usp=drive_link). The Colab notebook link above opens the implementation; this folder contains the saved model and embedding files.

Download the following files from the artifact location into `artifacts/` (keep original filenames):

- `product_ids.npy`
- `ft_product_embeddings.npy`, `v2_product_embeddings.npy`
- `ft_test_embeddings.npy`, `v2_test_embeddings.npy`
- `enhanced_ensemble_ranker.json`
- `ft_val_embeddings.npy`, `v2_val_embeddings.npy` (for optional validation)
- `enhanced_ranker_submission.csv` (optional reference for exact prediction comparison)

For training provenance, retain the saved `contriever_finetuned_v1/` and `contriever_finetuned_v2/` checkpoints, `ensemble_ltr_train_indices.npy`, `ensemble_ltr_v1_embeddings.npy`, and `ensemble_ltr_v2_embeddings.npy` in the authorized artifact location. The inference script uses frozen embeddings and does not retrain the models.

## Reproduce final predictions

From the repository root, using a compatible Python environment:

```bash
python -m pip install -r requirements.txt
bash run.sh
```

The script loads the supplied catalog, checks catalog ID ordering against saved embeddings, constructs BM25 and FAISS indexes, retrieves 100 candidates per model, forms the unique union, computes the same 20 ranking features as the notebook, and applies the saved XGBoost model. The output is `2026962024_final.csv` in original test-query order, containing 19,858 rows and 11 columns (`query_id`, `item_id_1`, ..., `item_id_10`). No GPU is required for cached inference; sufficient CPU RAM is required for the indexes and arrays.

To also check local validation:

```bash
bash run.sh --validate
```

Custom paths may be supplied without code changes:

```bash
bash run.sh --data-dir /path/to/data --artifacts-dir /path/to/artifacts --output 2026962024_final.csv
```

The reported target for validation is 0.5835. If the archived prediction file is available, the script checks every generated CSV value against it. Run this verification in the original environment before submission.

## Training methodology

Product fields (title, store, features, description) are normalized and concatenated. Each query concatenates its five reviews. Labeled queries are split 90/10 with seed 42. BM25S uses English stopword removal. Contriever outputs 768-dimensional attention-mask mean-pooled, L2-normalized embeddings; inference truncates to 256 tokens and FAISS uses exact inner-product search.

V1 fine-tunes `facebook/contriever` on 1,600 distinct-product positive pairs, batch size 8, one epoch, AdamW learning rate 2e-5, 128 training tokens and temperature 0.05, using symmetric in-batch contrastive cross-entropy. V2 continues from V1 on 6,000 training examples with a sampled non-gold BM25 top-20 hard negative, batch size 4, learning rate 1e-5, mixed precision and gradient checkpointing. Duplicate product IDs are masked as negatives. Both training runs use seed 42, weight decay 0.01 and gradient clipping at 1.0.

The final ranker uses 6,000 training queries selected from queries not used in either encoder fine-tuning run; groups whose gold product is absent from the candidate union are skipped. The 20 features are BM25 score and query-normalized score; V1/V2 exact cosine similarities; three reciprocal ranks; three membership indicators; agreement count; RRF score; title overlap count, coverage and Jaccard; IDF-weighted overlap and coverage; numeric token matches; title length; and V2 minus V1 similarity. XGBoost uses `rank:ndcg`, 350 trees, maximum depth 6, learning rate 0.05, subsample 0.85, column sampling 0.9, histogram trees and seed 42.

The original notebook records training and experiments; its exploratory cells are not intended as an unattended run-all script. Its neural training environment used PyTorch 2.14.1+cu130, Transformers 5.24.1 and the GPU runtime. All final inference computations use only the provided dataset and saved model artifacts.
