# ESW4024 Recommender System Kaggle Project

**Chaehyeon Lee (2023313623)** · SKKU ESW4024 Introduction to Recommendation Systems

Task: recommend 20 unseen movies for each of the 588 test users. Hidden positives are ratings ≥ 4.0, and the metric is NDCG@20.

**Final result: Private 0.19908** (`U49_50`, produced by `final_config/u49_top100_reranker.ipynb`)

---

## Repository structure

```
RS_project/
├── README.md
├── final_config/
│   ├── u49_top100_reranker.ipynb        # final submission (U49_50, U49_25)
│   └── u46_session_vote_reranking.ipynb # session-vote ranker blend used by U49
└── experiments/
    ├── u15_fixed_pool_reranker_kaggle.ipynb   # starting point: candidate pool + single LightGBM ranker
    ├── u29_ensemble_reranker_kaggle.ipynb     # ranker ensemble
    ├── u31_strong_ensemble_kaggle.ipynb       # objective / capacity choice
    ├── u34_longtail_sources_kaggle.ipynb      # long-tail KNN candidates + features
    ├── u37_final_candidate_kaggle.ipynb       # history similarity + within-user z-scores
    ├── u45_multivae_retrieval.ipynb           # MultiVAE extra candidates
    ├── u50_session_alpha_sweep_kaggle.ipynb   # session blend weight sweep
    └── bert4rec_standalone_kaggle.ipynb       # sequential neural baseline (comparison)
```

## Final pipeline

1. **Candidate generation** (per user, about 268 unseen movies, about 52% recall of future positives)
   - Top 100 each from B0 (EASE λ=200 + forward transitions, RRF fusion), segment EASE (48-event windows), and a session-neighbor model
   - Top 150 each from CoLike-KNN and ItemKNN, added to cover long-tail positives
2. **Features (51 + 6)**: retrieval ranks/scores, rating affinity, movie popularity and positive rate, recent/older taste-neighbor votes, order alignment with other users' timelines, KNN scores, history similarity, within-user z-scores, plus 6 session-vote features (U46)
3. **LightGBM ensemble**: objectives `rank_xendcg` and `binary`, two capacities (300 trees / 15 leaves and 600 trees / 31 leaves), feature prefixes 25 / 31 / 51, 5 seeds. Scores are averaged as within-user percentiles
4. **Session-vote ranker blend (U46)**: a separate ranker on the 57-feature set, blended with weight 0.75
5. **Second-stage reranker (U49)**: a binary LightGBM reorders the top 100 of step 4, using the step-4 rank and score gaps as extra features. It is blended at 25% (`U49_25`) or 50% (`U49_50`)

## Validation protocol

Each user's history is split chronologically by `time_idx`. The model observes the first c% and is evaluated on 4+ ratings in the next 20%.

- Evaluation windows: 70→90% and 80→100%
- Ranker training windows: every 10% from 10% to 80%. At each evaluation cut, only windows whose labels end at or before that cut are used, so no future ratings leak into training
- This split ranked 22 of 22 public-score pairs of simple models correctly. A random 20% holdout did not (Spearman −0.17)
- Comparisons use the same run, with user-level paired bootstrap 95% intervals

## How to run

1. Create a Kaggle notebook, import the `.ipynb`, and attach the competition data (`skku-esw-4024-recommender-system`)
2. Use a **CPU** session. Only `bert4rec_standalone_kaggle.ipynb` should use a **GPU** (T4/P100)
3. Run with **Save Version → Save & Run All (Commit)**. The full run takes several hours and keeps running after the browser is closed
4. Submission files are written to `/kaggle/working/`. The U49 notebook writes `submission_U49_25.csv`, `submission_U49_50.csv`, `submission_U46.csv`, and `submission.csv`

Competition data and Kaggle API credentials are not included in this repository.

## Results

| Model | Main change | Public | Private |
|---|---|---|---|
| U15 | Candidate pool + single LambdaRank ranker | 0.15826 | 0.16976 |
| U29 | Ranker ensemble (20 models) | 0.16455 | 0.17785 |
| U31 | xendcg/binary × two capacities | 0.16945 | 0.18537 |
| U34 | Long-tail KNN candidates + KNN features | 0.17145 | 0.19159 |
| U37 | History similarity + within-user z-scores | 0.17361 | 0.19253 |
| U45 | MultiVAE extra candidates | 0.17234 | 0.19589 |
| U46 | Session-vote ranker blend (0.75) | 0.17791 | 0.19644 |
| U50 | Session ranker weight 1.0 | 0.17827 | 0.19780 |
| U49_25 | Top-100 second-stage reranker, 25% | **0.18084** | 0.19834 |
| **U49_50** | Top-100 second-stage reranker, 50% | 0.17869 | **0.19908** |

Other submissions (notebooks not included in this repository):

| Submission | Public | Private |
|---|---|---|
| U16 | 0.15625 | 0.17147 |
| U17 | 0.15513 | 0.17231 |
| U20 | 0.15480 | 0.17477 |
| U22 | 0.14655 | 0.15938 |
| U23 | 0.11954 | 0.12400 |
| U25 | 0.15562 | 0.17527 |
| U27 (original) | 0.15785 | 0.18080 |
| U27 (re-implementation) | 0.15615 | 0.16959 |
| U30 | 0.16364 | 0.18309 |
| U32 | 0.16953 | 0.18341 |
| U33 | 0.16613 | 0.18755 |
| Rank fusion of U29–U33 | 0.16963 | 0.18572 |
| U35 | 0.17177 | 0.19044 |

Public and private scores ranked the submissions in almost the same order, so improvements on the public leaderboard carried over to the private leaderboard.

Standalone models on the 80→100% window (NDCG@20): B0 0.174, EASE 0.155–0.159, ItemKNN 0.125–0.134, SASRec 0.093–0.102, BERT4Rec 0.101. The sequential neural models scored below the item-based baselines, so they were not used as features.

## What helped and what did not

- **Helped:** ranker ensembling, the `rank_xendcg` + `binary` objectives with larger capacity, long-tail KNN sources and their features, within-user z-scores, blending a separate session-vote ranker, and second-stage top-100 reranking
- **Did not help:** BERT4Rec/SASRec, deeper candidate pools (top 200), adding XGBoost, user weights, and blending weaker alternative rankers
