# 🎬 Hybrid Movie Recommender

A movie recommendation system that suggests what to watch next based on movies you've already seen. It blends **content-based filtering** (TF-IDF on genres and tags) with **item-based collaborative filtering** (mean-centred user ratings), served through an interactive **Streamlit** app.

**Live demo:** https://movie-recommender-8m3sjhw6hj5qrrxzi3afj2.streamlit.app/

![App screenshot](screenshot.png)


## How it works

| Signal | Idea | Implementation |
|---|---|---|
| Content | Movies with similar genres and tags are similar | TF-IDF + cosine similarity |
| Collaborative | Movies liked by the same people are similar | Mean-centred item-user matrix + cosine similarity |
| Hybrid | Blend both | `score = alpha * collaborative + (1 - alpha) * content` |

Design choices:
- **On-demand similarity.** Only similarities for the selected movies are computed, not a 9.7K × 9.7K matrix, so memory stays small.
- **Shrinkage.** Collaborative similarity is damped for movies with few ratings.
- **Explainable.** Every recommendation includes a "why" (shared genres, fans of your picks).
- **Cold start.** The content signal still works for movies with few ratings.

## Evaluation

Leave-one-out **Hit Rate@10**: hide each user's last liked movie, feed in the 5 liked before it, and check whether the hidden one appears in the top 10. The hidden rating is removed from training (no leakage).

       Model	                  Hit Rate@10
Collaborative-only (alpha = 1.0)	9.9%
Hybrid (alpha = 0.9)	            9.9%
Hybrid (alpha = 0.5)	            6.9%
Popularity baseline             	6.1%
Content-only                    	2.5%
|---|---|
BLend weight tuned via offline evaluation on 595 users (leave one-out, hidden rating removed from training). Alpha=0.9 matches collabrative-only accuracy while keeping a content signal for cold-start and explanations.
| _fill in from `python -m recommender.evaluate`_ | |

## Run locally

```bash
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements-dev.txt
# put movies.csv, ratings.csv, tags.csv from MovieLens ml-latest-small into data/
python -m pytest -q
python -m recommender.evaluate --data-dir data
streamlit run app.py
```

## Use as a library

```python
from recommender import MovieRecommender

model = MovieRecommender.from_dir("data")
model.recommend(["Toy Story (1995)", "Finding Nemo (2003)"], n=5)
```

## Project structure

```
app.py                    Streamlit UI
recommender/engine.py     Hybrid recommender
recommender/evaluate.py   Offline evaluation (Hit Rate@K vs baselines)
tests/test_engine.py      Unit tests (pytest)
data/                     MovieLens CSVs
```

## Tech stack
Python · pandas · NumPy · SciPy · scikit-learn · Streamlit · pytest

## Data
[MovieLens](https://grouplens.org/datasets/movielens/) (ml-latest-small) by GroupLens Research.
F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. ACM TiiS 5, 4, Article 19. https://doi.org/10.1145/2827872

## Author
Vedika Banchhor · MCA, SSTC Bhilai
