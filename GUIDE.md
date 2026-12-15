# Build Guide: Hybrid Movie Recommender (start to deploy)

Follow it top to bottom. Every section ends with something you can check, so you always know you're on track.

---

## 0. What you're building

```
MovieLens CSVs ──► MovieRecommender (recommender/engine.py)
                     ├─ content model:       genres + tags ─► TF-IDF ─► cosine similarity
                     └─ collaborative model: user ratings  ─► item vectors ─► cosine similarity
                              final score = alpha * collaborative + (1 - alpha) * content
                                   │
                    ┌──────────────┼───────────────┐
                 app.py        tests/         recommender/evaluate.py
              (Streamlit UI)  (pytest)        (Hit Rate@10 vs baselines)
```

You give it movies you watched. It returns movies you haven't seen that are most similar, with a score and a reason.

---

## 1. The ideas (read once, you'll use them in interviews)

**Vector.** A list of numbers describing something. A movie can be described by its genres, or by which users rated it.

**Cosine similarity.** Measures the angle between two vectors. 1 = same direction (very similar), 0 = unrelated. It ignores the vector's length, so a movie with 5 tags isn't "more similar" than one with 2.

**TF-IDF** (content-based). Turns text into numbers. *TF* = how often a word appears for this movie. *IDF* = down-weights words that appear in almost every movie. A rare tag like `time travel` therefore counts more than a common genre like `drama`.

**Collaborative filtering** (item-based). Ignores what a movie is about. Two movies are similar if the same people liked both. Each movie becomes a vector of user ratings.

**Mean-centring.** One user rates everything 4-5, another rates everything 1-3. Subtracting each user's average rating turns "4" into "above *their* normal" or "below *their* normal", which is the real signal.

**Hybrid.** Content works for movies with few ratings. Collaborative finds taste patterns that genres can't express. Blending covers each one's weakness. `alpha` controls the mix.

**Cold start.** A brand-new movie has no ratings, so collaborative filtering can't see it. Content-based still can. That's the main reason hybrids exist, and a great interview answer.

---

## 2. Setup on your computer

### 2.1 Install
1. **Python 3.10 or newer** from python.org. On Windows tick **"Add Python to PATH"**.
2. **VS Code** from code.visualstudio.com.
3. **Git** from git-scm.com.
4. In VS Code, open Extensions (`Ctrl+Shift+X`) and install **Python** and **Pylance** (both by Microsoft).

Check in a terminal: `python --version` and `git --version` should both print a version.

### 2.2 Open the project
Unzip `movie-recommender.zip`. In VS Code: **File → Open Folder →** `movie-recommender`.
Open the built-in terminal: `` Ctrl+` ``.

### 2.3 Virtual environment
A virtual environment keeps this project's packages separate from the rest of your computer.

```bash
# Windows (PowerShell)
python -m venv .venv
.venv\Scripts\activate

# macOS / Linux
python3 -m venv .venv
source .venv/bin/activate
```

You should see `(.venv)` at the start of the terminal line.
If PowerShell says "running scripts is disabled", run this once, then retry:
`Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`

Tell VS Code to use it: `Ctrl+Shift+P` → **Python: Select Interpreter** → choose the one inside `.venv`.

### 2.4 Install packages
```bash
pip install -r requirements-dev.txt
```

---

## 3. Get the data

1. Go to https://grouplens.org/datasets/movielens/latest/
2. Download **ml-latest-small.zip** (about 1 MB).
3. Unzip it and copy **`movies.csv`, `ratings.csv`, `tags.csv`** into the project's `data/` folder.

Check the three files exist in `data/`. About 9,700 movies, 100,000 ratings, 610 users.

Look at the data before coding, as every data scientist does. In the terminal:

```bash
python -c "import pandas as pd; print(pd.read_csv('data/movies.csv').head()); print(pd.read_csv('data/ratings.csv').head())"
```

- `movies.csv`: `movieId, title, genres` (genres look like `Action|Sci-Fi`)
- `ratings.csv`: `userId, movieId, rating, timestamp` (rating 0.5 to 5)
- `tags.csv`: `userId, movieId, tag, timestamp` (free-text tags users added)

---

## 4. Code walkthrough: `recommender/engine.py`

### 4.1 Imports
```python
from __future__ import annotations
```
Lets us write modern type hints like `list[str]` and `pd.DataFrame | None` on older Python versions.

```python
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
```
- `numpy`: fast array maths.
- `pandas`: tables (DataFrames).
- `csr_matrix`: a **sparse** matrix. Most users haven't rated most movies, so the table is 99% empty. Sparse storage keeps only the non-zero entries, which saves memory.
- `TfidfVectorizer`: text to TF-IDF vectors.
- `cosine_similarity`: the similarity measure from section 1.

### 4.2 `split_genres`
```python
def split_genres(genres) -> list[str]:
    if not isinstance(genres, str) or genres == NO_GENRES:
        return []
    return [g for g in genres.split("|") if g]
```
Turns `"Action|Sci-Fi"` into `["Action", "Sci-Fi"]`. Missing values and the dataset's `"(no genres listed)"` placeholder become an empty list so they don't pollute the model.

### 4.3 Constructor `__init__`
```python
self._check_alpha(alpha)
```
Fails fast if `alpha` isn't between 0 and 1. Better a clear error now than silent nonsense later.

```python
movies = movies.drop_duplicates("movieId").reset_index(drop=True).copy()
dup = movies["title"].duplicated(keep=False)
movies.loc[dup, "title"] = movies.loc[dup, "title"] + " [id " + ... + "]"
```
A few MovieLens titles appear twice. Since users pick movies **by title**, a title must identify exactly one movie, so duplicates get ` [id 123]` appended. `.copy()` stops pandas modifying your original data.

```python
stats = ratings.groupby("movieId")["rating"].agg(avg_rating="mean", n_ratings="count")
movies = movies.merge(stats, on="movieId", how="left")
```
Groups all ratings by movie and computes average and count, then attaches them to the movie table. `how="left"` keeps movies that nobody rated (their stats are filled with 0 on the next lines).

```python
self._title_to_idx = {t: i for i, t in enumerate(movies["title"])}
```
A dictionary from title to row number. Dictionary lookup is instant, whereas searching the table each time is slow.

```python
self._tfidf = self._build_content_matrix(tags)
self._item_user = self._build_item_user_matrix(ratings)
self._damp = n / (n + shrinkage)
```
Builds the two models once, up front. `_damp` is **shrinkage**: a movie with 3 ratings can look "100% similar" to something by pure luck. Multiplying by `n/(n+20)` gives about 0.13 for 3 ratings and 0.91 for 200 ratings, so noisy movies are trusted less.

### 4.4 `from_dir`
Reads the three CSVs. `@classmethod` means you call it on the class: `MovieRecommender.from_dir("data")`. It raises a friendly error if the files are missing, and `tags.csv` is optional.

### 4.5 `_build_content_matrix`
```python
tag_text = (tags.assign(tag=tags["tag"].astype(str).str.lower())
                .groupby("movieId")["tag"].apply(" ".join))
```
Lowercases tags, groups by movie, and joins all of a movie's tags into one string: `"dark funny time travel"`.

```python
genre_col = ... g.lower().replace("-", "")
```
`Sci-Fi` becomes `scifi`, so it stays **one token**. Without this the tokenizer would split it into `sci` and `fi`.

```python
soup = (genre_col + " " + tag_col).str.strip()
vectorizer = TfidfVectorizer(stop_words="english")
return vectorizer.fit_transform(soup)
```
One text "soup" per movie, then TF-IDF. `stop_words="english"` drops words like "the" and "and". The result is a sparse matrix with one row per movie.

### 4.6 `_build_item_user_matrix`
```python
r["rating"] = r["rating"] - r.groupby("userId")["rating"].transform("mean")
```
Mean-centring (section 1). `transform("mean")` returns each user's average aligned to every row, so the subtraction works row by row.

```python
rows = r["movieId"].map(self._id_to_idx).to_numpy()
cols, uniques = pd.factorize(r["userId"])
return csr_matrix((values, (rows, cols)), shape=(n_movies, n_users))
```
`factorize` converts user IDs to 0, 1, 2... column positions. The `csr_matrix((values, (rows, cols)))` form says "put value *v* at row *i*, column *j*". The matrix is **movies × users**.

### 4.7 `recommend`, the core
```python
watched = [self.index_of(t) for t in titles]
```
Titles to row numbers (case-insensitive, with a helpful "Did you mean...?" error if not found).

```python
content = cosine_similarity(self._tfidf[watched], self._tfidf).mean(axis=0)
```
`cosine_similarity(A, B)` compares every row of A with every row of B. Here A is only the watched movies (k rows) and B is all movies, so we get a k × 9,700 grid. `.mean(axis=0)` averages down the columns, giving each movie's **average similarity to everything you watched**.

We compute only k rows on demand instead of the full 9,700 × 9,700 matrix, which would need about 750 MB and crash a free server. This is a real engineering decision worth mentioning in interviews.

```python
collab = np.clip(cosine_similarity(self._item_user[watched], self._item_user), 0, None).mean(axis=0) * self._damp
```
Same idea with ratings. `np.clip(..., 0, None)` turns negative similarities (movies disliked by the same people) into 0, because "dissimilar" shouldn't count as a negative recommendation here. Then the shrinkage damping is applied.

```python
score = alpha * collab + (1 - alpha) * content
```
The hybrid blend.

```python
allowed = self.movies["n_ratings"].to_numpy() >= self.min_ratings
blocked = set(watched) | {...exclude}
allowed[list(blocked)] = False
masked = np.where(allowed, score, -np.inf)
order = [i for i in np.argsort(-masked, kind="stable")[:n] if np.isfinite(masked[i])]
```
- Movies with fewer than 10 ratings are never recommended (too noisy).
- Watched movies are never recommended back to you.
- Disallowed movies get a score of `-inf`, so they sort last.
- `argsort(-masked)` sorts best to worst, and `kind="stable"` makes ties deterministic.

```python
reasons.append("Shares genres: ...")
if collab[i] >= 0.1: reasons.append("Fans of your picks also liked it")
```
The "why" column. Explainability is something recruiters notice. (The 0.1 threshold is a simple, adjustable choice.)

---

## 5. Run it

```bash
python -m pytest -q                       # 13 tests should pass
python -m recommender.evaluate --data-dir data   # offline evaluation (about a minute)
streamlit run app.py                      # opens http://localhost:8501
```

Try the app: pick *Toy Story (1995)*, *Finding Nemo (2003)*, *Shrek (2001)* and expect animation and family films. Then pick *Matrix, The (1999)* and *Blade Runner (1982)* and expect sci-fi. Slide the blend to 0 and 1 and watch the list change.

(MovieLens writes "Matrix, The (1999)", with the article moved to the end. Typing `matrix` in the box finds it.)

### Reading the evaluation
`evaluate.py` hides each sampled user's last liked movie, feeds the 5 liked movies before it to the model, and checks whether the hidden one lands in the top 10. That is **Hit Rate@10**. It compares four models: content-only, collaborative-only, hybrid, and a **most-popular baseline**.

**Be honest about your numbers.** On real MovieLens the popularity baseline is surprisingly strong, and hybrid may or may not beat it. Whatever you get, report it truthfully; it's still a strong signal that you evaluated rigorously. If hybrid loses, experiment with `alpha`, `shrinkage` and `min_ratings`, and write down what you learned. That is real data science, and interviewers prefer it to a suspiciously perfect number.

---

## 6. Push to GitHub

One-time setup (use your real name and the email on your GitHub account):
```bash
git config --global user.name "Vedika Banchhor"
git config --global user.email "you@example.com"
```

1. On github.com click **New repository**. Name it `movie-recommender`, set it **Public**, and **don't** tick "Add a README" (we already have one).
2. In the VS Code terminal, inside the project folder:

```bash
git init
git add .
git commit -m "Initial commit: hybrid movie recommender"
git branch -M main
git remote add origin https://github.com/YOUR-USERNAME/movie-recommender.git
git push -u origin main
```
Replace `YOUR-USERNAME`. If it asks you to sign in, use the browser prompt (or a Personal Access Token as the password).

Check that the files show up on your GitHub page.

**Good habit:** make small commits as you improve things (`git add . && git commit -m "Tune alpha" && git push`). A history of many meaningful commits looks far better than one giant commit.

---

## 7. Deploy (free) on Streamlit Community Cloud

1. Go to https://share.streamlit.io and **sign in with GitHub**.
2. Click **Create app** and choose to deploy from an existing GitHub repo.
3. Repository: `YOUR-USERNAME/movie-recommender`, Branch: `main`, Main file path: `app.py`.
4. Click **Deploy**. The first build takes a few minutes while it installs `requirements.txt`.
5. You get a public URL like `https://your-app-name.streamlit.app`.

Copy that link into the README (top line), your GitHub repo's **About** box (the ⚙ icon next to About), and your resume. Free apps go to sleep after inactivity and wake up when someone visits, so open the link yourself before sharing it with a recruiter.

If the deploy fails, the log on the right shows why. The most common causes are the data files missing from the repo or a typo in the main file path.

---

## 8. Make the GitHub page shine

- Take a **screenshot** of the running app, save it as `docs/screenshot.png`, and add `![App screenshot](docs/screenshot.png)` near the top of `README.md`.
- Put the **live demo link** and your **real evaluation table** in the README (placeholders are marked).
- In the repo's **About** panel add a one-line description and topics: `machine-learning`, `recommender-system`, `python`, `streamlit`, `pandas`, `scikit-learn`.
- **Pin** the repo on your GitHub profile (Profile → Customize your pins).
- Add a one-line link to the repo in your resume's header or project section.

---

## 9. Resume and interview

### Resume bullets (fill in your real numbers; delete any claim you can't back up)
**Movie Recommendation System** | Python, pandas, scikit-learn, Streamlit | [GitHub] · [Live demo]
- Built a hybrid recommender combining TF-IDF content similarity with mean-centred item-based collaborative filtering on MovieLens (100K ratings, 9.7K movies).
- Designed an on-demand similarity computation that avoids a 9.7K × 9.7K matrix, keeping memory under about 200 MB so it runs on a free hosting tier.
- Evaluated with leave-one-out Hit Rate@10 against a popularity baseline: **[your real numbers]**.
- Wrote 13 unit tests with pytest and deployed an interactive web app on Streamlit Community Cloud.

### Questions you should be able to answer
1. **Why hybrid?** Content handles cold start; collaborative captures taste patterns genres can't express.
2. **Why cosine, not Euclidean?** It compares direction, not magnitude, and suits sparse vectors.
3. **Why mean-centre?** It removes per-user rating-scale bias.
4. **What's shrinkage for?** Items with few ratings give unreliable similarity.
5. **How did you avoid data leakage in evaluation?** The hidden rating is removed from the training data before the model is built.
6. **What are the limitations?** The small dataset, no real-time learning, and popularity bias. Next steps would be matrix factorisation or embeddings.

---

## 10. Stretch goals (do one to stand out)

You mentioned LLMs, so the natural upgrade is:

1. **LLM-written explanations.** After the model picks the top 10, send the watched list plus the recommendations to Claude's API and ask for one friendly sentence per movie on why it fits. Keep the ranking classical (fast, testable) and use the LLM only for language. Store the API key in an environment variable or Streamlit Secrets, **never** in GitHub.
2. **Embeddings.** Replace TF-IDF with sentence-embedding vectors of movie descriptions, and compare the Hit Rate.
3. **Natural-language search.** "Something like Interstellar but lighter" turned into a ranked list.
4. **Matrix factorisation** (SVD) as a third signal, compared in `evaluate.py`.

Do the core project first, deploy it, then add one stretch goal in a new branch.
