import pandas as pd
from recommender import evaluate as ev

movies = pd.read_csv("data/movies.csv")
ratings = pd.read_csv("data/ratings.csv")
tags = pd.read_csv("data/tags.csv")

ev.CONFIGS = {f"alpha={a}": a for a in (0.5, 0.7, 0.8, 0.9, 1.0)}
print(ev.run_evaluation(movies, ratings, tags, n_users=600).to_string(index=False))