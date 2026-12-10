# MovieMood

<img src="assets/moviemood_logo.png" alt="MovieMood logo" width="600">

UC Berkeley W210 Capstone Project for MIDS. Movie recommendation MVP that infers a user's mood from their recent song playlist and recommends a set of movies to watch. Group members include Neta Tartakovsky, Josie Ruggieri, Sumedh Shah, Neil Prabhu, and Will Dudek. Idea and web app done by Neta, primary data science work (model design & building) done by Sumedh, model validation done by Will & Josie, and ML deployment done by Neil. 

> Migrated from the UC Berkeley W210 capstone repo, which isn't public, so history starts here.

## Try it live

[Open the MovieMood app](https://moviemood.streamlit.app/)

## How it works

MovieMood infers your mood from a music playlist and maps it to movies with the same mood profile. It pulls key audio features for the playlist from the Spotify API and matches them against 30+ years of movies from OMDB and Wikipedia. Plot summaries are scored for four moods (happy, sad, energetic, calm) with GPT-3.5, playlists are classified into the same moods, and cosine similarity matches the two — then a genre prediction filters the list down to the top 5 movies.

## Behind the Scenes

![MovieMood system diagram](assets/moviemood_flowchart.png)

Full walkthrough on the app: [Behind the Scenes](https://moviemood.streamlit.app/Behind_the_Scenes)

## Evaluation

MovieMood is an MVP. The end-to-end problem has no labeled
ground truth, so validation combined model metrics,
qualitative checks, and a small beta test.

- **Music → mood:** two binary classifiers (happy/sad and
  energetic/calm) replaced an initial 4-class model, using
  regularization and scaling. Best F1: 0.82 (happy/sad)
  and 0.99 (energetic/calm), both Random Forest.
- **Music → movie genre:** LightGBM, AUC 0.64-0.78 across
  six genres (Action 0.64, Comedy 0.73, Drama 0.67,
  Horror 0.67, Romance 0.78, Sci-Fi 0.68).
- **Qualitative checks:** upbeat pop mapped sensibly to
  action, comedy, and rom-coms; chill music mapped to
  horror, which we flagged as a miss.
- **Beta test (~20 users):** testers uploaded a Spotify
  playlist, received 5 recommendations, and rated them
  1-5. After adding genre/rating/IMDb filters, movie
  details, and playlist-cluster detection, ratings
  improved from 3/5 to 4/5 on both "likely to watch" and
  "matches my mood."

## Limitations

- Small beta sample (~20 users), self-reported ratings,
  and no baseline comparison.
- Genre training labels are noisy: every song in a
  soundtrack inherits the movie's primary genre. The
  genre model is modest, and sample outputs skew toward
  Comedy for pop playlists.
- Plot moods come from GPT-3.5 prompts [confirm: not
  validated against human labels].
- Depends on Spotify audio features, so it is subject to
  Spotify API availability.

## Next steps

Cross-platform support (Apple Music, Amazon Music, etc.),
a lyrics theme layer mapping key phrases to plot
summaries, and feeding user feedback back into
recommendations.

## Run it locally

```bash
streamlit run src/main.py
```

## Reports

- [Original project proposal (PDF)](reports/original_project_proposal.pdf)

# Project Organization

    ├── README.md          <- The top-level README describing the project aims
    ├── data
    │   ├── raw            <- Data from third party sources.
    │   ├── interim        <- Intermediate data that has been transformed.
    │   └── processed      <- The final, canonical data sets for modeling.
    ├── notebooks          <- .ipynb notebooks. 
    ├── references         <- Data dictionaries, manuals, and all other explanatory materials.
    ├── reports            <- Generated analysis as HTML, PDF, LaTeX, etc.
    └── src                <- Source code for use in this project.
        └── data           <- Scripts to download or generate data
