# MovieMood

<img src="assets/moviemood_logo.png" alt="MovieMood logo" width="600">

UC Berkeley W210 Capstone Project for MIDS. Movie recommendation MVP that infers a user's mood from their recent song playlist and recommends a set of movies to watch. Group members include Neta Tartakovsky, Josie Ruggieri, Sumedh Shah, Neil Prabhu, and Will Dudek.

> Migrated from the UC Berkeley W210 capstone repo, which isn't public, so history starts here.

## Try it live

[Open the MovieMood app](https://moviemood.streamlit.app/)

## How it works

MovieMood infers your mood from a music playlist and maps it to movies with the same mood profile. It pulls key audio features for the playlist from the Spotify API and matches them against 30+ years of movies from OMDB and Wikipedia. Plot summaries are scored for four moods (happy, sad, energetic, calm) with GPT-3.5, playlists are classified into the same moods, and cosine similarity matches the two — then a genre prediction filters the list down to the top 5 movies.

## Behind the Scenes

![MovieMood system diagram](assets/moviemood_flowchart.png)

Full walkthrough on the app: [Behind the Scenes](https://moviemood.streamlit.app/Behind_the_Scenes)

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
