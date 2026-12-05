# Olympics Sentiment Analysis

This repository contains a Jupyter Notebook that explores tweets from the Tokyo 2020 Olympics. It loads `tokyo_2020_tweets.csv`, cleans tweet text, builds a TF-IDF matrix, fits a five-topic LDA model, scores sentiment with VADER, and compares average sentiment and tweet volume by sport. A second part maps `user_location` values to countries and groups them by continent.

The repository contains the notebook and the tweet CSV only. There is no application, package manifest, or test suite. The notebook uses a Kaggle input path, so the CSV path must be adjusted or recreated before running it locally.

## Dataset

`tokyo_2020_tweets.csv` contains one row per tweet with this header:

```text
id,user_name,user_location,user_description,user_created,user_followers,user_friends,user_favourites,user_verified,date,text,hashtags,source,retweets,favorites,is_retweet
```

The columns include tweet text, timestamp, hashtags, engagement counts, and user metadata such as location, follower counts, and verification status. Review privacy and platform terms before redistributing the data or derived user-level output.

## What the Notebook Does

1. Loads the CSV with pandas and inspects the columns and tweet text.
2. Preprocesses each tweet: removes URLs and non-alphabetic characters, lowercases, tokenizes with a regular expression, removes NLTK English stopwords, and applies Lancaster stemming.
3. Vectorizes the processed tweets with TF-IDF using unigrams and bigrams and a maximum of 500 features.
4. Fits a five-topic Latent Dirichlet Allocation model with `random_state=42` and prints the top words per topic.
5. Assigns each tweet to its highest-probability topic and plots the topic distribution and per-topic word clouds.
6. Scores each processed tweet with VADER's compound sentiment score.
7. Filters tweets by a list of sport keywords, then plots average sentiment and tweet volume per sport and computes their correlation.
8. Maps `user_location` strings to countries with geonamescache, groups them with a manual country-to-continent map, and plots continent and Asian-country frequencies.

The notebook produces descriptive charts and printed topic terms. It does not train a supervised classifier or report accuracy for the topic model or VADER scores.

## Tech Stack

- Python and Jupyter Notebook.
- pandas for data loading and aggregation.
- scikit-learn for TF-IDF vectorization and LDA.
- NLTK for stopwords, tokenization data, and Lancaster stemming.
- VADER Sentiment for lexicon-based sentiment scores.
- geonamescache for country matching.
- matplotlib and wordcloud for charts and word clouds.
- tqdm for progress output.

No dependency versions are pinned because the repository has no requirements file or lockfile.

## Getting Started

Prerequisites:

- Python 3 with Jupyter Notebook or JupyterLab.
- The libraries imported by the notebook: pandas, scikit-learn, NLTK, matplotlib, wordcloud, tqdm, VADER Sentiment, and geonamescache.

The notebook includes two install cells with these commands:

```sh
pip install vaderSentiment
pip install geonamescache
```

The other imported libraries must already be installed in the environment. The notebook also downloads the NLTK `punkt` and `stopwords` resources on its first run.

Open the notebook:

```sh
jupyter notebook Olympics-Sentiment.ipynb
```

Before running all cells, change the CSV paths from the Kaggle location:

```text
/kaggle/input/tokyo-olympics-2020-tweets/tokyo_2020_tweets.csv
```

to the local `tokyo_2020_tweets.csv`, or recreate that Kaggle input directory. The notebook reads the file in two cells, so update both.

## Outputs

- Top words for each of the five LDA topics.
- Topic-distribution bar chart and per-topic word clouds.
- Average VADER sentiment by sport and tweet volume by sport.
- Correlation between average sentiment and tweet volume across sports.
- Continent frequency chart and counts for countries in Asia.

## Notes and Limitations

- The analysis is exploratory; the notebook does not report model accuracy, validation metrics, or statistical significance.
- VADER is a lexicon-based sentiment tool, and sport names are matched by keyword containment, so results depend on the tweet sample and preprocessing choices.
- Topic labels are numeric and require manual interpretation.
- The location matching only recognizes country names found by geonamescache; unmatched locations are grouped as `Unknown`.
- The CSV path is Kaggle-specific and must be changed for a local run.
- No tests, license file, or dependency lockfile are present.
- No demo URL is listed.
