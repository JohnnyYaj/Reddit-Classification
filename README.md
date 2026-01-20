# Reddit Toxicity Classification

A machine learning project that analyzes toxicity levels in Reddit gaming community comments using natural language processing and multi-label classification.

## Overview

This project trains a toxicity classification model on the Kaggle Toxic Comment Classification dataset and applies it to analyze toxicity patterns across various gaming subreddits. The model identifies six types of toxic behavior: toxic, severe toxic, obscene, threat, insult, and identity hate.

## Features

- Multi-label toxicity classification using TF-IDF and Logistic Regression
- Reddit data scraping from multiple gaming subreddits
- Automated text preprocessing and cleaning
- Toxicity probability analysis across different communities
- Visualization of toxicity patterns by subreddit
- CSV export of detailed analysis results

## Requirements

```
praw
pandas
scikit-learn
nltk
matplotlib
seaborn
```

Install dependencies:
```bash
pip install praw pandas scikit-learn nltk matplotlib seaborn
```

## Setup

### 1. Reddit API Credentials

Create a `configs/praw_config.json` file with your Reddit API credentials:

```json
{
    "client_id": "your_client_id",
    "client_secret": "your_client_secret",
    "username": "your_reddit_username",
    "password": "your_reddit_password",
    "user_agent": "your_app_name/1.0"
}
```

To get Reddit API credentials:
1. Go to https://www.reddit.com/prefs/apps
2. Click "Create App" or "Create Another App"
3. Select "script" as the app type
4. Fill in the required fields and create the app
5. Use the generated client_id and client_secret

### 2. Dataset

Download the Kaggle Toxic Comment Classification Challenge dataset and place the files in a `data/` directory:
- `data/train.csv`
- `data/test.csv`

Dataset: https://www.kaggle.com/c/jigsaw-toxic-comment-classification-challenge

### 3. Directory Structure

Create the following directories:
```
project/
├── configs/
│   └── praw_config.json
├── data/
│   ├── train.csv
│   └── test.csv
├── output/
└── RedditClassification.py
```

## Usage

Run the script:
```bash
python RedditClassification.py
```

The script will:
1. Load and preprocess the Kaggle dataset
2. Train a multi-output toxicity classification model
3. Scrape top posts and comments from specified gaming subreddits
4. Analyze toxicity levels in the scraped comments
5. Generate visualizations and save results

## Output

The script generates:
- `output/multi_subreddit_top_posts.json` - Raw scraped Reddit data
- `output/toxicity_analysis_results.csv` - Detailed toxicity predictions for each comment
- `output/toxicity_by_subreddit.png` - Bar chart of average toxicity by subreddit
- `output/toxicity_distribution.png` - Distribution plots of toxicity probabilities

## Configuration

Modify the following variables in `main()` to customize the analysis:

- `subreddits_to_scrape` - List of subreddit names to analyze
- `limit` - Number of top posts to scrape per subreddit
- `num_comments` - Number of comments to collect per post

## Toxicity Categories

The model classifies comments across six categories:
- **toxic** - General toxicity
- **severe_toxic** - Severe toxic language
- **obscene** - Obscene or vulgar language
- **threat** - Threatening language
- **insult** - Insulting comments
- **identity_hate** - Identity-based hate speech

## Model Details

- **Vectorization**: TF-IDF with 10,000 max features
- **Classifier**: Multi-output Logistic Regression
- **Train/Test Split**: 80/20
- **Text Preprocessing**: Lowercasing, URL removal, special character removal, stopword removal

## Ethical Considerations

This project is designed for research and educational purposes to understand community dynamics. When using this tool:
- Respect Reddit's Terms of Service and API guidelines
- Do not use results to harass or target individuals or communities
- Consider the context and limitations of automated toxicity detection
- Be aware that toxicity models may have biases

## License

This project is for educational purposes. Please respect the licenses of the underlying datasets and APIs used.
