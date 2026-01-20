import praw
from praw.models import MoreComments
import json
import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.multioutput import MultiOutputClassifier
from sklearn.pipeline import Pipeline
import matplotlib.pyplot as plt
import seaborn as sns

nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

with open("configs/praw_config.json") as f:
    creds = json.load(f)

reddit = praw.Reddit(
    client_id = creds["client_id"],
    client_secret = creds["client_secret"],
    username = creds["username"],
    password = creds["password"],
    user_agent = creds["user_agent"]
)
reddit.read_only = True

def clean_text(text):
    """Clean and preprocess text data"""
    if not isinstance(text, str):
        return ""
    
    text = text.lower()
    text = re.sub(r"http\S+|www\S+|https\S+", '', text, flags=re.MULTILINE)
    text = re.sub(r"\@\w+|\#", '', text)
    text = re.sub(r"[^\w\s]", '', text)
    text = re.sub(r"\d+", '', text)
    text = ' '.join([word for word in text.split() if word not in stop_words])
    return text

def load_and_preprocess_data():
    """Load and preprocess Kaggle dataset"""
    train = pd.read_csv("data/train.csv")
    test = pd.read_csv("data/test.csv")
    
    train["clean_text"] = train["comment_text"].apply(clean_text)
    test["clean_text"] = test["comment_text"].apply(clean_text)
    
    label_cols = ['toxic', 'severe_toxic', 'obscene', 'threat', 'insult', 'identity_hate']
    
    return train, test, label_cols

def train_toxicity_model(train, label_cols):
    X_train, X_test, y_train, y_test = train_test_split(
        train["clean_text"], 
        train[label_cols], 
        test_size=0.2, 
        random_state=42
    )
    
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=10000)),
        ('clf', MultiOutputClassifier(LogisticRegression(max_iter=1000)))
    ])
    
    pipeline.fit(X_train, y_train)
    
    y_pred = pipeline.predict(X_test)
    print("\nModel Evaluation:")
    for i, label in enumerate(label_cols):
        print(f"\n{label} classification report:")
        print(classification_report(y_test[label], y_pred[:, i]))
    
    return pipeline

def scrape_reddit_data(subreddits, limit=10, num_comments=10):
    """Scrape data from Reddit subreddits"""
    all_posts = {}
    
    for subreddit_name in subreddits:
        subreddit = reddit.subreddit(subreddit_name)
        top_posts = subreddit.top(time_filter="month", limit=limit)

        subreddit_posts = []
        for post in top_posts:
            comments = []
            for i, comment in enumerate(post.comments):
                if i >= num_comments:
                    break
                if isinstance(comment, MoreComments):
                    continue
                comments.append(comment.body)

            post_info = {
                "game_id": subreddit_name,
                "title": post.title,
                "selftext": post.selftext,
                "comments": comments,
            }
            subreddit_posts.append(post_info)

        all_posts[subreddit_name] = subreddit_posts
        print(f"Collected {len(subreddit_posts)} posts and {num_comments} comments from r/{subreddit_name}")
    
    return all_posts

def analyze_subreddit_toxicity(model, reddit_data, label_cols):
    """Analyze toxicity levels in subreddit comments"""
    results = []
    
    for subreddit, posts in reddit_data.items():
        for post in posts:
            for comment in post['comments']:
                cleaned_comment = clean_text(comment)
                if not cleaned_comment.strip():
                    continue
                
                predictions = model.predict_proba([cleaned_comment])
                result = {
                    'subreddit': subreddit,
                    'title': post['title'],
                    'comment': comment,
                    'clean_comment': cleaned_comment
                }
                for i, label in enumerate(label_cols):
                    result[f'{label}_prob'] = predictions[i][0][1]
                
                results.append(result)
    
    return pd.DataFrame(results)

def visualize_toxicity_results(results_df, label_cols):
    avg_toxicity = results_df.groupby('subreddit')[['toxic_prob', 'severe_toxic_prob', 
                                                  'obscene_prob', 'threat_prob', 
                                                  'insult_prob', 'identity_hate_prob']].mean()
    plt.figure(figsize=(12, 6))
    sns.barplot(data=avg_toxicity.reset_index().melt(id_vars='subreddit'), 
                x='subreddit', y='value', hue='variable')
    plt.title('Average Toxicity Probability by Subreddit')
    plt.ylabel('Probability')
    plt.xticks(rotation=45)
    plt.legend(title='Toxicity Type', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.savefig('output/toxicity_by_subreddit.png')
    plt.show()
    plt.figure(figsize=(10, 6))
    for label in label_cols:
        sns.kdeplot(data=results_df, x=f'{label}_prob', hue='subreddit', common_norm=False)
    plt.title('Distribution of Toxicity Probabilities')
    plt.xlabel('Probability')
    plt.tight_layout()
    plt.savefig('output/toxicity_distribution.png')

def main():
    subreddits_to_scrape = ["Minecraft", "DotA2", "FORTnITE", "leagueoflegends", "PathOfExile2","marvelrivals","thesims","tf2","Eldenring","Brawlstars","pokemongo"]
    
    limit = 10
    num_comments = 10
    
    print("Loading and preprocessing Kaggle dataset...")
    train, test, label_cols = load_and_preprocess_data()
    
    print("\nTraining toxicity classification model...")
    model = train_toxicity_model(train, label_cols)
    
    print("\nScraping Reddit data...")
    reddit_data = scrape_reddit_data(subreddits_to_scrape, limit, num_comments)

    with open("output/multi_subreddit_top_posts.json", "w", encoding="utf-8") as f:
        json.dump(reddit_data, f, indent=4)

    print("\nAnalyzing toxicity in Reddit comments...")
    results_df = analyze_subreddit_toxicity(model, reddit_data, label_cols)
    
    results_df.to_csv("output/toxicity_analysis_results.csv", index=False)
    
    print("\nVisualizing results...")
    visualize_toxicity_results(results_df, label_cols)
    
    print("\nSummary Statistics:")
    print(results_df.groupby('subreddit')[['toxic_prob', 'severe_toxic_prob']].mean().sort_values('toxic_prob', ascending=False))

if __name__ == "__main__":
    main()