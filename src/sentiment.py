"""
Sentiment analysis module
"""

from textblob import TextBlob
import pandas as pd
from src.config import POSITIVE_THRESHOLD, NEGATIVE_THRESHOLD

def analyze_sentiment(text):
    """
    Analyze sentiment of a text using TextBlob
    
    Args:
        text: Text to analyze
    
    Returns:
        Tuple of (sentiment_label, polarity, subjectivity)
    """
    if pd.isna(text) or str(text).strip() == '':
        return 'Neutral', 0.0, 0.0
    
    blob = TextBlob(str(text))
    polarity = blob.sentiment.polarity
    subjectivity = blob.sentiment.subjectivity
    
    if polarity > POSITIVE_THRESHOLD:
        sentiment = 'Positive'
    elif polarity < NEGATIVE_THRESHOLD:
        sentiment = 'Negative'
    else:
        sentiment = 'Neutral'
    
    return sentiment, polarity, subjectivity

def add_sentiment_to_dataframe(df):
    """
    Add sentiment analysis columns to dataframe
    
    Args:
        df: Dataframe with review text
    
    Returns:
        Dataframe with sentiment columns
    """
    # Make a copy
    data = df.copy()
    
    # Apply sentiment analysis
    results = data['Review'].apply(analyze_sentiment)
    
    # Extract results
    data['sentiment'] = results.apply(lambda x: x[0])
    data['polarity'] = results.apply(lambda x: x[1])
    data['subjectivity'] = results.apply(lambda x: x[2])
    
    return data

def get_sentiment_summary(df):
    """
    Get sentiment statistics
    
    Args:
        df: Dataframe with sentiment column
    
    Returns:
        Dictionary of sentiment statistics
    """
    if 'sentiment' not in df.columns:
        return {}
    
    sentiment_counts = df['sentiment'].value_counts()
    
    summary = {
        'total': len(df),
        'positive_count': sentiment_counts.get('Positive', 0),
        'neutral_count': sentiment_counts.get('Neutral', 0),
        'negative_count': sentiment_counts.get('Negative', 0),
        'positive_percent': sentiment_counts.get('Positive', 0) / len(df) * 100,
        'neutral_percent': sentiment_counts.get('Neutral', 0) / len(df) * 100,
        'negative_percent': sentiment_counts.get('Negative', 0) / len(df) * 100,
        'avg_polarity': df['polarity'].mean() if 'polarity' in df.columns else 0,
        'avg_subjectivity': df['subjectivity'].mean() if 'subjectivity' in df.columns else 0
    }
    
    return summary