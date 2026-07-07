"""
Data analysis module
"""

import pandas as pd
import numpy as np
from src.config import BRANDS, PRODUCT_ASPECTS

def get_category_stats(df):
    """
    Get statistics by product category
    
    Args:
        df: Dataframe with category column
    
    Returns:
        Dataframe with category statistics
    """
    if 'category' not in df.columns:
        return pd.DataFrame()
    
    stats = df.groupby('category').agg({
        'Rating': ['mean', 'count', 'median'],
        'review_length': 'mean',
        'polarity': 'mean' if 'polarity' in df.columns else 'count'
    }).round(2)
    
    stats.columns = ['avg_rating', 'review_count', 'median_rating', 
                     'avg_review_length', 'avg_polarity']
    stats = stats.sort_values('avg_rating', ascending=False)
    
    return stats

def get_brand_stats(df):
    """
    Get statistics by brand
    
    Args:
        df: Dataframe with product names
    
    Returns:
        Dataframe with brand statistics
    """
    brand_data = []
    
    for brand in BRANDS:
        brand_reviews = df[df['Product_name'].str.contains(brand, case=False, na=False)]
        if len(brand_reviews) > 5:
            brand_data.append({
                'Brand': brand,
                'Review_Count': len(brand_reviews),
                'Avg_Rating': brand_reviews['Rating'].mean(),
                'Median_Rating': brand_reviews['Rating'].median(),
                'Positive_Count': len(brand_reviews[brand_reviews['sentiment'] == 'Positive']) if 'sentiment' in brand_reviews.columns else 0,
                'Avg_Review_Length': brand_reviews['review_length'].mean()
            })
    
    brand_df = pd.DataFrame(brand_data)
    if not brand_df.empty:
        brand_df['Positive_Percent'] = (brand_df['Positive_Count'] / brand_df['Review_Count'] * 100).round(1)
        brand_df = brand_df.sort_values('Avg_Rating', ascending=False)
    
    return brand_df

def get_aspect_analysis(df):
    """
    Analyze product aspects
    
    Args:
        df: Dataframe with aspects column
    
    Returns:
        Dictionary with aspect statistics
    """
    if 'aspects' not in df.columns:
        return {}
    
    # Flatten all aspects
    all_aspects = []
    for aspects in df['aspects']:
        all_aspects.extend(aspects)
    
    aspect_counts = pd.Series(all_aspects).value_counts()
    
    # Calculate rating for each aspect
    aspect_ratings = {}
    for aspect in PRODUCT_ASPECTS:
        reviews_with_aspect = df[df['aspects'].apply(lambda x: aspect in x)]
        if len(reviews_with_aspect) > 0:
            aspect_ratings[aspect] = {
                'count': len(reviews_with_aspect),
                'avg_rating': reviews_with_aspect['Rating'].mean(),
                'positive_percent': len(reviews_with_aspect[reviews_with_aspect['sentiment'] == 'Positive']) / len(reviews_with_aspect) * 100 if 'sentiment' in reviews_with_aspect.columns else 0
            }
    
    return {
        'aspect_counts': aspect_counts,
        'aspect_ratings': aspect_ratings
    }

def get_sentiment_by_rating(df):
    """
    Analyze sentiment distribution by rating
    
    Args:
        df: Dataframe with sentiment and rating columns
    
    Returns:
        Cross-tabulation of sentiment by rating
    """
    if 'sentiment' not in df.columns or 'Rating' not in df.columns:
        return pd.DataFrame()
    
    return pd.crosstab(df['sentiment'], df['Rating'])

def get_correlation_analysis(df):
    """
    Calculate correlations between numerical features
    
    Args:
        df: Dataframe with numerical columns
    
    Returns:
        Correlation matrix
    """
    numerical_cols = ['Rating', 'review_length']
    if 'polarity' in df.columns:
        numerical_cols.append('polarity')
    if 'subjectivity' in df.columns:
        numerical_cols.append('subjectivity')
    
    return df[numerical_cols].corr()