"""
Data preprocessing module
"""

import pandas as pd
import re
import os
from src.config import CATEGORIES, PRODUCT_ASPECTS, DATA_PATH

def clean_text(text):
    """
    Clean and preprocess review text
    
    Args:
        text: Raw review text
    
    Returns:
        Cleaned text
    """
    if pd.isna(text):
        return ""
    
    # Convert to lowercase
    text = str(text).lower()
    
    # Remove special characters and numbers
    text = re.sub(r'[^a-zA-Z\s]', '', text)
    
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    
    return text

def categorize_product(product_name):
    """
    Categorize product based on name
    
    Args:
        product_name: Product name string
    
    Returns:
        Category name
    """
    if pd.isna(product_name):
        return 'Other'
    
    name = str(product_name).lower()
    
    for category, keywords in CATEGORIES.items():
        if any(kw in name for kw in keywords):
            return category
    
    return 'Other'

def extract_aspects(text):
    """
    Extract product aspects mentioned in review
    
    Args:
        text: Review text
    
    Returns:
        List of mentioned aspects
    """
    if pd.isna(text):
        return []
    
    text = str(text).lower()
    found = []
    
    for aspect in PRODUCT_ASPECTS:
        if aspect in text:
            found.append(aspect)
    
    return found

def preprocess_data(df):
    """
    Complete preprocessing pipeline
    
    Args:
        df: Raw dataframe
    
    Returns:
        Preprocessed dataframe
    """
    # Make a copy
    data = df.copy()
    
    # Clean text
    data['clean_review'] = data['Review'].apply(clean_text)
    
    # Calculate review length
    data['review_length'] = data['Review'].apply(lambda x: len(str(x).split()))
    
    # Categorize products
    data['category'] = data['Product_name'].apply(categorize_product)
    
    # Extract aspects
    data['aspects'] = data['Review'].apply(extract_aspects)
    
    return data

def load_and_preprocess(data_path=None):
    """
    Load and preprocess data from CSV
    
    Args:
        data_path: Path to CSV file (uses DATA_PATH from config if None)
    
    Returns:
        Preprocessed dataframe
    """
    if data_path is None:
        data_path = DATA_PATH
    
    # Load data
    if not os.path.exists(data_path):
        raise FileNotFoundError(f"Data file not found at: {data_path}")
    
    df = pd.read_csv(data_path, index_col=0)
    
    # Preprocess
    df = preprocess_data(df)
    
    return df

def get_dataset_stats(df):
    """
    Get basic statistics about the dataset
    
    Args:
        df: Preprocessed dataframe
    
    Returns:
        Dictionary of statistics
    """
    stats = {
        'total_reviews': len(df),
        'avg_rating': df['Rating'].mean(),
        'median_rating': df['Rating'].median(),
        'most_common_rating': df['Rating'].mode()[0],
        'avg_review_length': df['review_length'].mean(),
        'unique_products': df['Product_name'].nunique(),
        'categories': df['category'].nunique()
    }
    
    return stats