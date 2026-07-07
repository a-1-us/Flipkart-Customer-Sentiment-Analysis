"""
Visualization Module for Flipkart Sentiment Analysis
"""

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
import os
from wordcloud import WordCloud

# Import project modules
from .config import FIGURES_PATH
from .analysis import get_brand_stats, get_correlation_analysis

def setup_plot_style():
    """Set up the common plotting style"""
    plt.style.use('seaborn-v0_8-darkgrid')
    sns.set_palette('husl')

def save_plot(fig, filename, save=False):
    """Helper to save or show plot"""
    if save:
        os.makedirs(FIGURES_PATH, exist_ok=True)
        fig.savefig(os.path.join(FIGURES_PATH, filename), bbox_inches='tight')
        plt.close(fig)
    else:
        plt.show()

def create_rating_distribution(df, save=False):
    """Create rating distribution plots"""
    setup_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    rating_counts = df['Rating'].value_counts().sort_index()
    colors = ['#FF4444', '#FF6B35', '#FFC107', '#4CAF50', '#2E7D32']
    
    bars = axes[0].bar(rating_counts.index, rating_counts.values, color=colors[:len(rating_counts)], edgecolor='black')
    axes[0].set_title('⭐ Rating Distribution', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Rating (Stars)')
    axes[0].set_ylabel('Number of Reviews')
    
    total = len(df)
    for bar, count in zip(bars, rating_counts.values):
        height = bar.get_height()
        axes[0].text(bar.get_x() + bar.get_width()/2., height + 3,
                     f'{count}\n({count/total*100:.1f}%)', 
                     ha='center', va='bottom', fontsize=9)
    
    axes[1].pie(rating_counts.values, labels=rating_counts.index,
                autopct='%1.1f%%', colors=colors[:len(rating_counts)], startangle=90,
                explode=[0.05]*len(rating_counts))
    axes[1].set_title('Rating Distribution (Pie)', fontsize=14, fontweight='bold')
    
    plt.tight_layout()
    save_plot(fig, 'rating_distribution.png', save)

def create_sentiment_distribution(df, save=False):
    """Create sentiment distribution plots"""
    setup_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    sentiment_counts = df['sentiment'].value_counts()
    colors_sentiment = {'Positive': '#4CAF50', 'Neutral': '#FFC107', 'Negative': '#FF4444'}
    
    pie_colors = [colors_sentiment.get(s, '#999999') for s in sentiment_counts.index]
    axes[0].pie(sentiment_counts.values, labels=sentiment_counts.index,
                autopct='%1.1f%%', colors=pie_colors,
                startangle=90, explode=[0.05] + [0]*(len(sentiment_counts)-1))
    axes[0].set_title('😊 Sentiment Distribution', fontsize=14, fontweight='bold')
    
    sns.barplot(x=list(sentiment_counts.index), y=list(sentiment_counts.values),
                palette=pie_colors, ax=axes[1])
    axes[1].set_title('Sentiment Counts', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Sentiment')
    axes[1].set_ylabel('Number of Reviews')
    
    for i, v in enumerate(sentiment_counts.values):
        axes[1].text(i, v + 3, str(v), ha='center', fontsize=10)
        
    plt.tight_layout()
    save_plot(fig, 'sentiment_distribution.png', save)

def create_category_analysis(df, save=False):
    """Create category analysis plots"""
    setup_plot_style()
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    category_counts = df['category'].value_counts()
    
    axes[0].pie(category_counts.values, labels=category_counts.index,
                autopct='%1.1f%%', colors=plt.cm.Set3(np.linspace(0, 1, len(category_counts))),
                startangle=90)
    axes[0].set_title('📦 Product Categories', fontsize=14, fontweight='bold')
    
    sns.barplot(x=list(category_counts.index), y=list(category_counts.values),
                palette='viridis', ax=axes[1])
    axes[1].set_title('Reviews by Category', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Category')
    axes[1].set_ylabel('Number of Reviews')
    axes[1].tick_params(axis='x', rotation=45)
    
    for i, v in enumerate(category_counts.values):
        axes[1].text(i, v + 3, str(v), ha='center', fontsize=10)
        
    plt.tight_layout()
    save_plot(fig, 'category_analysis.png', save)

def create_aspect_analysis(df, save=False):
    """Create aspect analysis plots"""
    setup_plot_style()
    if 'aspects' not in df.columns:
        return
    all_aspects = []
    for aspects in df['aspects']:
        if isinstance(aspects, list):
            all_aspects.extend(aspects)
            
    if not all_aspects:
        return
        
    aspect_counts = pd.Series(all_aspects).value_counts()
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    
    top_aspects = aspect_counts.head(10)
    axes[0].barh(top_aspects.index, top_aspects.values,
                 color=plt.cm.plasma(np.linspace(0.3, 0.9, len(top_aspects))))
    axes[0].set_title('🔍 Most Mentioned Aspects', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Frequency')
    
    for i, v in enumerate(top_aspects.values):
        axes[0].text(v + 0.1, i, str(v), va='center')
        
    aspect_ratings = []
    for aspect in top_aspects.index:
        reviews_with_aspect = df[df['aspects'].apply(lambda x: isinstance(x, list) and aspect in x)]
        if len(reviews_with_aspect) > 0:
            aspect_ratings.append({
                'Aspect': aspect,
                'Avg_Rating': reviews_with_aspect['Rating'].mean(),
                'Count': len(reviews_with_aspect)
            })
            
    if aspect_ratings:
        aspect_df = pd.DataFrame(aspect_ratings).sort_values('Avg_Rating')
        colors = plt.cm.RdYlGn_r(aspect_df['Avg_Rating'] / 5)
        axes[1].barh(aspect_df['Aspect'], aspect_df['Avg_Rating'], color=colors)
        axes[1].set_title('📊 Average Rating by Aspect', fontsize=14, fontweight='bold')
        axes[1].set_xlabel('Average Rating')
        axes[1].set_xlim(3.5, 5.0)
        
        for i, v in enumerate(aspect_df['Avg_Rating']):
            axes[1].text(v + 0.02, i, f'{v:.2f}', va='center', fontsize=10)
            
    plt.tight_layout()
    save_plot(fig, 'aspect_analysis.png', save)

def create_brand_analysis(df, save=False):
    """Create brand analysis plots"""
    setup_plot_style()
    brand_stats = get_brand_stats(df)
    if brand_stats.empty:
        return
        
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))
    top_brands = brand_stats.head(10)
    top_brands_rev = top_brands.iloc[::-1]
    
    colors = plt.cm.RdYlGn_r(top_brands_rev['Avg_Rating'] / 5)
    axes[0].barh(top_brands_rev['Brand'], top_brands_rev['Avg_Rating'], color=colors)
    axes[0].set_title('🏆 Top Brands by Rating', fontsize=14, fontweight='bold')
    axes[0].set_xlabel('Average Rating')
    axes[0].set_xlim(3.5, 5.0)
    
    for i, v in enumerate(top_brands_rev['Avg_Rating']):
        axes[0].text(v + 0.02, i, f'{v:.2f}', va='center')
        
    axes[1].barh(top_brands_rev['Brand'], top_brands_rev['Review_Count'],
                 color=plt.cm.Blues(top_brands_rev['Review_Count'] / max(top_brands_rev['Review_Count'])))
    axes[1].set_title('📊 Review Count by Brand', fontsize=14, fontweight='bold')
    axes[1].set_xlabel('Number of Reviews')
    
    for i, v in enumerate(top_brands_rev['Review_Count']):
        axes[1].text(v + 1, i, str(v), va='center')
        
    plt.tight_layout()
    save_plot(fig, 'brand_analysis.png', save)

def create_correlation_heatmap(df, save=False):
    """Create correlation heatmap"""
    setup_plot_style()
    correlation = get_correlation_analysis(df)
    if correlation.empty:
        return
        
    fig = plt.figure(figsize=(8, 6))
    sns.heatmap(correlation, annot=True, fmt='.2f', cmap='coolwarm',
                center=0, square=True)
    plt.title('📈 Correlation Heatmap', fontsize=14, fontweight='bold')
    plt.tight_layout()
    save_plot(fig, 'correlation_heatmap.png', save)

def create_wordcloud(df, sentiment_type='all', save=False):
    """Create wordcloud for reviews"""
    setup_plot_style()
    if sentiment_type == 'all':
        text = ' '.join(df['clean_review'].dropna().astype(str).tolist())
        title = 'All Reviews Word Cloud'
        filename = 'wordcloud_all.png'
    else:
        text = ' '.join(df[df['sentiment'] == sentiment_type]['clean_review'].dropna().astype(str).tolist())
        title = f'{sentiment_type} Reviews Word Cloud'
        filename = f'wordcloud_{sentiment_type.lower()}.png'
        
    if not text.strip():
        return
        
    fig = plt.figure(figsize=(10, 6))
    wordcloud = WordCloud(width=800, height=400,
                          background_color='white',
                          colormap='viridis',
                          max_words=150).generate(text)
    plt.imshow(wordcloud, interpolation='bilinear')
    plt.axis('off')
    plt.title(title, fontsize=16, fontweight='bold')
    plt.tight_layout()
    save_plot(fig, filename, save)

def create_complete_dashboard(df, save=False):
    """Generate all visualization dashboard plots"""
    create_rating_distribution(df, save=save)
    create_sentiment_distribution(df, save=save)
    create_category_analysis(df, save=save)
    create_aspect_analysis(df, save=save)
    create_brand_analysis(df, save=save)
    create_correlation_heatmap(df, save=save)
    create_wordcloud(df, 'all', save=save)
    create_wordcloud(df, 'Positive', save=save)
    create_wordcloud(df, 'Negative', save=save)