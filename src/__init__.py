"""
Flipkart Sentiment Analysis - Package Initializer
"""

import sys
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

__version__ = "1.0.0"
__author__ = "Data Science Capstone Team"
__description__ = "Sentiment Analysis on Flipkart Product Reviews"

# Import key functions for easier access
from .preprocess import (
    clean_text,
    categorize_product,
    extract_aspects,
    preprocess_data,
    load_and_preprocess,
    get_dataset_stats
)

from .sentiment import (
    analyze_sentiment,
    add_sentiment_to_dataframe,
    get_sentiment_summary
)

from .analysis import (
    get_category_stats,
    get_brand_stats,
    get_aspect_analysis,
    get_sentiment_by_rating,
    get_correlation_analysis
)

from .visualization import (
    setup_plot_style,
    create_rating_distribution,
    create_sentiment_distribution,
    create_category_analysis,
    create_aspect_analysis,
    create_correlation_heatmap,
    create_brand_analysis,
    create_wordcloud,
    create_complete_dashboard
)

# Define what gets exported
__all__ = [
    'clean_text',
    'categorize_product',
    'extract_aspects',
    'preprocess_data',
    'load_and_preprocess',
    'get_dataset_stats',
    'analyze_sentiment',
    'add_sentiment_to_dataframe',
    'get_sentiment_summary',
    'get_category_stats',
    'get_brand_stats',
    'get_aspect_analysis',
    'get_sentiment_by_rating',
    'get_correlation_analysis',
    'setup_plot_style',
    'create_rating_distribution',
    'create_sentiment_distribution',
    'create_category_analysis',
    'create_aspect_analysis',
    'create_correlation_heatmap',
    'create_brand_analysis',
    'create_wordcloud',
    'create_complete_dashboard'
]

print(f"📦 Loading Flipkart Sentiment Analysis Package v{__version__}")
print(f"👤 Author: {__author__}")
print("-" * 50)