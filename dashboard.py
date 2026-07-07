"""
Simple Dashboard - Using Matplotlib instead of Dash
Run this to see visualizations without Dash
"""

import sys
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

# Import project modules
import sys
import os
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.config import DATA_PATH
from src.preprocess import load_and_preprocess
from src.sentiment import add_sentiment_to_dataframe
from src.visualization import create_complete_dashboard

def main():
    """Run simple dashboard"""
    print("="*60)
    print("📊 Flipkart Sentiment Analysis - Simple Dashboard")
    print("="*60)
    
    # Load data
    print("\n📂 Loading data...")
    try:
        df = load_and_preprocess(DATA_PATH)
        df = add_sentiment_to_dataframe(df)
        print(f"✅ Loaded {len(df)} reviews")
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        return
    
    # Create visualizations
    print("\n📊 Generating visualizations...")
    create_complete_dashboard(df, save=True)
    
    print("\n✅ Dashboard saved to: outputs/figures/")
    print("📁 Check the figures folder for all visualizations")
    print("="*60)

if __name__ == '__main__':
    main()