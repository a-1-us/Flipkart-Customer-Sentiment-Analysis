"""
Main execution file - Complete Flipkart Sentiment Analysis Pipeline
Run this file to execute the complete project from start to finish
"""

import sys
if hasattr(sys.stdout, 'reconfigure'):
    sys.stdout.reconfigure(encoding='utf-8')

import pandas as pd
import numpy as np
import os
import sys
import warnings
warnings.filterwarnings('ignore')

# Add src to path for imports
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# Import project modules
from src.config import DATA_PATH, FIGURES_PATH, REPORTS_PATH
from src.preprocess import load_and_preprocess, get_dataset_stats, preprocess_data
from src.sentiment import add_sentiment_to_dataframe, get_sentiment_summary, analyze_sentiment
from src.analysis import (get_category_stats, get_brand_stats, 
                         get_aspect_analysis, get_sentiment_by_rating,
                         get_correlation_analysis)
from src.visualization import (create_complete_dashboard, create_wordcloud,
                               create_brand_analysis, create_aspect_analysis,
                               create_rating_distribution, create_sentiment_distribution,
                               create_category_analysis, create_correlation_heatmap)


def print_header(message, char='='):
    """Print a formatted header"""
    print("\n" + char * 80)
    print(f" {message}")
    print(char * 80)


def print_section(message):
    """Print a section header"""
    print("\n" + "-" * 60)
    print(f" {message}")
    print("-" * 60)


def generate_text_report(df, stats, sentiment_summary, category_stats, 
                         brand_stats, aspect_analysis, correlation):
    """Generate a complete text report"""
    
    report = []
    report.append("=" * 80)
    report.append("FLIPKART SENTIMENT ANALYSIS - COMPLETE REPORT")
    report.append("=" * 80)
    report.append(f"\nReport Generated: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append(f"Total Reviews Analyzed: {len(df):,}")
    
    # 1. Dataset Overview
    report.append("\n" + "-" * 40)
    report.append("1. DATASET OVERVIEW")
    report.append("-" * 40)
    report.append(f"Total Reviews: {stats['total_reviews']:,}")
    report.append(f"Average Rating: {stats['avg_rating']:.2f} ★")
    report.append(f"Median Rating: {stats['median_rating']:.0f} ★")
    report.append(f"Most Common Rating: {stats['most_common_rating']} ★")
    report.append(f"Average Review Length: {stats['avg_review_length']:.1f} words")
    report.append(f"Unique Products: {stats['unique_products']}")
    report.append(f"Product Categories: {stats['categories']}")
    
    # 2. Sentiment Analysis
    report.append("\n" + "-" * 40)
    report.append("2. SENTIMENT ANALYSIS")
    report.append("-" * 40)
    report.append(f"Positive Reviews: {sentiment_summary['positive_count']:,} ({sentiment_summary['positive_percent']:.1f}%)")
    report.append(f"Neutral Reviews: {sentiment_summary['neutral_count']:,} ({sentiment_summary['neutral_percent']:.1f}%)")
    report.append(f"Negative Reviews: {sentiment_summary['negative_count']:,} ({sentiment_summary['negative_percent']:.1f}%)")
    report.append(f"Average Polarity: {sentiment_summary.get('avg_polarity', 0):.3f}")
    report.append(f"Average Subjectivity: {sentiment_summary.get('avg_subjectivity', 0):.3f}")
    
    # 3. Category Analysis
    report.append("\n" + "-" * 40)
    report.append("3. CATEGORY ANALYSIS")
    report.append("-" * 40)
    if not category_stats.empty:
        for idx, row in category_stats.iterrows():
            report.append(f"\n{idx}:")
            report.append(f"  Reviews: {row['review_count']}")
            report.append(f"  Avg Rating: {row['avg_rating']:.2f} ★")
            report.append(f"  Avg Review Length: {row['avg_review_length']:.1f} words")
    
    # 4. Brand Analysis
    report.append("\n" + "-" * 40)
    report.append("4. BRAND ANALYSIS (Top 10)")
    report.append("-" * 40)
    if not brand_stats.empty:
        for idx, row in brand_stats.head(10).iterrows():
            report.append(f"\n{row['Brand']}:")
            report.append(f"  Reviews: {row['Review_Count']}")
            report.append(f"  Avg Rating: {row['Avg_Rating']:.2f} ★")
            report.append(f"  Positive: {row.get('Positive_Percent', 0):.1f}%")
    
    # 5. Aspect Analysis
    report.append("\n" + "-" * 40)
    report.append("5. PRODUCT ASPECTS ANALYSIS")
    report.append("-" * 40)
    if aspect_analysis and 'aspect_counts' in aspect_analysis:
        report.append("\nMost Mentioned Aspects:")
        for aspect, count in aspect_analysis['aspect_counts'].head(10).items():
            report.append(f"  {aspect}: {count} mentions")
    
    if aspect_analysis and 'aspect_ratings' in aspect_analysis:
        report.append("\nAspect Ratings:")
        aspect_ratings_df = pd.DataFrame(aspect_analysis['aspect_ratings']).T
        aspect_ratings_df = aspect_ratings_df.sort_values('avg_rating', ascending=False)
        for idx, row in aspect_ratings_df.head(10).iterrows():
            report.append(f"  {idx}: {row['avg_rating']:.2f} ★ ({row['count']} reviews)")
    
    # 6. Correlation Analysis
    report.append("\n" + "-" * 40)
    report.append("6. CORRELATION ANALYSIS")
    report.append("-" * 40)
    if not correlation.empty:
        for col in correlation.columns:
            report.append(f"\n{col}:")
            for idx, value in correlation[col].items():
                if idx != col:
                    report.append(f"  vs {idx}: {value:.3f}")
    
    # 7. Key Insights
    report.append("\n" + "-" * 40)
    report.append("7. KEY INSIGHTS")
    report.append("-" * 40)
    
    # Insight 1: Most common rating
    most_common_rating = df['Rating'].mode()[0]
    report.append(f"1. Most customers rated products {most_common_rating} ★ ({rating_counts[most_common_rating]/len(df)*100:.1f}% of reviews)")
    
    # Insight 2: Sentiment distribution
    positive_pct = sentiment_summary['positive_percent']
    report.append(f"2. {positive_pct:.1f}% of reviews express positive sentiment")
    
    # Insight 3: Best category
    if not category_stats.empty:
        best_category = category_stats['avg_rating'].idxmax()
        best_category_rating = category_stats.loc[best_category, 'avg_rating']
        report.append(f"3. Best performing category: {best_category} ({best_category_rating:.2f} ★)")
    
    # Insight 4: Most discussed aspect
    if aspect_analysis and 'aspect_counts' in aspect_analysis and not aspect_analysis['aspect_counts'].empty:
        top_aspect = aspect_analysis['aspect_counts'].index[0]
        top_aspect_count = aspect_analysis['aspect_counts'].iloc[0]
        report.append(f"4. Most discussed aspect: {top_aspect} ({top_aspect_count} mentions)")
    
    # Insight 5: Top brand
    if not brand_stats.empty:
        top_brand = brand_stats.iloc[0]
        report.append(f"5. Top rated brand: {top_brand['Brand']} ({top_brand['Avg_Rating']:.2f} ★)")
    
    # 8. Recommendations
    report.append("\n" + "-" * 40)
    report.append("8. RECOMMENDATIONS")
    report.append("-" * 40)
    
    # Recommendation 1: Focus on aspects with low ratings
    if aspect_analysis and 'aspect_ratings' in aspect_analysis:
        low_rated_aspects = []
        for aspect, data in aspect_analysis['aspect_ratings'].items():
            if data['avg_rating'] < 4.0:
                low_rated_aspects.append((aspect, data['avg_rating']))
        
        if low_rated_aspects:
            low_rated_aspects.sort(key=lambda x: x[1])
            report.append(f"1. Improve these aspects: {', '.join([a[0] for a in low_rated_aspects[:3]])}")
    
    # Recommendation 2: Brand improvement
    if not brand_stats.empty and len(brand_stats) > 1:
        lowest_brand = brand_stats.iloc[-1]
        report.append(f"2. {lowest_brand['Brand']} needs improvement ({lowest_brand['Avg_Rating']:.2f} ★)")
    
    # Recommendation 3: Category focus
    if not category_stats.empty:
        highest_cat = category_stats['avg_rating'].idxmax()
        lowest_cat = category_stats['avg_rating'].idxmin()
        report.append(f"3. Focus on improving {lowest_cat} category ({category_stats.loc[lowest_cat, 'avg_rating']:.2f} ★)")
        report.append(f"4. Leverage success from {highest_cat} category ({category_stats.loc[highest_cat, 'avg_rating']:.2f} ★)")
    
    # Recommendation 4: Review length
    avg_length = df['review_length'].mean()
    report.append(f"5. Encourage detailed reviews (avg length: {avg_length:.0f} words)")
    
    report.append("\n" + "=" * 80)
    report.append("END OF REPORT")
    report.append("=" * 80)
    
    return "\n".join(report)


def main():
    """Main execution function - runs complete pipeline"""
    
    print_header("🚀 FLIPKART SENTIMENT ANALYSIS PROJECT")
    print("\nStarting complete analysis pipeline...")
    
    # Create output directories
    os.makedirs(FIGURES_PATH, exist_ok=True)
    os.makedirs(REPORTS_PATH, exist_ok=True)
    
    # ========================================================================
    # STEP 1: Load and Preprocess Data
    # ========================================================================
    print_section("STEP 1: Loading and Preprocessing Data")
    
    try:
        df = load_and_preprocess(DATA_PATH)
        print(f"✅ Successfully loaded {len(df):,} reviews")
        print(f"   Columns: {', '.join(df.columns)}")
        print(f"   Categories found: {', '.join(df['category'].unique())}")
    except Exception as e:
        print(f"❌ Error loading data: {e}")
        sys.exit(1)
    
    # ========================================================================
    # STEP 2: Sentiment Analysis
    # ========================================================================
    print_section("STEP 2: Performing Sentiment Analysis")
    
    try:
        df = add_sentiment_to_dataframe(df)
        sentiment_summary = get_sentiment_summary(df)
        print(f"✅ Sentiment analysis completed!")
        print(f"   😊 Positive: {sentiment_summary['positive_count']:,} ({sentiment_summary['positive_percent']:.1f}%)")
        print(f"   😐 Neutral: {sentiment_summary['neutral_count']:,} ({sentiment_summary['neutral_percent']:.1f}%)")
        print(f"   😞 Negative: {sentiment_summary['negative_count']:,} ({sentiment_summary['negative_percent']:.1f}%)")
        print(f"   Avg Polarity: {sentiment_summary.get('avg_polarity', 0):.3f}")
    except Exception as e:
        print(f"❌ Error in sentiment analysis: {e}")
        sys.exit(1)
    
    # ========================================================================
    # STEP 3: Get Dataset Statistics
    # ========================================================================
    print_section("STEP 3: Calculating Dataset Statistics")
    
    stats = get_dataset_stats(df)
    print(f"   Total Reviews: {stats['total_reviews']:,}")
    print(f"   Avg Rating: {stats['avg_rating']:.2f} ★")
    print(f"   Most Common Rating: {stats['most_common_rating']} ★")
    print(f"   Avg Review Length: {stats['avg_review_length']:.1f} words")
    
    # Store rating counts for later use
    global rating_counts
    rating_counts = df['Rating'].value_counts().sort_index()
    
    # ========================================================================
    # STEP 4: Category Analysis
    # ========================================================================
    print_section("STEP 4: Analyzing Categories")
    
    category_stats = get_category_stats(df)
    if not category_stats.empty:
        print("\n📊 Category Statistics:")
        print(category_stats.to_string())
        
        # Save category stats to CSV
        category_stats.to_csv(f'{REPORTS_PATH}category_stats.csv')
        print(f"\n✅ Category stats saved to: {REPORTS_PATH}category_stats.csv")
    
    # ========================================================================
    # STEP 5: Aspect Analysis
    # ========================================================================
    print_section("STEP 5: Analyzing Product Aspects")
    
    aspect_analysis = get_aspect_analysis(df)
    if aspect_analysis and 'aspect_counts' in aspect_analysis:
        print("\n🔍 Most Mentioned Aspects:")
        for aspect, count in aspect_analysis['aspect_counts'].head(10).items():
            print(f"   {aspect}: {count} mentions")
        
        # Save aspect analysis
        aspect_df = pd.DataFrame({
            'Aspect': aspect_analysis['aspect_counts'].index,
            'Count': aspect_analysis['aspect_counts'].values
        })
        aspect_df.to_csv(f'{REPORTS_PATH}aspect_analysis.csv', index=False)
        print(f"\n✅ Aspect analysis saved to: {REPORTS_PATH}aspect_analysis.csv")
    
    if aspect_analysis and 'aspect_ratings' in aspect_analysis:
        aspect_ratings_df = pd.DataFrame(aspect_analysis['aspect_ratings']).T
        print("\n📊 Aspect Ratings:")
        for idx, row in aspect_ratings_df.sort_values('avg_rating', ascending=False).head(5).iterrows():
            print(f"   {idx}: {row['avg_rating']:.2f} ★ ({row['count']} reviews)")
    
    # ========================================================================
    # STEP 6: Brand Analysis
    # ========================================================================
    print_section("STEP 6: Analyzing Brands")
    
    brand_stats = get_brand_stats(df)
    if not brand_stats.empty:
        print("\n🏆 Top 5 Brands by Rating:")
        print(brand_stats[['Brand', 'Avg_Rating', 'Review_Count', 'Positive_Percent']].head(5).to_string(index=False))
        
        # Save brand stats
        brand_stats.to_csv(f'{REPORTS_PATH}brand_stats.csv', index=False)
        print(f"\n✅ Brand stats saved to: {REPORTS_PATH}brand_stats.csv")
    
    # ========================================================================
    # STEP 7: Correlation Analysis
    # ========================================================================
    print_section("STEP 7: Correlation Analysis")
    
    correlation = get_correlation_analysis(df)
    if not correlation.empty:
        print("\n📈 Correlation Matrix:")
        print(correlation.to_string())
        
        # Save correlation
        correlation.to_csv(f'{REPORTS_PATH}correlation_analysis.csv')
        print(f"\n✅ Correlation analysis saved to: {REPORTS_PATH}correlation_analysis.csv")
    
    # ========================================================================
    # STEP 8: Generate Visualizations
    # ========================================================================
    print_section("STEP 8: Generating Visualizations")
    
    try:
        # 8.1 Complete Dashboard
        print("📊 Creating complete dashboard...")
        create_complete_dashboard(df, save=True)
        print("   ✅ Dashboard saved")
        
        # 8.2 Word Clouds
        print("☁️ Creating word clouds...")
        create_wordcloud(df, 'all', save=True)
        create_wordcloud(df, 'Positive', save=True)
        create_wordcloud(df, 'Negative', save=True)
        print("   ✅ Word clouds saved")
        
        # 8.3 Brand Analysis
        print("🏆 Creating brand analysis...")
        create_brand_analysis(df, save=True)
        print("   ✅ Brand analysis saved")
        
        # 8.4 Aspect Analysis
        print("🔍 Creating aspect analysis...")
        create_aspect_analysis(df, save=True)
        print("   ✅ Aspect analysis saved")
        
        # 8.5 Correlation Heatmap
        print("📈 Creating correlation heatmap...")
        create_correlation_heatmap(df, save=True)
        print("   ✅ Correlation heatmap saved")
        
        print(f"\n✅ All visualizations saved to: {FIGURES_PATH}")
        
    except Exception as e:
        print(f"❌ Error generating visualizations: {e}")
    
    # ========================================================================
    # STEP 9: Generate Complete Report
    # ========================================================================
    print_section("STEP 9: Generating Complete Report")
    
    try:
        report_text = generate_text_report(df, stats, sentiment_summary, 
                                        category_stats, brand_stats, 
                                        aspect_analysis, correlation)
        
        # Save report
        report_path = f'{REPORTS_PATH}complete_report_{pd.Timestamp.now().strftime("%Y%m%d_%H%M%S")}.txt'
        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(report_text)
        
        print(f"✅ Complete report saved to: {report_path}")
        
    except Exception as e:
        print(f"❌ Error generating report: {e}")
    
    # ========================================================================
    # STEP 10: Summary
    # ========================================================================
    print_header("✅ PROJECT EXECUTION COMPLETE")
    
    print("\n📊 Summary:")
    print(f"   Total Reviews Analyzed: {len(df):,}")
    print(f"   Average Rating: {df['Rating'].mean():.2f} ★")
    print(f"   Sentiment: {sentiment_summary['positive_percent']:.1f}% Positive, {sentiment_summary['negative_percent']:.1f}% Negative")
    print(f"   Categories: {df['category'].nunique()}")
    print(f"   Brands Analyzed: {len(brand_stats) if not brand_stats.empty else 0}")
    
    print("\n📁 Output Files:")
    print(f"   📊 Figures: {FIGURES_PATH}")
    print(f"   📄 Reports: {REPORTS_PATH}")
    
    print("\n📂 Files Generated:")
    files_generated = []
    
    # List figures
    if os.path.exists(FIGURES_PATH):
        for f in os.listdir(FIGURES_PATH):
            if f.endswith(('.png', '.jpg', '.svg')):
                files_generated.append(f"   - figures/{f}")
    
    # List reports
    if os.path.exists(REPORTS_PATH):
        for f in os.listdir(REPORTS_PATH):
            if f.endswith(('.csv', '.txt')):
                files_generated.append(f"   - reports/{f}")
    
    if files_generated:
        print("\n" + "\n".join(files_generated[:20]))
        if len(files_generated) > 20:
            print(f"   ... and {len(files_generated) - 20} more files")
    
    print("\n" + "=" * 80)
    print("🎉 Project completed successfully!")
    print("=" * 80)
    
    return df


# ============================================================================
# RUN THE PROJECT
# ============================================================================

if __name__ == '__main__':
    # Run the main function
    df_result = main()
    
    print("\n" + "=" * 80)
    print("📊 FLIPKART SENTIMENT ANALYSIS")
    print("=" * 80)
    print("\n✨ The project has been executed successfully!")
    print("\n📌 What was done:")
    print("   ✅ Loaded and preprocessed Flipkart reviews")
    print("   ✅ Performed sentiment analysis on all reviews")
    print("   ✅ Analyzed product categories and aspects")
    print("   ✅ Generated brand performance metrics")
    print("   ✅ Created interactive visualizations")
    print("   ✅ Generated comprehensive report")
    
    print("\n📁 Check these folders for outputs:")
    print(f"   📊 {FIGURES_PATH} - All visualizations")
    print(f"   📄 {REPORTS_PATH} - All reports and data files")
    
    print("\n🚀 To run the interactive dashboard:")
    print("   python dashboard.py")
    
    print("\n" + "=" * 80)