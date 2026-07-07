"""
Configuration file for the project
"""

import os

# ============================================================================
# FILE PATHS - Updated for your project structure
# ============================================================================

# Project root (DataScience-May folder)
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Data path
DATA_PATH = os.path.join(PROJECT_ROOT, 'data', 'flipkart.csv')

# Output paths
OUTPUT_PATH = os.path.join(PROJECT_ROOT, 'outputs/')
FIGURES_PATH = os.path.join(OUTPUT_PATH, 'figures/')
REPORTS_PATH = os.path.join(OUTPUT_PATH, 'reports/')

# ============================================================================
# CREATE DIRECTORIES IF THEY DON'T EXIST
# ============================================================================

def create_directories():
    """Create necessary directories if they don't exist"""
    directories = [
        os.path.join(PROJECT_ROOT, 'data'),
        OUTPUT_PATH,
        FIGURES_PATH,
        REPORTS_PATH
    ]
    
    for directory in directories:
        if not os.path.exists(directory):
            try:
                os.makedirs(directory)
                print(f"✅ Created directory: {directory}")
            except FileExistsError:
                # Directory already exists, skip
                pass
        else:
            # Directory already exists
            pass

# Create directories
create_directories()

# ============================================================================
# MODEL PARAMETERS
# ============================================================================

TFIDF_MAX_FEATURES = 5000
TEST_SIZE = 0.2
RANDOM_STATE = 42

# ============================================================================
# SENTIMENT THRESHOLDS
# ============================================================================

POSITIVE_THRESHOLD = 0.1
NEGATIVE_THRESHOLD = -0.1

# ============================================================================
# PRODUCT ASPECTS
# ============================================================================

PRODUCT_ASPECTS = [
    'battery', 'camera', 'display', 'performance', 'sound',
    'design', 'price', 'delivery', 'quality', 'service'
]

# ============================================================================
# PRODUCT CATEGORIES
# ============================================================================

CATEGORIES = {
    'Laptop': ['laptop', 'notebook', 'ideapad', 'vivo', 'inspiron', 'legion', 'aspire', 'thinkbook'],
    'Smartphone': ['iphone', 'galaxy', 'realme', 'redmi', 'xiaomi', 'poco', 'oneplus', 'infinix', 'lava'],
    'Refrigerator': ['refrigerator', 'fridge', 'frost free'],
    'Washing Machine': ['washing', 'washer', 'semi automatic', 'fully automatic'],
    'TV/Monitor': ['tv', 'television', 'monitor', 'smart tv', 'led']
}

# ============================================================================
# BRANDS FOR ANALYSIS
# ============================================================================

BRANDS = ['Samsung', 'Lenovo', 'Dell', 'HP', 'Apple', 'Realme', 'LG',
          'Whirlpool', 'Asus', 'Mi', 'Xiaomi', 'OnePlus', 'Poco',
          'Infinix', 'Haier', 'Godrej', 'Vu', 'Motorola']

# ============================================================================
# COLORS FOR VISUALIZATION
# ============================================================================

COLORS = {
    'positive': '#4CAF50',
    'neutral': '#FFC107',
    'negative': '#FF4444',
    'rating_1': '#FF4444',
    'rating_2': '#FF6B35',
    'rating_3': '#FFC107',
    'rating_4': '#4CAF50',
    'rating_5': '#2E7D32'
}

# ============================================================================
# CONFIGURATION CHECK
# ============================================================================

def check_config():
    """Verify all paths are valid"""
    print("="*60)
    print("📊 CONFIGURATION CHECK")
    print("="*60)
    print(f"📁 Project Root: {PROJECT_ROOT}")
    print(f"📂 Data Path: {DATA_PATH}")
    print(f"📂 Data Exists: {os.path.exists(DATA_PATH)}")
    print(f"📂 Output Path: {OUTPUT_PATH}")
    print(f"📂 Figures Path: {FIGURES_PATH}")
    print(f"📂 Reports Path: {REPORTS_PATH}")
    print("="*60)

if __name__ == '__main__':
    check_config()