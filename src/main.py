"""
Customer Segmentation Project - Main Analysis Script
Performs EDA, Visualizations, and Clustering Analysis
"""

# ============================================
# 1. IMPORT LIBRARIES
# ============================================
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')

# For clustering (will be used later)
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA

# Set visualization style
plt.style.use('seaborn-v0_8-darkgrid')
sns.set_palette("husl")

# ============================================
# 2. FILE PATHS (works with your folder structure)
# ============================================
# Get the project root directory (where src folder is located)
current_dir = Path(__file__).resolve().parent  # src folder
project_root = current_dir.parent  # project root
data_path = project_root / "data" / "Mall_Customers.csv"
visuals_path = project_root / "visuals"

# Create visuals folder if it doesn't exist
visuals_path.mkdir(exist_ok=True)

# ============================================
# 3. LOAD AND INSPECT DATA
# ============================================
def load_data(file_path):
    """Load customer data from CSV file"""
    try:
        df = pd.read_csv(file_path)
        print(f"✅ Data loaded successfully from {file_path}")
        print(f"📊 Dataset shape: {df.shape}")
        return df
    except FileNotFoundError:
        print(f"❌ Error: File not found at {file_path}")
        print("Creating sample data for demonstration...")
        return create_sample_data()

def create_sample_data():
    """Create sample customer data if CSV not found"""
    np.random.seed(42)
    n_customers = 500
    
    sample_data = {
        'CustomerID': range(1, n_customers + 1),
        'Age': np.random.normal(40, 15, n_customers).clip(18, 80).astype(int),
        'Gender': np.random.choice(['Male', 'Female'], n_customers, p=[0.48, 0.52]),
        'Annual_Income_k$': np.random.normal(60, 25, n_customers).clip(15, 150).astype(int),
        'Spending_Score': np.random.normal(50, 25, n_customers).clip(1, 100).astype(int),
        'Purchase_Frequency': np.random.poisson(10, n_customers),
        'Avg_Order_Value': np.random.normal(50, 30, n_customers).clip(5, 200).astype(int),
        'Recency_Days': np.random.exponential(30, n_customers).clip(1, 180).astype(int)
    }
    
    df = pd.DataFrame(sample_data)
    
    # Save sample data for future use
    data_path = project_root / "data" / "Mall_Customers.csv"
    data_path.parent.mkdir(exist_ok=True)
    df.to_csv(data_path, index=False)
    print(f"💾 Sample data saved to {data_path}")
    
    return df

# ============================================
# 4. VISUALIZATION FUNCTIONS
# ============================================

def plot_age_distribution(df):
    """Create Age Distribution Graph"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Histogram
    axes[0].hist(df['Age'], bins=20, edgecolor='black', alpha=0.7, color='skyblue')
    axes[0].set_xlabel('Age', fontsize=12)
    axes[0].set_ylabel('Frequency', fontsize=12)
    axes[0].set_title('Age Distribution - Histogram', fontsize=14, fontweight='bold')
    axes[0].axvline(df['Age'].mean(), color='red', linestyle='--', label=f'Mean: {df["Age"].mean():.1f}')
    axes[0].axvline(df['Age'].median(), color='green', linestyle='--', label=f'Median: {df["Age"].median():.1f}')
    axes[0].legend()
    
    # Box plot
    box = axes[1].boxplot(df['Age'], patch_artist=True)
    box['boxes'][0].set_facecolor('lightgreen')
    axes[1].set_ylabel('Age', fontsize=12)
    axes[1].set_title('Age Distribution - Box Plot', fontsize=14, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    
    plt.suptitle('Customer Age Analysis', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(visuals_path / 'age_distribution.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("📊 Age distribution graph saved")

def plot_income_distribution(df):
    """Create Income Distribution Graph"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Histogram with KDE
    axes[0].hist(df['Annual_Income_k$'], bins=20, edgecolor='black', alpha=0.7, color='coral')
    axes[0].set_xlabel('Annual Income (k$)', fontsize=12)
    axes[0].set_ylabel('Frequency', fontsize=12)
    axes[0].set_title('Income Distribution', fontsize=14, fontweight='bold')
    axes[0].axvline(df['Annual_Income_k$'].mean(), color='blue', linestyle='--', 
                    label=f'Mean: ${df["Annual_Income_k$"].mean():.1f}K')
    axes[0].legend()
    
    # Income by Gender (Stacked)
    income_by_gender = df.groupby('Gender')['Annual_Income_k$'].agg(['mean', 'median'])
    x = np.arange(len(income_by_gender))
    width = 0.35
    
    axes[1].bar(x - width/2, income_by_gender['mean'], width, label='Mean', alpha=0.8)
    axes[1].bar(x + width/2, income_by_gender['median'], width, label='Median', alpha=0.8)
    axes[1].set_xlabel('Gender', fontsize=12)
    axes[1].set_ylabel('Annual Income (k$)', fontsize=12)
    axes[1].set_title('Income by Gender', fontsize=14, fontweight='bold')
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(income_by_gender.index)
    axes[1].legend()
    
    plt.suptitle('Customer Income Analysis', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(visuals_path / 'income_distribution.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("📊 Income distribution graph saved")

def plot_spending_score_analysis(df):
    """Create Spending Score Analysis Graph"""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Spending Score Distribution
    axes[0].hist(df['Spending_Score'], bins=20, edgecolor='black', alpha=0.7, color='purple')
    axes[0].set_xlabel('Spending Score', fontsize=12)
    axes[0].set_ylabel('Frequency', fontsize=12)
    axes[0].set_title('Spending Score Distribution', fontsize=14, fontweight='bold')
    
    # Spending Score vs Income
    scatter = axes[1].scatter(df['Annual_Income_k$'], df['Spending_Score'], 
                              c=df['Age'], cmap='viridis', alpha=0.6, s=50)
    axes[1].set_xlabel('Annual Income (k$)', fontsize=12)
    axes[1].set_ylabel('Spending Score', fontsize=12)
    axes[1].set_title('Spending Score vs Income (colored by Age)', fontsize=14, fontweight='bold')
    plt.colorbar(scatter, ax=axes[1], label='Age')
    
    plt.suptitle('Customer Spending Behavior Analysis', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(visuals_path / 'spending_score_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("📊 Spending score analysis saved")

def plot_gender_count(df):
    """Create Gender Count Plot"""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Count plot
    gender_counts = df['Gender'].value_counts()
    colors = ['lightblue', 'lightcoral']
    axes[0].bar(gender_counts.index, gender_counts.values, color=colors, edgecolor='black')
    axes[0].set_xlabel('Gender', fontsize=12)
    axes[0].set_ylabel('Count', fontsize=12)
    axes[0].set_title('Customer Gender Distribution', fontsize=14, fontweight='bold')
    
    # Add value labels on bars
    for i, v in enumerate(gender_counts.values):
        axes[0].text(i, v + 5, str(v), ha='center', fontweight='bold')
    
    # Pie chart
    axes[1].pie(gender_counts.values, labels=gender_counts.index, autopct='%1.1f%%', 
                colors=colors, startangle=90, explode=(0.05, 0.05))
    axes[1].set_title('Gender Proportion', fontsize=14, fontweight='bold')
    
    plt.suptitle('Gender Analysis', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(visuals_path / 'gender_distribution.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("📊 Gender count plot saved")

def plot_correlation_heatmap(df):
    """Create Correlation Heatmap"""
    # Select only numeric columns for correlation
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    correlation_matrix = df[numeric_cols].corr()
    
    fig, ax = plt.subplots(figsize=(12, 8))
    
    # Create heatmap
    mask = np.triu(np.ones_like(correlation_matrix, dtype=bool))
    sns.heatmap(correlation_matrix, mask=mask, annot=True, fmt='.2f', 
                cmap='coolwarm', center=0, square=True, 
                linewidths=1, cbar_kws={"shrink": 0.8},
                annot_kws={'size': 10})
    
    plt.title('Feature Correlation Heatmap', fontsize=16, fontweight='bold', pad=20)
    plt.xticks(rotation=45, ha='right')
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(visuals_path / 'correlation_heatmap.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("📊 Correlation heatmap saved")

# ============================================
# 5. ADDITIONAL ANALYSES (Bonus)
# ============================================

def plot_age_income_spending_3d(df):
    """Create 3D scatter plot for age, income, and spending"""
    fig = plt.figure(figsize=(12, 8))
    ax = fig.add_subplot(111, projection='3d')
    
    scatter = ax.scatter(df['Age'], df['Annual_Income_k$'], df['Spending_Score'], 
                        c=df['Spending_Score'], cmap='plasma', s=50, alpha=0.7)
    
    ax.set_xlabel('Age', fontsize=12)
    ax.set_ylabel('Income (k$)', fontsize=12)
    ax.set_zlabel('Spending Score', fontsize=12)
    ax.set_title('3D Customer Profile Analysis', fontsize=14, fontweight='bold')
    
    plt.colorbar(scatter, label='Spending Score')
    plt.savefig(visuals_path / '3d_customer_analysis.png', dpi=300, bbox_inches='tight')
    plt.show()
    print("📊 3D analysis saved")

def segment_customers(df):
    """Perform K-Means clustering for customer segmentation"""
    # Prepare features for clustering
    features = ['Age', 'Annual_Income_k$', 'Spending_Score', 'Purchase_Frequency']
    X = df[features]
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Determine optimal clusters using elbow method
    inertias = []
    k_range = range(1, 11)
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
        kmeans.fit(X_scaled)
        inertias.append(kmeans.inertia_)
    
    # Plot elbow curve
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    ax1.plot(k_range, inertias, 'bo-')
    ax1.set_xlabel('Number of Clusters (k)', fontsize=12)
    ax1.set_ylabel('Inertia', fontsize=12)
    ax1.set_title('Elbow Method for Optimal k', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)
    
    # Choose k=4 (based on elbow)
    optimal_k = 4
    kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=10)
    df['Segment'] = kmeans.fit_predict(X_scaled)
    
    # Visualize segments using PCA
    pca = PCA(n_components=2)
    principal_components = pca.fit_transform(X_scaled)
    df['PCA1'] = principal_components[:, 0]
    df['PCA2'] = principal_components[:, 1]
    
    # Scatter plot of segments
    for segment in df['Segment'].unique():
        segment_data = df[df['Segment'] == segment]
        ax2.scatter(segment_data['PCA1'], segment_data['PCA2'], 
                   label=f'Segment {segment}', alpha=0.6, s=50)
    
    ax2.set_xlabel('First Principal Component', fontsize=12)
    ax2.set_ylabel('Second Principal Component', fontsize=12)
    ax2.set_title(f'Customer Segments (k={optimal_k})', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(visuals_path / 'customer_segments.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Segment profiling
    print("\n" + "="*60)
    print("CUSTOMER SEGMENT PROFILES")
    print("="*60)
    segment_profile = df.groupby('Segment')[features].mean()
    print(segment_profile.round(2))
    
    return df

# ============================================
# 6. MAIN EXECUTION
# ============================================

def main():
    """Main function to run all analyses"""
    print("="*60)
    print("CUSTOMER SEGMENTATION PROJECT")
    print("="*60)
    
    # Load data
    df = load_data(data_path)
    df.rename(columns={
    'Annual Income (k$)': 'Annual_Income_k$',
    'Spending Score (1-100)': 'Spending_Score'}, inplace=True)
    np.random.seed(42)
    df['Purchase_Frequency'] = np.random.randint(1, 20, size=len(df))
    print("\n📋 First 5 rows of data:")
    print(df.head())
    
    print("\n📊 Basic Statistics:")
    print(df.describe())
    
    print("\n🔍 Missing Values:")
    print(df.isnull().sum())
    
    # Generate all visualizations
    print("\n" + "="*60)
    print("GENERATING VISUALIZATIONS")
    print("="*60)
    
    plot_age_distribution(df)
    plot_income_distribution(df)
    plot_spending_score_analysis(df)
    plot_gender_count(df)
    plot_correlation_heatmap(df)
    
    # Additional analyses
    print("\n" + "="*60)
    print("ADDITIONAL ANALYSES")
    print("="*60)
    
    plot_age_income_spending_3d(df)
    
    # Perform customer segmentation
    df_segmented = segment_customers(df)
    
    # Save segmented data
    output_path = project_root / "data" / "segmented_customers.csv"
    df_segmented.to_csv(output_path, index=False)
    print(f"\n💾 Segmented customer data saved to {output_path}")
    
    print("\n✅ Analysis completed successfully!")
    print(f"📁 All visualizations saved in: {visuals_path}")
    
    return df_segmented

# ============================================
# 7. RUN THE SCRIPT
# ============================================
if __name__ == "__main__":
    df_final = main()