"""
Exploratory Data Analysis Module
Performs comprehensive EDA on cardiovascular disease data
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Tuple
from scipy import stats


def profile_data(df: pd.DataFrame, dataset_name: str = "Dataset") -> Dict:
    """
    Profile the dataset
    
    Args:
        df: Input DataFrame
        dataset_name: Name of the dataset
        
    Returns:
        Dictionary containing data profile information
    """
    print(f"\n--- 1. Profile Data ({dataset_name}) ---")
    
    profile = {
        'shape': df.shape,
        'columns': list(df.columns),
        'dtypes': df.dtypes.to_dict(),
        'memory_usage_mb': df.memory_usage(deep=True).sum() / 1024**2,
        'numeric_cols': list(df.select_dtypes(include=[np.number]).columns),
        'categorical_cols': list(df.select_dtypes(include=['object', 'category']).columns)
    }
    
    print(f"Shape: {profile['shape']}")
    print(f"Columns: {len(profile['columns'])}")
    print(f"Memory usage: {profile['memory_usage_mb']:.2f} MB")
    print(f"Numeric columns: {len(profile['numeric_cols'])}")
    print(f"Categorical columns: {len(profile['categorical_cols'])}")
    
    return profile


def analyze_distributions(df: pd.DataFrame, columns: list = None) -> None:
    """
    Analyze distributions of numeric columns
    
    Args:
        df: Input DataFrame
        columns: List of columns to analyze (default: all numeric)
    """
    print("\n--- 2. Analyze Distributions ---")
    
    if columns is None:
        columns = df.select_dtypes(include=[np.number]).columns.tolist()
    
    # Limit to first 6 columns to avoid too many plots
    columns = columns[:6]
    
    fig, axes = plt.subplots(len(columns), 2, figsize=(14, 4*len(columns)))
    if len(columns) == 1:
        axes = axes.reshape(1, -1)
    
    for idx, col in enumerate(columns):
        if col not in df.columns:
            continue
            
        # Histogram
        axes[idx, 0].hist(df[col].dropna(), bins=50, alpha=0.7, color='skyblue', edgecolor='black')
        axes[idx, 0].set_title(f'{col} Distribution')
        axes[idx, 0].set_xlabel(col)
        axes[idx, 0].set_ylabel('Frequency')
        
        # Box plot
        axes[idx, 1].boxplot(df[col].dropna(), vert=True)
        axes[idx, 1].set_title(f'{col} Box Plot')
        axes[idx, 1].set_ylabel(col)
    
    plt.tight_layout()
    plt.show()
    
    print("✓ Distribution analysis completed")


def analyze_relationships(df: pd.DataFrame, target_col: str = 'HeartDisease') -> None:
    """
    Analyze relationships between variables
    
    Args:
        df: Input DataFrame
        target_col: Target column for analysis
    """
    print("\n--- 3. Identify Relationships ---")
    
    # Correlation matrix for numeric columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 1:
        correlation_matrix = df[numeric_cols].corr()
        
        plt.figure(figsize=(12, 10))
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
                    fmt='.2f', linewidths=0.5)
        plt.title('Correlation Matrix')
        plt.tight_layout()
        plt.show()
    
    # Scatter plots for key relationships
    numeric_cols = numeric_cols[:4]  # Limit to 4 columns
    fig, axes = plt.subplots(2, 2, figsize=(14, 12))
    axes = axes.flatten()
    
    plot_idx = 0
    for i, col1 in enumerate(numeric_cols):
        for j, col2 in enumerate(numeric_cols):
            if i < j and plot_idx < 4:
                if col1 in df.columns and col2 in df.columns:
                    sample_data = df.sample(min(5000, len(df)))
                    axes[plot_idx].scatter(sample_data[col1], sample_data[col2], alpha=0.5)
                    axes[plot_idx].set_xlabel(col1)
                    axes[plot_idx].set_ylabel(col2)
                    axes[plot_idx].set_title(f'{col1} vs {col2}')
                    plot_idx += 1
    
    plt.tight_layout()
    plt.show()
    
    print("✓ Relationship analysis completed")


def detect_trends(df: pd.DataFrame, target_col: str = 'HeartDisease') -> None:
    """
    Detect trends and segment data by key variables
    
    Args:
        df: Input DataFrame
        target_col: Target column for trend analysis
    """
    print("\n--- 4. Detect Trends & Segment Data ---")
    
    # Heart disease by age category
    if 'AgeCategory' in df.columns and target_col in df.columns:
        plt.figure(figsize=(14, 6))
        age_disease = pd.crosstab(df['AgeCategory'], df[target_col], normalize='index') * 100
        age_disease.plot(kind='bar', stacked=True, color=['lightblue', 'salmon'])
        plt.title(f'{target_col} Prevalence by Age Category')
        plt.xlabel('Age Category')
        plt.ylabel('Percentage (%)')
        plt.legend(title=target_col)
        plt.xticks(rotation=45)
        plt.tight_layout()
        plt.show()
    
    # Heart disease by sex
    if 'Sex' in df.columns and target_col in df.columns:
        plt.figure(figsize=(10, 6))
        sex_disease = pd.crosstab(df['Sex'], df[target_col], normalize='index') * 100
        sex_disease.plot(kind='bar', stacked=True, color=['lightblue', 'salmon'])
        plt.title(f'{target_col} Prevalence by Sex')
        plt.xlabel('Sex')
        plt.ylabel('Percentage (%)')
        plt.legend(title=target_col)
        plt.xticks(rotation=0)
        plt.tight_layout()
        plt.show()
    
    # Heart disease by general health
    if 'GenHealth' in df.columns and target_col in df.columns:
        plt.figure(figsize=(12, 6))
        health_disease = pd.crosstab(df['GenHealth'], df[target_col], normalize='index') * 100
        health_order = ['Excellent', 'Very good', 'Good', 'Fair', 'Poor']
        health_disease = health_disease.reindex(health_order)
        health_disease.plot(kind='bar', stacked=True, color=['lightblue', 'salmon'])
        plt.title(f'{target_col} Prevalence by General Health')
        plt.xlabel('General Health')
        plt.ylabel('Percentage (%)')
        plt.legend(title=target_col)
        plt.xticks(rotation=0)
        plt.tight_layout()
        plt.show()
    
    print("✓ Trend analysis completed")


def statistical_tests(df: pd.DataFrame, target_col: str = 'HeartDisease') -> None:
    """
    Perform statistical tests to validate relationships
    
    Args:
        df: Input DataFrame
        target_col: Target column for testing
    """
    print("\n--- Statistical Testing ---")
    
    from scipy.stats import chi2_contingency
    
    # Chi-square tests for categorical variables
    print("Chi-Square Tests for Heart Disease Associations:\n")
    
    categorical_tests = ['Smoking', 'AlcoholDrinking', 'Stroke', 'Sex', 'Diabetic', 
                         'PhysicalActivity', 'Asthma', 'KidneyDisease', 'SkinCancer']
    
    for col in categorical_tests:
        if col in df.columns and target_col in df.columns:
            try:
                contingency_table = pd.crosstab(df[col], df[target_col])
                chi2, p_value, dof, expected = chi2_contingency(contingency_table)
                significance = '*' if p_value < 0.05 else ''
                print(f"{col}: Chi2 = {chi2:.2f}, p-value = {p_value:.4f} {significance}")
            except:
                pass
    
    # T-tests for continuous variables
    print("\nT-Tests for Continuous Variables by Heart Disease:\n")
    
    continuous_tests = ['BMI', 'SleepTime', 'PhysicalHealth', 'MentalHealth']
    
    for col in continuous_tests:
        if col in df.columns and target_col in df.columns:
            try:
                # Get unique values of target
                target_values = df[target_col].unique()
                if len(target_values) >= 2:
                    group1 = df[df[target_col] == target_values[0]][col]
                    group2 = df[df[target_col] == target_values[1]][col]
                    t_stat, p_value = stats.ttest_ind(group1, group2)
                    significance = '*' if p_value < 0.05 else ''
                    print(f"{col}: t-statistic = {t_stat:.2f}, p-value = {p_value:.4f} {significance}")
            except:
                pass
    
    print("\n✓ Statistical testing completed")


def perform_eda(df: pd.DataFrame, target_col: str = 'HeartDisease') -> Dict:
    """
    Perform complete exploratory data analysis
    
    Args:
        df: Input DataFrame
        target_col: Target column for analysis
        
    Returns:
        Dictionary containing EDA results
    """
    print("="*60)
    print("PHASE 3: EXPLORATORY DATA ANALYSIS (EDA)")
    print("="*60)
    
    results = {}
    
    # Step 1: Profile data
    results['profile'] = profile_data(df)
    
    # Step 2: Analyze distributions
    analyze_distributions(df)
    
    # Step 3: Analyze relationships
    analyze_relationships(df, target_col)
    
    # Step 4: Detect trends
    detect_trends(df, target_col)
    
    # Step 5: Statistical tests
    statistical_tests(df, target_col)
    
    print("\n✓ EDA completed successfully")
    
    return results


if __name__ == "__main__":
    # Example usage - update path to your data location
    from data_collection import load_data
    from data_cleaning import clean_data
    
    try:
        df = load_data("../data/2020/heart_2020_cleaned.csv")
        df_clean = clean_data(df)
        eda_results = perform_eda(df_clean)
    except FileNotFoundError:
        print("Data file not found. Please update the file path in the script.")
