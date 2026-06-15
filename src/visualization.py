"""
Visualization Module
Creates comprehensive visualizations and dashboards
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Optional


def set_style():
    """Set visualization style"""
    sns.set_style('whitegrid')
    plt.rcParams['figure.figsize'] = (12, 6)
    plt.rcParams['font.size'] = 10


def create_dashboard(df: pd.DataFrame, modeling_results: Optional[Dict] = None) -> None:
    """
    Create comprehensive dashboard with multiple visualizations
    
    Args:
        df: Input DataFrame
        modeling_results: Optional modeling results for additional plots
    """
    print("\n--- Creating Comprehensive Dashboard ---")
    
    set_style()
    
    fig = plt.figure(figsize=(20, 16))
    gs = fig.add_gridspec(4, 4, hspace=0.3, wspace=0.3)
    
    # 1. Heart Disease Prevalence (Top Left)
    ax1 = fig.add_subplot(gs[0, 0])
    if 'HeartDisease' in df.columns:
        disease_counts = df['HeartDisease'].value_counts()
        colors = ['lightcoral', 'lightblue']
        ax1.pie(disease_counts, labels=disease_counts.index, autopct='%1.1f%%', 
                colors=colors, startangle=90)
        ax1.set_title('Heart Disease Prevalence', fontsize=12, fontweight='bold')
    
    # 2. Age Distribution (Top Middle)
    ax2 = fig.add_subplot(gs[0, 1])
    if 'AgeCategory' in df.columns:
        age_order = ['18-24', '25-29', '30-34', '35-39', '40-44', '45-49', '50-54', 
                     '55-59', '60-64', '65-69', '70-74', '75-79', '80 or older']
        age_counts = df['AgeCategory'].value_counts().reindex(age_order)
        ax2.bar(range(len(age_counts)), age_counts.values, color='steelblue')
        ax2.set_xticks(range(len(age_counts)))
        ax2.set_xticklabels(age_counts.index, rotation=45, ha='right')
        ax2.set_title('Age Distribution', fontsize=12, fontweight='bold')
        ax2.set_ylabel('Count')
    
    # 3. Sex Distribution (Top Right)
    ax3 = fig.add_subplot(gs[0, 2])
    if 'Sex' in df.columns:
        sex_counts = df['Sex'].value_counts()
        ax3.pie(sex_counts, labels=sex_counts.index, autopct='%1.1f%%', 
                colors=['lightpink', 'lightblue'], startangle=90)
        ax3.set_title('Sex Distribution', fontsize=12, fontweight='bold')
    
    # 4. BMI Distribution (Top Far Right)
    ax4 = fig.add_subplot(gs[0, 3])
    if 'BMI' in df.columns:
        ax4.hist(df['BMI'], bins=50, color='lightgreen', edgecolor='black')
        ax4.set_title('BMI Distribution', fontsize=12, fontweight='bold')
        ax4.set_xlabel('BMI')
        ax4.set_ylabel('Frequency')
    
    # 5. Heart Disease by Age (Middle Left)
    ax5 = fig.add_subplot(gs[1, :2])
    if 'AgeCategory' in df.columns and 'HeartDisease' in df.columns:
        age_disease_pct = pd.crosstab(df['AgeCategory'], df['HeartDisease'], normalize='index') * 100
        age_disease_pct = age_disease_pct.reindex(age_order)
        age_disease_pct.plot(kind='bar', stacked=True, ax=ax5, color=['lightblue', 'salmon'])
        ax5.set_title('Heart Disease by Age Category', fontsize=12, fontweight='bold')
        ax5.set_xlabel('Age Category')
        ax5.set_ylabel('Percentage (%)')
        ax5.legend(title='Heart Disease')
        ax5.tick_params(axis='x', rotation=45)
    
    # 6. Risk Factors Heatmap (Middle Right)
    ax6 = fig.add_subplot(gs[1, 2:])
    risk_factors = ['Smoking', 'AlcoholDrinking', 'Stroke', 'DiffWalking', 
                    'Diabetic', 'PhysicalActivity', 'Asthma', 'KidneyDisease']
    risk_data = pd.DataFrame()
    for factor in risk_factors:
        if factor in df.columns and 'HeartDisease' in df.columns:
            risk_pct = df.groupby(factor)['HeartDisease'].apply(
                lambda x: (x == 'Yes').mean() * 100
            )
            risk_data[factor] = risk_pct
    
    if not risk_data.empty:
        sns.heatmap(risk_data.T, annot=True, cmap='YlOrRd', ax=ax6, fmt='.1f', 
                   cbar_kws={'label': 'Heart Disease %'})
        ax6.set_title('Heart Disease % by Risk Factors', fontsize=12, fontweight='bold')
        ax6.set_xlabel('Risk Factor Value')
        ax6.set_ylabel('Risk Factor')
    
    # 7. General Health Distribution (Bottom Left)
    ax7 = fig.add_subplot(gs[2, 0])
    if 'GenHealth' in df.columns:
        health_order = ['Excellent', 'Very good', 'Good', 'Fair', 'Poor']
        health_counts = df['GenHealth'].value_counts().reindex(health_order)
        ax7.bar(health_counts.index, health_counts.values, color='purple')
        ax7.set_title('General Health Distribution', fontsize=12, fontweight='bold')
        ax7.set_ylabel('Count')
        ax7.tick_params(axis='x', rotation=45)
    
    # 8. Sleep Time Distribution (Bottom Middle)
    ax8 = fig.add_subplot(gs[2, 1])
    if 'SleepTime' in df.columns:
        ax8.hist(df['SleepTime'], bins=30, color='orange', edgecolor='black')
        ax8.set_title('Sleep Time Distribution', fontsize=12, fontweight='bold')
        ax8.set_xlabel('Sleep Hours')
        ax8.set_ylabel('Frequency')
    
    # 9. Physical Health Days (Bottom Right)
    ax9 = fig.add_subplot(gs[2, 2])
    if 'PhysicalHealth' in df.columns:
        ax9.hist(df['PhysicalHealth'], bins=30, color='brown', edgecolor='black')
        ax9.set_title('Physical Health Days (Not Good)', fontsize=12, fontweight='bold')
        ax9.set_xlabel('Days')
        ax9.set_ylabel('Frequency')
    
    # 10. Mental Health Days (Bottom Far Right)
    ax10 = fig.add_subplot(gs[2, 3])
    if 'MentalHealth' in df.columns:
        ax10.hist(df['MentalHealth'], bins=30, color='gray', edgecolor='black')
        ax10.set_title('Mental Health Days (Not Good)', fontsize=12, fontweight='bold')
        ax10.set_xlabel('Days')
        ax10.set_ylabel('Frequency')
    
    # 11. Model Performance Comparison (Bottom Row)
    ax11 = fig.add_subplot(gs[3, :])
    if modeling_results and 'evaluation' in modeling_results:
        models = list(modeling_results['evaluation'].keys())
        auc_scores = [modeling_results['evaluation'][model]['auc'] for model in models]
        colors_model = ['forestgreen', 'royalblue', 'darkorange']
        bars = ax11.bar(models, auc_scores, color=colors_model[:len(models)], alpha=0.7)
        ax11.set_title('Model Performance Comparison (ROC AUC)', fontsize=12, fontweight='bold')
        ax11.set_ylabel('ROC AUC Score')
        ax11.set_ylim(0, 1)
        ax11.axhline(y=0.5, color='red', linestyle='--', label='Random Guess')
        ax11.legend()
        
        # Add value labels on bars
        for bar, score in zip(bars, auc_scores):
            height = bar.get_height()
            ax11.text(bar.get_x() + bar.get_width()/2., height,
                     f'{score:.3f}', ha='center', va='bottom', fontweight='bold')
    
    plt.suptitle('Cardiovascular Disease Analysis Dashboard', fontsize=16, fontweight='bold', y=0.995)
    plt.show()
    
    print("✓ Dashboard visualization completed")


def create_correlation_heatmap(df: pd.DataFrame) -> None:
    """
    Create correlation heatmap for numeric variables
    
    Args:
        df: Input DataFrame
    """
    print("\n--- Creating Correlation Heatmap ---")
    
    set_style()
    
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    if len(numeric_cols) > 1:
        correlation_matrix = df[numeric_cols].corr()
        
        plt.figure(figsize=(12, 10))
        sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0, 
                    fmt='.2f', linewidths=0.5)
        plt.title('Correlation Matrix')
        plt.tight_layout()
        plt.show()
    
    print("✓ Correlation heatmap completed")


def create_target_distribution_plot(df: pd.DataFrame, target_col: str = 'HeartDisease') -> None:
    """
    Create target variable distribution plot
    
    Args:
        df: Input DataFrame
        target_col: Target column name
    """
    print(f"\n--- Creating {target_col} Distribution Plot ---")
    
    set_style()
    
    if target_col in df.columns:
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        # Count plot
        df[target_col].value_counts().plot(kind='bar', ax=axes[0], color=['skyblue', 'salmon'])
        axes[0].set_title(f'{target_col} Distribution')
        axes[0].set_xlabel(target_col)
        axes[0].set_ylabel('Count')
        axes[0].tick_params(axis='x', rotation=0)
        
        # Pie chart
        df[target_col].value_counts().plot(kind='pie', ax=axes[1], autopct='%1.1f%%',
                                          colors=['skyblue', 'salmon'])
        axes[1].set_title(f'{target_col} Percentage')
        axes[1].set_ylabel('')
        
        plt.tight_layout()
        plt.show()
    
    print(f"✓ {target_col} distribution plot completed")


def create_feature_importance_plot(feature_importance: pd.DataFrame, top_n: int = 15) -> None:
    """
    Create feature importance plot
    
    Args:
        feature_importance: DataFrame with feature importance
        top_n: Number of top features to display
    """
    print(f"\n--- Creating Feature Importance Plot (Top {top_n}) ---")
    
    set_style()
    
    plt.figure(figsize=(12, 8))
    sns.barplot(data=feature_importance.head(top_n), x='Importance', y='Feature', palette='viridis')
    plt.title(f'Top {top_n} Feature Importance')
    plt.xlabel('Importance Score')
    plt.ylabel('Feature')
    plt.tight_layout()
    plt.show()
    
    print(f"✓ Feature importance plot completed")


def create_confusion_matrix_plot(cm: np.ndarray, class_names: list = None) -> None:
    """
    Create confusion matrix visualization
    
    Args:
        cm: Confusion matrix
        class_names: List of class names
    """
    print("\n--- Creating Confusion Matrix Plot ---")
    
    set_style()
    
    if class_names is None:
        class_names = ['No Disease', 'Disease']
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                xticklabels=class_names, yticklabels=class_names)
    plt.title('Confusion Matrix')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.show()
    
    print("✓ Confusion matrix plot completed")


def save_figures(output_dir: str = 'figures') -> None:
    """
    Save all current figures to directory
    
    Args:
        output_dir: Directory to save figures
    """
    import os
    os.makedirs(output_dir, exist_ok=True)
    
    fig_num = 1
    while plt.fignum_exists(fig_num):
        fig = plt.figure(fig_num)
        fig.savefig(f'{output_dir}/figure_{fig_num}.png', dpi=300, bbox_inches='tight')
        fig_num += 1
    
    print(f"✓ Figures saved to {output_dir}/")


if __name__ == "__main__":
    # Example usage - update path to your data location
    from data_collection import load_data
    from data_cleaning import clean_data
    
    try:
        df = load_data("../data/2020/heart_2020_cleaned.csv")
        df_clean = clean_data(df)
        
        create_dashboard(df_clean)
        create_correlation_heatmap(df_clean)
        create_target_distribution_plot(df_clean)
    except FileNotFoundError:
        print("Data file not found. Please update the file path in the script.")
