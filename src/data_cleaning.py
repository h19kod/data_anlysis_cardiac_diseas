"""
Data Cleaning Module
Handles data preprocessing, cleaning, and validation
"""

import pandas as pd
import numpy as np
from typing import Tuple


def handle_missing_values(df: pd.DataFrame) -> pd.DataFrame:
    """
    Handle missing values in the dataset
    
    Args:
        df: Input DataFrame
        
    Returns:
        DataFrame with missing values handled
    """
    print("\n--- 1. Handle Missing Values ---")
    print("Missing values per column:")
    print(df.isnull().sum())
    
    # For this dataset, we'll drop rows with missing values
    # In practice, you might want to impute based on the column type
    df_clean = df.dropna()
    
    print(f"Removed {len(df) - len(df_clean)} rows with missing values")
    return df_clean


def remove_duplicates(df: pd.DataFrame) -> pd.DataFrame:
    """
    Remove duplicate records
    
    Args:
        df: Input DataFrame
        
    Returns:
        DataFrame with duplicates removed
    """
    print("\n--- 2. Remove Duplicates ---")
    duplicates = df.duplicated().sum()
    print(f"Duplicates found: {duplicates}")
    
    if duplicates > 0:
        df_clean = df.drop_duplicates()
        print(f"Removed {duplicates} duplicates")
        return df_clean
    
    return df


def fix_structural_errors(df: pd.DataFrame) -> pd.DataFrame:
    """
    Fix structural errors and inconsistencies
    
    Args:
        df: Input DataFrame
        
    Returns:
        DataFrame with structural errors fixed
    """
    print("\n--- 3. Fix Structural Errors ---")
    
    # Check for inconsistent categorical values
    categorical_cols = df.select_dtypes(include=['object']).columns
    
    for col in categorical_cols:
        unique_values = df[col].unique()
        if len(unique_values) < 20:  # Only show for reasonable number of categories
            print(f"{col}: {list(unique_values)}")
    
    # Standardize string columns (strip whitespace, capitalize)
    for col in categorical_cols:
        if df[col].dtype == 'object':
            df[col] = df[col].str.strip()
    
    return df


def filter_outliers(df: pd.DataFrame, column: str = 'BMI') -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Filter outliers from specified column
    
    Args:
        df: Input DataFrame
        column: Column to filter outliers from
        
    Returns:
        Tuple of (cleaned DataFrame, outliers DataFrame)
    """
    print(f"\n--- 4. Filter Outliers ({column}) ---")
    
    if column not in df.columns:
        print(f"Column {column} not found, skipping outlier detection")
        return df, pd.DataFrame()
    
    print(f"{column} Statistics:")
    print(df[column].describe())
    
    # Define outlier thresholds (can be adjusted based on domain knowledge)
    lower_bound = df[column].quantile(0.01)
    upper_bound = df[column].quantile(0.99)
    
    outliers = df[(df[column] < lower_bound) | (df[column] > upper_bound)]
    df_clean = df[(df[column] >= lower_bound) & (df[column] <= upper_bound)]
    
    print(f"Outliers detected: {len(outliers)} records")
    print(f"Lower bound: {lower_bound:.2f}, Upper bound: {upper_bound:.2f}")
    
    return df_clean, outliers


def standardize_data_types(df: pd.DataFrame) -> pd.DataFrame:
    """
    Standardize data types
    
    Args:
        df: Input DataFrame
        
    Returns:
        DataFrame with standardized data types
    """
    print("\n--- 5. Standardize Data Types ---")
    print("Original data types:")
    print(df.dtypes)
    
    # Convert categorical columns to category type
    categorical_cols = df.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        df[col] = df[col].astype('category')
    
    # Ensure numeric columns are proper numeric types
    numeric_cols = df.select_dtypes(include=[np.number]).columns
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    
    print("Standardized data types:")
    print(df.dtypes)
    
    return df


def validate_integrity(df: pd.DataFrame) -> bool:
    """
    Validate data integrity against business rules
    
    Args:
        df: Input DataFrame
        
    Returns:
        Boolean indicating if data passes validation
    """
    print("\n--- 6. Validate Integrity ---")
    print("Business Rule Validation:")
    
    validation_passed = True
    
    # Check BMI is positive
    if 'BMI' in df.columns:
        bmi_positive = (df['BMI'] > 0).all()
        print(f"- BMI should be positive: {bmi_positive}")
        validation_passed = validation_passed and bmi_positive
    
    # Check SleepTime is positive
    if 'SleepTime' in df.columns:
        sleep_positive = (df['SleepTime'] > 0).all()
        print(f"- SleepTime should be positive: {sleep_positive}")
        validation_passed = validation_passed and sleep_positive
    
    # Check PhysicalHealth is non-negative
    if 'PhysicalHealth' in df.columns:
        physical_non_negative = (df['PhysicalHealth'] >= 0).all()
        print(f"- PhysicalHealth should be non-negative: {physical_non_negative}")
        validation_passed = validation_passed and physical_non_negative
    
    # Check MentalHealth is non-negative
    if 'MentalHealth' in df.columns:
        mental_non_negative = (df['MentalHealth'] >= 0).all()
        print(f"- MentalHealth should be non-negative: {mental_non_negative}")
        validation_passed = validation_passed and mental_non_negative
    
    if validation_passed:
        print("✓ All validation checks passed")
    else:
        print("⚠ Some validation checks failed")
    
    return validation_passed


def clean_data(df: pd.DataFrame, remove_outliers: bool = True) -> pd.DataFrame:
    """
    Perform complete data cleaning pipeline
    
    Args:
        df: Input DataFrame
        remove_outliers: Whether to remove outliers
        
    Returns:
        Cleaned DataFrame
    """
    print("="*60)
    print("PHASE 2: DATA CLEANING")
    print("="*60)
    
    df_clean = df.copy()
    
    # Step 1: Handle missing values
    df_clean = handle_missing_values(df_clean)
    
    # Step 2: Remove duplicates
    df_clean = remove_duplicates(df_clean)
    
    # Step 3: Fix structural errors
    df_clean = fix_structural_errors(df_clean)
    
    # Step 4: Filter outliers (optional)
    if remove_outliers:
        df_clean, outliers = filter_outliers(df_clean, 'BMI')
    
    # Step 5: Standardize data types
    df_clean = standardize_data_types(df_clean)
    
    # Step 6: Validate integrity
    validate_integrity(df_clean)
    
    print(f"\n✓ Data cleaning completed")
    print(f"Original shape: {df.shape}")
    print(f"Cleaned shape: {df_clean.shape}")
    print(f"Records removed: {len(df) - len(df_clean)}")
    
    return df_clean


if __name__ == "__main__":
    # Example usage - update path to your data location
    from data_collection import load_data
    
    try:
        df = load_data("../data/2020/heart_2020_cleaned.csv")
        df_clean = clean_data(df)
        print(df_clean.head())
    except FileNotFoundError:
        print("Data file not found. Please update the file path in the script.")
