"""
Data Collection Module
Handles loading and verification of cardiovascular disease datasets
"""

import pandas as pd
import numpy as np
from typing import Tuple, Dict


def load_data(file_path: str) -> pd.DataFrame:
    """
    Load data from CSV file
    
    Args:
        file_path: Path to the CSV file
        
    Returns:
        DataFrame containing the loaded data
    """
    try:
        df = pd.read_csv(file_path)
        print(f"Successfully loaded data from {file_path}")
        print(f"Shape: {df.shape}")
        return df
    except Exception as e:
        print(f"Error loading data: {e}")
        raise


def load_all_datasets(
    path_2020: str,
    path_2022_no_nans: str,
    path_2022_with_nans: str
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Load all three datasets
    
    Args:
        path_2020: Path to 2020 dataset
        path_2022_no_nans: Path to 2022 dataset without missing values
        path_2022_with_nans: Path to 2022 dataset with missing values
        
    Returns:
        Tuple of three DataFrames
    """
    print("="*60)
    print("PHASE 1: DATA COLLECTION & VERIFICATION")
    print("="*60)
    
    print("\n--- Loading Datasets ---")
    df_2020 = load_data(path_2020)
    df_2022_no_nans = load_data(path_2022_no_nans)
    df_2022_with_nans = load_data(path_2022_with_nans)
    
    return df_2020, df_2022_no_nans, df_2022_with_nans


def verify_data_integrity(df: pd.DataFrame, dataset_name: str) -> Dict:
    """
    Verify data integrity
    
    Args:
        df: DataFrame to verify
        dataset_name: Name of the dataset
        
    Returns:
        Dictionary containing verification results
    """
    print(f"\n--- Verifying {dataset_name} ---")
    
    results = {
        'shape': df.shape,
        'missing_values': df.isnull().sum().sum(),
        'duplicates': df.duplicated().sum(),
        'memory_usage_mb': df.memory_usage(deep=True).sum() / 1024**2,
        'columns': list(df.columns)
    }
    
    print(f"Shape: {results['shape']}")
    print(f"Missing values: {results['missing_values']}")
    print(f"Duplicates: {results['duplicates']}")
    print(f"Memory usage: {results['memory_usage_mb']:.2f} MB")
    
    return results


def generate_data_report(
    df_2020: pd.DataFrame,
    df_2022_no_nans: pd.DataFrame,
    df_2022_with_nans: pd.DataFrame
) -> None:
    """
    Generate comprehensive data collection report
    
    Args:
        df_2020: 2020 dataset
        df_2022_no_nans: 2022 dataset without missing values
        df_2022_with_nans: 2022 dataset with missing values
    """
    print("\n--- Data Integrity Verification ---")
    
    verify_2020 = verify_data_integrity(df_2020, "2020 Dataset")
    verify_2022_no_nans = verify_data_integrity(df_2022_no_nans, "2022 Dataset (No NaNs)")
    verify_2022_with_nans = verify_data_integrity(df_2022_with_nans, "2022 Dataset (With NaNs)")
    
    print("\n--- Extraction Error Check ---")
    print(f"2020 missing values: {df_2020.isnull().sum().sum()}")
    print(f"2022 (No NaNs) missing values: {df_2022_no_nans.isnull().sum().sum()}")
    print(f"2022 (With NaNs) missing values: {df_2022_with_nans.isnull().sum().sum()}")
    
    print("\n✓ Data collection completed successfully")


if __name__ == "__main__":
    # Example usage - update paths to your data location
    path_2020 = "../data/2020/heart_2020_cleaned.csv"
    path_2022_no_nans = "../data/2022/heart_2022_no_nans.csv"
    path_2022_with_nans = "../data/2022/heart_2022_with_nans.csv"
    
    try:
        df_2020, df_2022_no_nans, df_2022_with_nans = load_all_datasets(
            path_2020, path_2022_no_nans, path_2022_with_nans
        )
        
        generate_data_report(df_2020, df_2022_no_nans, df_2022_with_nans)
    except FileNotFoundError:
        print("Data files not found. Please update the file paths in the script.")
