"""
Full Analysis Automation Script
Runs the complete cardiovascular disease analysis pipeline
"""

import sys
import os
import argparse
from datetime import datetime
import warnings

# Add parent directory to path
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Suppress warnings
warnings.filterwarnings('ignore')

# Import modules
from src.data_collection import load_data, load_all_datasets, generate_data_report
from src.data_cleaning import clean_data
from src.eda import perform_eda
from src.modeling import build_advanced_models
from src.visualization import create_dashboard, create_correlation_heatmap
from reports.generate_report import generate_html_report, generate_summary_report


def print_section(title):
    """Print section header"""
    print("\n" + "="*70)
    print(f"  {title}")
    print("="*70)


def run_full_analysis(
    data_path_2020: str = "data/2020/heart_2020_cleaned.csv",
    data_path_2022_no_nans: str = "data/2022/heart_2022_no_nans.csv",
    data_path_2022_with_nans: str = "data/2022/heart_2022_with_nans.csv",
    output_dir: str = "output",
    generate_reports: bool = True,
    create_dashboard_flag: bool = True
):
    """
    Run complete analysis pipeline
    
    Args:
        data_path_2020: Path to 2020 dataset
        data_path_2022_no_nans: Path to 2022 dataset without missing values
        data_path_2022_with_nans: Path to 2022 dataset with missing values
        output_dir: Directory for output files
        generate_reports: Whether to generate HTML reports
        create_dashboard_flag: Whether to create visualizations
    """
    
    start_time = datetime.now()
    
    print_section("CARDIOVASCULAR DISEASE ANALYSIS - FULL PIPELINE")
    print(f"Started at: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Output directory: {output_dir}")
    
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    try:
        # ============================================
        # PHASE 1: DATA COLLECTION
        # ============================================
        print_section("PHASE 1: DATA COLLECTION & VERIFICATION")
        
        print("\nLoading datasets...")
        df_2020, df_2022_no_nans, df_2022_with_nans = load_all_datasets(
            data_path_2020, data_path_2022_no_nans, data_path_2022_with_nans
        )
        
        generate_data_report(df_2020, df_2022_no_nans, df_2022_with_nans)
        
        # Use 2020 dataset for main analysis
        df = df_2020.copy()
        
        # ============================================
        # PHASE 2: DATA CLEANING
        # ============================================
        print_section("PHASE 2: DATA CLEANING")
        
        df_clean = clean_data(df, remove_outliers=True)
        
        # Save cleaned data
        cleaned_path = os.path.join(output_dir, "cleaned_data.csv")
        df_clean.to_csv(cleaned_path, index=False)
        print(f"\n✓ Cleaned data saved to: {cleaned_path}")
        
        # ============================================
        # PHASE 3: EXPLORATORY DATA ANALYSIS
        # ============================================
        print_section("PHASE 3: EXPLORATORY DATA ANALYSIS")
        
        eda_results = perform_eda(df_clean, target_col='HeartDisease')
        
        # Save EDA results
        import json
        eda_path = os.path.join(output_dir, "eda_results.json")
        with open(eda_path, 'w') as f:
            json.dump(str(eda_results), f)
        print(f"\n✓ EDA results saved to: {eda_path}")
        
        # ============================================
        # PHASE 4: ADVANCED MODELING
        # ============================================
        print_section("PHASE 4: ADVANCED MODELING")
        
        modeling_results = build_advanced_models(df_clean, target_col='HeartDisease')
        
        # Save modeling results
        model_path = os.path.join(output_dir, "modeling_results.json")
        with open(model_path, 'w') as f:
            json.dump(str(modeling_results), f)
        print(f"\n✓ Modeling results saved to: {model_path}")
        
        # ============================================
        # PHASE 5: VISUALIZATION
        # ============================================
        if create_dashboard_flag:
            print_section("PHASE 5: VISUALIZATION")
            
            create_dashboard(df_clean, modeling_results)
            create_correlation_heatmap(df_clean)
            
            print("\n✓ Visualizations created")
        
        # ============================================
        # PHASE 6: REPORT GENERATION
        # ============================================
        if generate_reports:
            print_section("PHASE 6: REPORT GENERATION")
            
            # Generate HTML report
            html_report_path = os.path.join(output_dir, "analysis_report.html")
            generate_html_report(df_clean, modeling_results, html_report_path)
            
            # Generate summary report
            summary_report_path = os.path.join(output_dir, "summary.txt")
            generate_summary_report(df_clean, summary_report_path)
            
            print(f"\n✓ Reports generated in: {output_dir}")
        
        # ============================================
        # COMPLETION SUMMARY
        # ============================================
        end_time = datetime.now()
        duration = end_time - start_time
        
        print_section("ANALYSIS COMPLETED SUCCESSFULLY")
        print(f"Started at: {start_time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Completed at: {end_time.strftime('%Y-%m-%d %H:%M:%S')}")
        print(f"Duration: {duration}")
        print(f"\nOutput files saved to: {output_dir}")
        print("\nGenerated files:")
        for file in os.listdir(output_dir):
            file_path = os.path.join(output_dir, file)
            file_size = os.path.getsize(file_path) / 1024  # KB
            print(f"  - {file} ({file_size:.2f} KB)")
        
        print("\n" + "="*70)
        print("  ✓ ALL TASKS COMPLETED SUCCESSFULLY")
        print("="*70)
        
        return True
        
    except Exception as e:
        print(f"\n❌ ERROR: {str(e)}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Main function with command line arguments"""
    parser = argparse.ArgumentParser(
        description='Run full cardiovascular disease analysis pipeline'
    )
    
    parser.add_argument(
        '--data-2020',
        default="data/2020/heart_2020_cleaned.csv",
        help='Path to 2020 dataset'
    )
    
    parser.add_argument(
        '--data-2022-no-nans',
        default="data/2022/heart_2022_no_nans.csv",
        help='Path to 2022 dataset without missing values'
    )
    
    parser.add_argument(
        '--data-2022-with-nans',
        default="data/2022/heart_2022_with_nans.csv",
        help='Path to 2022 dataset with missing values'
    )
    
    parser.add_argument(
        '--output-dir',
        default="output",
        help='Output directory for results'
    )
    
    parser.add_argument(
        '--no-reports',
        action='store_true',
        help='Skip report generation'
    )
    
    parser.add_argument(
        '--no-visualizations',
        action='store_true',
        help='Skip visualization creation'
    )
    
    args = parser.parse_args()
    
    success = run_full_analysis(
        data_path_2020=args.data_2020,
        data_path_2022_no_nans=args.data_2022_no_nans,
        data_path_2022_with_nans=args.data_2022_with_nans,
        output_dir=args.output_dir,
        generate_reports=not args.no_reports,
        create_dashboard_flag=not args.no_visualizations
    )
    
    sys.exit(0 if success else 1)


if __name__ == "__main__":
    main()
