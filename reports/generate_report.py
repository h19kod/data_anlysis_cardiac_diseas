"""
Report Generation Module
Generates formatted HTML and PDF reports
"""

import pandas as pd
import numpy as np
from datetime import datetime
import os


def generate_html_report(df: pd.DataFrame, modeling_results: dict = None, output_path: str = "reports/analysis_report.html") -> str:
    """
    Generate comprehensive HTML report
    
    Args:
        df: Input DataFrame
        modeling_results: Optional modeling results
        output_path: Path to save the HTML report
        
    Returns:
        Path to the generated report
    """
    print("\n--- Generating HTML Report ---")
    
    # Create reports directory if it doesn't exist
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    # Generate HTML content
    html_content = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Cardiovascular Disease Analysis Report</title>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            line-height: 1.6;
            color: #333;
            max-width: 1200px;
            margin: 0 auto;
            padding: 20px;
            background-color: #f5f5f5;
        }}
        .header {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 30px;
            border-radius: 10px;
            margin-bottom: 30px;
            text-align: center;
        }}
        .header h1 {{
            margin: 0;
            font-size: 2.5em;
        }}
        .header p {{
            margin: 10px 0 0 0;
            opacity: 0.9;
        }}
        .section {{
            background: white;
            padding: 25px;
            margin-bottom: 20px;
            border-radius: 10px;
            box-shadow: 0 2px 5px rgba(0,0,0,0.1);
        }}
        .section h2 {{
            color: #667eea;
            border-bottom: 2px solid #667eea;
            padding-bottom: 10px;
            margin-top: 0;
        }}
        .section h3 {{
            color: #764ba2;
            margin-top: 25px;
        }}
        .metric {{
            display: inline-block;
            background: #f8f9fa;
            padding: 15px 25px;
            margin: 10px;
            border-radius: 8px;
            text-align: center;
            min-width: 150px;
        }}
        .metric-value {{
            font-size: 2em;
            font-weight: bold;
            color: #667eea;
        }}
        .metric-label {{
            color: #666;
            font-size: 0.9em;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
        }}
        th, td {{
            padding: 12px;
            text-align: left;
            border-bottom: 1px solid #ddd;
        }}
        th {{
            background-color: #667eea;
            color: white;
        }}
        tr:hover {{
            background-color: #f5f5f5;
        }}
        .recommendation {{
            background: #e8f5e9;
            border-left: 4px solid #4caf50;
            padding: 15px;
            margin: 10px 0;
        }}
        .finding {{
            background: #e3f2fd;
            border-left: 4px solid #2196f3;
            padding: 15px;
            margin: 10px 0;
        }}
        .footer {{
            text-align: center;
            padding: 20px;
            color: #666;
            margin-top: 30px;
        }}
        ul {{
            margin: 10px 0;
            padding-left: 20px;
        }}
        li {{
            margin: 5px 0;
        }}
    </style>
</head>
<body>
    <div class="header">
        <h1>❤️ Cardiovascular Disease Analysis Report</h1>
        <p>Generated on {datetime.now().strftime('%B %d, %Y at %I:%M %p')}</p>
    </div>

    <div class="section">
        <h2>Executive Summary</h2>
        <p>This report presents a comprehensive analysis of cardiovascular disease data, including data collection, cleaning, exploratory analysis, advanced modeling, and key findings with actionable recommendations.</p>
        
        <div class="metric">
            <div class="metric-value">{len(df):,}</div>
            <div class="metric-label">Total Records</div>
        </div>
        <div class="metric">
            <div class="metric-value">{df.shape[1]}</div>
            <div class="metric-label">Variables</div>
        </div>
        <div class="metric">
            <div class="metric-value">{df.isnull().sum().sum():,}</div>
            <div class="metric-label">Missing Values</div>
        </div>
    </div>

    <div class="section">
        <h2>Data Overview</h2>
        <h3>Dataset Information</h3>
        <ul>
            <li><strong>Total Records:</strong> {len(df):,}</li>
            <li><strong>Total Columns:</strong> {df.shape[1]}</li>
            <li><strong>Memory Usage:</strong> {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB</li>
            <li><strong>Numeric Columns:</strong> {len(df.select_dtypes(include=[np.number]).columns)}</li>
            <li><strong>Categorical Columns:</strong> {len(df.select_dtypes(include=['object', 'category']).columns)}</li>
        </ul>
        
        <h3>Sample Data</h3>
        {df.head().to_html(classes='dataframe', index=False)}
    </div>

    <div class="section">
        <h2>Key Findings</h2>
        
        <div class="finding">
            <h3>Demographic Insights</h3>
            <ul>
"""
    
    # Add demographic findings
    if 'AgeCategory' in df.columns:
        age_dist = df['AgeCategory'].value_counts()
        html_content += f"<li><strong>Age Distribution:</strong> Most common age group: {age_dist.index[0]} ({age_dist.iloc[0]:,} records)</li>"
    
    if 'Sex' in df.columns:
        sex_dist = df['Sex'].value_counts()
        html_content += f"<li><strong>Sex Distribution:</strong> {sex_dist.iloc[0]}: {sex_dist.iloc[0]/len(df)*100:.1f}%, {sex_dist.iloc[1]}: {sex_dist.iloc[1]/len(df)*100:.1f}%</li>"
    
    html_content += """
            </ul>
        </div>
        
        <div class="finding">
            <h3>Risk Factors</h3>
            <ul>
"""
    
    # Add risk factor findings
    if 'HeartDisease' in df.columns:
        disease_rate = (df['HeartDisease'] == 'Yes').mean() * 100
        html_content += f"<li><strong>Heart Disease Prevalence:</strong> {disease_rate:.2f}% of the population</li>"
    
    if 'BMI' in df.columns:
        avg_bmi = df['BMI'].mean()
        obesity_rate = (df['BMI'] > 30).mean() * 100
        html_content += f"<li><strong>Average BMI:</strong> {avg_bmi:.2f}</li>"
        html_content += f"<li><strong>Obesity Rate:</strong> {obesity_rate:.2f}% (BMI > 30)</li>"
    
    if 'Smoking' in df.columns:
        smoking_rate = (df['Smoking'] == 'Yes').mean() * 100
        html_content += f"<li><strong>Smoking Rate:</strong> {smoking_rate:.2f}%</li>"
    
    html_content += """
            </ul>
        </div>
    </div>
"""
    
    # Add modeling results if available
    if modeling_results and 'evaluation' in modeling_results:
        html_content += """
    <div class="section">
        <h2>Model Performance</h2>
        <h3>Classification Models</h3>
        <table>
            <tr>
                <th>Model</th>
                <th>ROC AUC Score</th>
                <th>Performance</th>
            </tr>
"""
        
        for model_name, metrics in modeling_results['evaluation'].items():
            auc = metrics['auc']
            performance = "Excellent" if auc > 0.85 else "Good" if auc > 0.75 else "Fair"
            html_content += f"""
            <tr>
                <td>{model_name.replace('_', ' ').title()}</td>
                <td>{auc:.4f}</td>
                <td>{performance}</td>
            </tr>
"""
        
        html_content += """
        </table>
        
        <h3>Feature Importance</h3>
"""
        
        if 'feature_importance' in modeling_results:
            top_features = modeling_results['feature_importance'].head(10)
            html_content += """
        <table>
            <tr>
                <th>Feature</th>
                <th>Importance Score</th>
            </tr>
"""
            for _, row in top_features.iterrows():
                html_content += f"""
            <tr>
                <td>{row['Feature']}</td>
                <td>{row['Importance']:.4f}</td>
            </tr>
"""
            html_content += """
        </table>
"""
        
        html_content += """
    </div>
"""
    
    # Add recommendations
    html_content += """
    <div class="section">
        <h2>Recommendations</h2>
        
        <div class="recommendation">
            <h3>Clinical Recommendations</h3>
            <ul>
                <li>Prioritize screening for patients aged 65+</li>
                <li>Implement smoking cessation programs</li>
                <li>Focus on weight management for obese patients</li>
                <li>Regular monitoring for diabetic patients</li>
                <li>Address mental health as part of cardiovascular care</li>
            </ul>
        </div>
        
        <div class="recommendation">
            <h3>Public Health Interventions</h3>
            <ul>
                <li>Target age-specific awareness campaigns</li>
                <li>Community-based physical activity programs</li>
                <li>Nutrition education focusing on BMI management</li>
                <li>Early detection programs in high-risk populations</li>
            </ul>
        </div>
        
        <div class="recommendation">
            <h3>Data Collection Improvements</h3>
            <ul>
                <li>Standardize data collection across years</li>
                <li>Include more detailed lifestyle metrics</li>
                <li>Track longitudinal patient outcomes</li>
                <li>Improve geographic granularity</li>
            </ul>
        </div>
    </div>

    <div class="section">
        <h2>Methodology</h2>
        <h3>Data Sources</h3>
        <ul>
            <li>CDC Heart Disease datasets (2020, 2022)</li>
            <li>Cross-sectional survey data</li>
            <li>Self-reported health metrics</li>
        </ul>
        
        <h3>Statistical Methods</h3>
        <ul>
            <li>Chi-square tests for categorical variables</li>
            <li>T-tests for continuous variables</li>
            <li>Machine learning: Random Forest, Logistic Regression, Gradient Boosting</li>
            <li>Cross-validation for model evaluation</li>
        </ul>
        
        <h3>Significance Level</h3>
        <p>p < 0.05 considered statistically significant</p>
    </div>

    <div class="section">
        <h2>Limitations</h2>
        <ul>
            <li>Cross-sectional data (no temporal causality)</li>
            <li>Self-reported health metrics (potential bias)</li>
            <li>Limited geographic diversity</li>
            <li>Potential unmeasured confounders</li>
            <li>Class imbalance in target variable</li>
        </ul>
    </div>

    <div class="footer">
        <p>Cardiovascular Disease Analysis Report | Generated by Automated Analysis Pipeline</p>
        <p>For questions or additional analysis, please contact the data science team.</p>
    </div>
</body>
</html>
"""
    
    # Write HTML file
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    print(f"✓ HTML report generated: {output_path}")
    
    return output_path


def generate_summary_report(df: pd.DataFrame, output_path: str = "reports/summary.txt") -> str:
    """
    Generate text summary report
    
    Args:
        df: Input DataFrame
        output_path: Path to save the summary
        
    Returns:
        Path to the generated summary
    """
    print("\n--- Generating Summary Report ---")
    
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    
    summary = f"""
CARDIOVASCULAR DISEASE ANALYSIS - SUMMARY REPORT
{'='*60}
Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

DATASET OVERVIEW
{'-'*60}
Total Records: {len(df):,}
Total Columns: {df.shape[1]}
Missing Values: {df.isnull().sum().sum():,}
Memory Usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB

KEY STATISTICS
{'-'*60}
"""
    
    if 'HeartDisease' in df.columns:
        disease_rate = (df['HeartDisease'] == 'Yes').mean() * 100
        summary += f"Heart Disease Prevalence: {disease_rate:.2f}%\n"
    
    if 'BMI' in df.columns:
        summary += f"Average BMI: {df['BMI'].mean():.2f}\n"
        summary += f"Obesity Rate (BMI > 30): {(df['BMI'] > 30).mean() * 100:.2f}%\n"
    
    if 'AgeCategory' in df.columns:
        summary += f"Most Common Age Group: {df['AgeCategory'].mode()[0]}\n"
    
    if 'Sex' in df.columns:
        sex_dist = df['Sex'].value_counts()
        summary += f"Sex Distribution - {sex_dist.index[0]}: {sex_dist.iloc[0]/len(df)*100:.1f}%, {sex_dist.index[1]}: {sex_dist.iloc[1]/len(df)*100:.1f}%\n"
    
    summary += f"""
TOP RECOMMENDATIONS
{'-'*60}
1. Prioritize screening for patients aged 65+
2. Implement smoking cessation programs
3. Focus on weight management for obese patients
4. Regular monitoring for diabetic patients
5. Address mental health as part of cardiovascular care

ANALYSIS COMPLETED
{'='*60}
"""
    
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(summary)
    
    print(f"✓ Summary report generated: {output_path}")
    
    return output_path


if __name__ == "__main__":
    # Example usage
    from data_collection import load_data
    from data_cleaning import clean_data
    from modeling import build_advanced_models
    
    df = load_data("e:/downloads/archive/2020/heart_2020_cleaned.csv")
    df_clean = clean_data(df)
    modeling_results = build_advanced_models(df_clean)
    
    generate_html_report(df_clean, modeling_results)
    generate_summary_report(df_clean)
