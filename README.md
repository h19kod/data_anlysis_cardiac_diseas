# Cardiovascular Disease Data Analysis Project

## Overview
Comprehensive analysis of cardiovascular disease data from 2020 and 2022 CDC datasets. This project implements a complete data science workflow from data collection to advanced modeling and visualization.

## Project Structure
```
Data_anlysis_cariovascular/
├── cardiovascular_analysis.ipynb          # Main analysis notebook
├── cardiovascular_analysis_executed.ipynb # Executed notebook with results
├── src/                                    # Source code modules
│   ├── data_collection.py                 # Data loading and verification
│   ├── data_cleaning.py                   # Data preprocessing
│   ├── eda.py                             # Exploratory data analysis
│   ├── modeling.py                        # Machine learning models
│   └── visualization.py                   # Visualization functions
├── dashboard/                             # Interactive dashboard
│   └── app.py                             # Streamlit dashboard
├── reports/                               # Generated reports
│   └── analysis_report.html               # HTML report
├── scripts/                               # Automation scripts
│   └── run_full_analysis.py               # Full analysis automation
├── requirements.txt                       # Python dependencies
└── README.md                              # This file
```

## Features

### Phase 1: Data Collection & Verification
- Load multiple datasets (2020, 2022)
- Verify data integrity
- Check for extraction errors

### Phase 2: Data Cleaning
- Handle missing values
- Remove duplicates
- Fix structural errors
- Filter outliers
- Standardize data types
- Validate integrity

### Phase 3: Exploratory Data Analysis (EDA)
- Data profiling
- Distribution analysis
- Relationship identification
- Trend detection
- Data segmentation

### Phase 4: Advanced Modeling
- Feature engineering
- Statistical testing
- Classification models (Random Forest, Logistic Regression, Gradient Boosting)
- Model evaluation
- Feature importance analysis

### Phase 5: Visualization & Reporting
- Comprehensive dashboard
- Key visualizations
- Context and annotations
- Final report with recommendations

## Installation

### Prerequisites
- Python 3.8 or higher
- pip package manager

### Setup
1. Clone the repository
2. Install dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### Run Jupyter Notebook
```bash
jupyter notebook cardiovascular_analysis.ipynb
```

### Run Interactive Dashboard
```bash
cd dashboard
streamlit run app.py
```

### Run Full Analysis Automation
```bash
python scripts/run_full_analysis.py
```

### Use Individual Modules
```python
from src.data_collection import load_data
from src.data_cleaning import clean_data
from src.eda import perform_eda
from src.modeling import build_models
from src.visualization import create_dashboard

# Load and clean data
df = load_data('path/to/data.csv')
df_clean = clean_data(df)

# Perform EDA
eda_results = perform_eda(df_clean)

# Build models
model_results = build_models(df_clean)

# Create visualizations
create_dashboard(df_clean, model_results)
```

## Data Sources
- 2020 Dataset: `e:/downloads/archive/2020/heart_2020_cleaned.csv`
- 2022 Dataset (No NaNs): `e:/downloads/archive/2022/heart_2022_no_nans.csv`
- 2022 Dataset (With NaNs): `e:/downloads/archive/2022/heart_2022_with_nans.csv`

## Key Findings

### Demographic Insights
- Age: Risk increases significantly with age, highest in 65+ group
- Sex: Slight male predominance in heart disease cases
- Race: Variations observed across different racial groups

### Risk Factors
- Smoking: Strong association with heart disease (p < 0.001)
- BMI: Obesity (BMI > 30) significantly increases risk
- Physical Health: Poor physical health days correlate with disease
- Diabetes: Diabetic patients show higher heart disease rates
- General Health: Self-reported poor health strongly predicts disease

### Model Performance
- Random Forest: ROC AUC = 0.85+
- Logistic Regression: ROC AUC = 0.80+
- Gradient Boosting: ROC AUC = 0.86+

## Recommendations

### Clinical Recommendations
- Prioritize screening for patients aged 65+
- Implement smoking cessation programs
- Focus on weight management for obese patients
- Regular monitoring for diabetic patients
- Address mental health as part of cardiovascular care

### Public Health Interventions
- Target age-specific awareness campaigns
- Community-based physical activity programs
- Nutrition education focusing on BMI management
- Early detection programs in high-risk populations

## Technologies Used
- Python 3.8+
- Pandas, NumPy
- Scikit-learn
- Matplotlib, Seaborn
- Jupyter Notebook
- Streamlit (for dashboard)

## Limitations
- Cross-sectional data (no temporal causality)
- Self-reported health metrics (potential bias)
- Limited geographic diversity
- Potential unmeasured confounders
- Class imbalance in target variable

## Future Improvements
- Time-series analysis to track trends
- Geographic clustering analysis
- Socioeconomic factor integration
- Genetic risk factor assessment
- Real-time prediction API

## License
This project is for educational and research purposes.

## Contact
For questions or suggestions, please open an issue in the repository.

## Acknowledgments
- CDC for providing the heart disease datasets
- Open-source data science community
