"""
Modeling Module
Handles feature engineering, model training, and evaluation
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, roc_auc_score, roc_curve
from typing import Dict, Tuple, List
import matplotlib.pyplot as plt
import seaborn as sns


def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    """
    Perform feature engineering
    
    Args:
        df: Input DataFrame
        
    Returns:
        DataFrame with engineered features
    """
    print("\n--- 1. Feature Engineering ---")
    
    df_model = df.copy()
    le = LabelEncoder()
    
    # Encode categorical variables
    categorical_features = df_model.select_dtypes(include=['object', 'category']).columns
    
    for col in categorical_features:
        try:
            df_model[col + '_encoded'] = le.fit_transform(df_model[col].astype(str))
        except:
            pass
    
    # Create BMI categories
    if 'BMI' in df_model.columns:
        df_model['BMI_Category'] = pd.cut(df_model['BMI'], 
                                          bins=[0, 18.5, 25, 30, 100], 
                                          labels=['Underweight', 'Normal', 'Overweight', 'Obese'])
        df_model['BMI_Category_encoded'] = le.fit_transform(df_model['BMI_Category'].astype(str))
    
    # Create sleep categories
    if 'SleepTime' in df_model.columns:
        df_model['Sleep_Category'] = pd.cut(df_model['SleepTime'], 
                                            bins=[0, 6, 8, 24], 
                                            labels=['Short', 'Normal', 'Long'])
        df_model['Sleep_Category_encoded'] = le.fit_transform(df_model['Sleep_Category'].astype(str))
    
    # Create health risk score
    health_components = []
    if 'PhysicalHealth' in df_model.columns:
        health_components.append(df_model['PhysicalHealth'])
    if 'MentalHealth' in df_model.columns:
        health_components.append(df_model['MentalHealth'])
    if 'BMI' in df_model.columns:
        health_components.append((df_model['BMI'] > 30).astype(int) * 5)
    if 'Smoking_encoded' in df_model.columns:
        health_components.append((df_model['Smoking_encoded'] == 1).astype(int) * 3)
    
    if health_components:
        df_model['Health_Risk_Score'] = sum(health_components)
    
    print("Feature engineering completed")
    print(f"Total features: {df_model.shape[1]}")
    
    return df_model


def prepare_features(df: pd.DataFrame, target_col: str = 'HeartDisease') -> Tuple[pd.DataFrame, pd.Series, List]:
    """
    Prepare features for modeling
    
    Args:
        df: Input DataFrame
        target_col: Target column name
        
    Returns:
        Tuple of (X, y, feature_columns)
    """
    print("\n--- 2. Prepare Features ---")
    
    # Get encoded columns
    encoded_cols = [col for col in df.columns if '_encoded' in col]
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    
    # Combine features
    feature_cols = list(set(encoded_cols + numeric_cols) - {target_col + '_encoded'})
    
    # Remove target if present
    if target_col + '_encoded' in feature_cols:
        feature_cols.remove(target_col + '_encoded')
    
    X = df[feature_cols]
    y = df[target_col + '_encoded'] if target_col + '_encoded' in df.columns else None
    
    print(f"Features: {len(feature_cols)}")
    print(f"Samples: {len(X)}")
    
    return X, y, feature_cols


def build_models(X: pd.DataFrame, y: pd.Series, test_size: float = 0.2) -> Dict:
    """
    Build and train multiple classification models
    
    Args:
        X: Feature matrix
        y: Target vector
        test_size: Proportion of data for testing
        
    Returns:
        Dictionary containing trained models and results
    """
    print("\n--- 3. Build Classification Models ---")
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42, stratify=y
    )
    
    print(f"Training set size: {X_train.shape[0]}")
    print(f"Test set size: {X_test.shape[0]}")
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # Train models
    models = {}
    
    print("\nTraining Random Forest...")
    rf_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    rf_model.fit(X_train, y_train)
    models['random_forest'] = {
        'model': rf_model,
        'scaler': None,
        'X_test': X_test,
        'y_test': y_test
    }
    
    print("Training Logistic Regression...")
    lr_model = LogisticRegression(max_iter=1000, random_state=42)
    lr_model.fit(X_train_scaled, y_train)
    models['logistic_regression'] = {
        'model': lr_model,
        'scaler': scaler,
        'X_test': X_test_scaled,
        'y_test': y_test
    }
    
    print("Training Gradient Boosting...")
    gb_model = GradientBoostingClassifier(n_estimators=100, random_state=42)
    gb_model.fit(X_train, y_train)
    models['gradient_boosting'] = {
        'model': gb_model,
        'scaler': None,
        'X_test': X_test,
        'y_test': y_test
    }
    
    print("\n✓ Model training completed")
    
    return models


def evaluate_models(models: Dict) -> Dict:
    """
    Evaluate model performance
    
    Args:
        models: Dictionary of trained models
        
    Returns:
        Dictionary containing evaluation results
    """
    print("\n--- 4. Evaluate Model Performance ---")
    
    results = {}
    
    for model_name, model_data in models.items():
        model = model_data['model']
        X_test = model_data['X_test']
        y_test = model_data['y_test']
        
        # Predictions
        y_pred = model.predict(X_test)
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        
        # Metrics
        auc = roc_auc_score(y_test, y_pred_proba)
        
        results[model_name] = {
            'predictions': y_pred,
            'probabilities': y_pred_proba,
            'auc': auc,
            'classification_report': classification_report(y_test, y_pred, output_dict=True),
            'confusion_matrix': confusion_matrix(y_test, y_pred)
        }
        
        print(f"\n{model_name.replace('_', ' ').title()} Performance:")
        print(f"ROC AUC Score: {auc:.4f}")
    
    # ROC Curve Comparison
    plt.figure(figsize=(10, 8))
    
    for model_name, model_data in models.items():
        model = model_data['model']
        X_test = model_data['X_test']
        y_test = model_data['y_test']
        
        y_pred_proba = model.predict_proba(X_test)[:, 1]
        fpr, tpr, _ = roc_curve(y_test, y_pred_proba)
        auc = results[model_name]['auc']
        
        plt.plot(fpr, tpr, label=f'{model_name.replace("_", " ").title()} (AUC = {auc:.3f})', linewidth=2)
    
    plt.plot([0, 1], [0, 1], 'k--', linewidth=1)
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title('ROC Curve Comparison')
    plt.legend(loc='lower right')
    plt.grid(True, alpha=0.3)
    plt.show()
    
    print("\n✓ Model evaluation completed")
    
    return results


def extract_feature_importance(model: RandomForestClassifier, feature_cols: List, top_n: int = 15) -> pd.DataFrame:
    """
    Extract and visualize feature importance
    
    Args:
        model: Trained Random Forest model
        feature_cols: List of feature names
        top_n: Number of top features to display
        
    Returns:
        DataFrame with feature importance
    """
    print("\n--- 5. Extract Feature Importance ---")
    
    feature_importance = pd.DataFrame({
        'Feature': feature_cols,
        'Importance': model.feature_importances_
    }).sort_values('Importance', ascending=False)
    
    plt.figure(figsize=(12, 8))
    sns.barplot(data=feature_importance.head(top_n), x='Importance', y='Feature', palette='viridis')
    plt.title(f'Top {top_n} Feature Importance')
    plt.xlabel('Importance Score')
    plt.ylabel('Feature')
    plt.tight_layout()
    plt.show()
    
    print(f"Top {top_n} Most Important Features:")
    print(feature_importance.head(top_n).to_string(index=False))
    
    return feature_importance


def build_advanced_models(df: pd.DataFrame, target_col: str = 'HeartDisease') -> Dict:
    """
    Complete modeling pipeline
    
    Args:
        df: Input DataFrame
        target_col: Target column name
        
    Returns:
        Dictionary containing all modeling results
    """
    print("="*60)
    print("PHASE 4: ADVANCED MODELING")
    print("="*60)
    
    results = {}
    
    # Step 1: Feature engineering
    df_model = feature_engineering(df)
    results['feature_engineered_data'] = df_model
    
    # Step 2: Prepare features
    X, y, feature_cols = prepare_features(df_model, target_col)
    results['feature_columns'] = feature_cols
    
    # Step 3: Build models
    models = build_models(X, y)
    results['models'] = models
    
    # Step 4: Evaluate models
    evaluation_results = evaluate_models(models)
    results['evaluation'] = evaluation_results
    
    # Step 5: Feature importance (from Random Forest)
    if 'random_forest' in models:
        rf_model = models['random_forest']['model']
        feature_importance = extract_feature_importance(rf_model, feature_cols)
        results['feature_importance'] = feature_importance
    
    print("\n✓ Advanced modeling completed successfully")
    
    return results


if __name__ == "__main__":
    # Example usage - update path to your data location
    from data_collection import load_data
    from data_cleaning import clean_data
    
    try:
        df = load_data("../data/2020/heart_2020_cleaned.csv")
        df_clean = clean_data(df)
        modeling_results = build_advanced_models(df_clean)
    except FileNotFoundError:
        print("Data file not found. Please update the file path in the script.")
