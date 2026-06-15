"""
Interactive Streamlit Dashboard for Cardiovascular Disease Analysis
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import sys
import os

# Add parent directory to path to import modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data_collection import load_data
from src.data_cleaning import clean_data
from src.eda import perform_eda
from src.modeling import build_advanced_models
from src.visualization import create_dashboard

# Set page config
st.set_page_config(
    page_title="Cardiovascular Disease Analysis",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main {
        background-color: #f5f5f5;
    }
    .stApp {
        background-color: #f5f5f5;
    }
    h1, h2, h3 {
        color: #1f77b4;
    }
</style>
""", unsafe_allow_html=True)

# Title
st.title("❤️ Cardiovascular Disease Analysis Dashboard")
st.markdown("---")

# Sidebar
st.sidebar.header("Configuration")

# Data source selection
st.sidebar.subheader("Data Source")
data_source = st.sidebar.selectbox(
    "Select Dataset",
    ["2020 Dataset", "2022 Dataset (No NaNs)", "2022 Dataset (With NaNs)"]
)

# File paths
data_paths = {
    "2020 Dataset": "e:/downloads/archive/2020/heart_2020_cleaned.csv",
    "2022 Dataset (No NaNs)": "e:/downloads/archive/2022/heart_2022_no_nans.csv",
    "2022 Dataset (With NaNs)": "e:/downloads/archive/2022/heart_2022_with_nans.csv"
}

selected_path = data_paths[data_source]

# Load data button
load_button = st.sidebar.button("Load Data")

# Analysis options
st.sidebar.subheader("Analysis Options")
show_eda = st.sidebar.checkbox("Exploratory Data Analysis", value=True)
show_modeling = st.sidebar.checkbox("Advanced Modeling", value=True)
show_visualizations = st.sidebar.checkbox("Visualizations", value=True)

# Main content
if load_button or 'df' not in st.session_state:
    with st.spinner("Loading data..."):
        try:
            df = load_data(selected_path)
            st.session_state.df = df
            st.session_state.data_loaded = True
            st.success(f"Data loaded successfully! Shape: {df.shape}")
        except Exception as e:
            st.error(f"Error loading data: {e}")
            st.session_state.data_loaded = False

if 'data_loaded' in st.session_state and st.session_state.data_loaded:
    df = st.session_state.df
    
    # Data Overview
    st.header("📊 Data Overview")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        st.metric("Total Records", f"{len(df):,}")
    with col2:
        st.metric("Total Columns", f"{df.shape[1]}")
    with col3:
        st.metric("Missing Values", f"{df.isnull().sum().sum():,}")
    
    # Display first rows
    st.subheader("Sample Data")
    st.dataframe(df.head())
    
    # Column information
    with st.expander("Column Information"):
        col_info = pd.DataFrame({
            'Column': df.columns,
            'Data Type': df.dtypes,
            'Non-Null Count': df.count(),
            'Null Count': df.isnull().sum()
        })
        st.dataframe(col_info)
    
    # Exploratory Data Analysis
    if show_eda:
        st.header("🔍 Exploratory Data Analysis")
        
        # Target variable distribution
        st.subheader("Target Variable Distribution")
        if 'HeartDisease' in df.columns:
            col1, col2 = st.columns(2)
            
            with col1:
                disease_counts = df['HeartDisease'].value_counts()
                fig_pie = px.pie(
                    values=disease_counts.values,
                    names=disease_counts.index,
                    title="Heart Disease Distribution",
                    color_discrete_sequence=['#636EFA', '#EF553B']
                )
                st.plotly_chart(fig_pie, use_container_width=True)
            
            with col2:
                fig_bar = px.bar(
                    x=disease_counts.index,
                    y=disease_counts.values,
                    title="Heart Disease Count",
                    color=disease_counts.index,
                    color_discrete_sequence=['#636EFA', '#EF553B']
                )
                st.plotly_chart(fig_bar, use_container_width=True)
        elif 'HadHeartAttack' in df.columns:
            disease_counts = df['HadHeartAttack'].value_counts()
            fig_pie = px.pie(
                values=disease_counts.values,
                names=disease_counts.index,
                title="Heart Attack Distribution",
                color_discrete_sequence=['#636EFA', '#EF553B']
            )
            st.plotly_chart(fig_pie, use_container_width=True)
        
        # Demographic distributions
        st.subheader("Demographic Distributions")
        
        col1, col2 = st.columns(2)
        
        with col1:
            if 'AgeCategory' in df.columns:
                age_counts = df['AgeCategory'].value_counts().sort_index()
                fig_age = px.bar(
                    x=age_counts.index,
                    y=age_counts.values,
                    title="Age Distribution",
                    color_discrete_sequence=['#00CC96']
                )
                fig_age.update_layout(xaxis_tickangle=-45)
                st.plotly_chart(fig_age, use_container_width=True)
        
        with col2:
            if 'Sex' in df.columns:
                sex_counts = df['Sex'].value_counts()
                fig_sex = px.pie(
                    values=sex_counts.values,
                    names=sex_counts.index,
                    title="Sex Distribution",
                    color_discrete_sequence=['#FECB52', '#AB63FA']
                )
                st.plotly_chart(fig_sex, use_container_width=True)
        
        # Numeric distributions
        st.subheader("Numeric Variable Distributions")
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()[:4]
        
        for col in numeric_cols:
            fig_hist = px.histogram(
                df, 
                x=col, 
                nbins=50,
                title=f"{col} Distribution",
                color_discrete_sequence=['#19D3F3']
            )
            st.plotly_chart(fig_hist, use_container_width=True)
    
    # Advanced Modeling
    if show_modeling:
        st.header("🤖 Advanced Modeling")
        
        if st.button("Train Models"):
            with st.spinner("Training models..."):
                try:
                    # Clean data
                    df_clean = clean_data(df)
                    
                    # Build models
                    modeling_results = build_advanced_models(df_clean)
                    st.session_state.modeling_results = modeling_results
                    st.success("Models trained successfully!")
                except Exception as e:
                    st.error(f"Error training models: {e}")
        
        if 'modeling_results' in st.session_state:
            modeling_results = st.session_state.modeling_results
            
            # Model performance
            st.subheader("Model Performance")
            
            if 'evaluation' in modeling_results:
                eval_data = modeling_results['evaluation']
                
                models = list(eval_data.keys())
                auc_scores = [eval_data[model]['auc'] for model in models]
                
                fig_perf = px.bar(
                    x=models,
                    y=auc_scores,
                    title="Model Performance (ROC AUC)",
                    color=auc_scores,
                    color_continuous_scale='Viridis'
                )
                fig_perf.add_hline(y=0.5, line_dash="dash", line_color="red",
                                  annotation_text="Random Guess")
                st.plotly_chart(fig_perf, use_container_width=True)
                
                # Detailed metrics
                for model_name in models:
                    with st.expander(f"{model_name.replace('_', ' ').title()} Details"):
                        st.write(f"ROC AUC: {eval_data[model_name]['auc']:.4f}")
                        
                        # Classification report
                        report = eval_data[model_name]['classification_report']
                        st.write("Classification Report:")
                        st.dataframe(pd.DataFrame(report).transpose())
            
            # Feature importance
            if 'feature_importance' in modeling_results:
                st.subheader("Feature Importance")
                
                feature_imp = modeling_results['feature_importance'].head(15)
                
                fig_imp = px.bar(
                    feature_imp,
                    x='Importance',
                    y='Feature',
                    orientation='h',
                    title="Top 15 Feature Importance",
                    color='Importance',
                    color_continuous_scale='Viridis'
                )
                st.plotly_chart(fig_imp, use_container_width=True)
    
    # Visualizations
    if show_visualizations:
        st.header("📈 Interactive Visualizations")
        
        # Correlation heatmap
        st.subheader("Correlation Matrix")
        
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        if len(numeric_cols) > 1:
            corr_matrix = df[numeric_cols].corr()
            
            fig_corr = px.imshow(
                corr_matrix,
                title="Correlation Matrix",
                color_continuous_scale='RdBu',
                aspect='auto'
            )
            st.plotly_chart(fig_corr, use_container_width=True)
        
        # Risk factor analysis
        if 'HeartDisease' in df.columns:
            st.subheader("Risk Factor Analysis")
            
            risk_factors = ['Smoking', 'AlcoholDrinking', 'Stroke', 'DiffWalking', 
                           'Diabetic', 'PhysicalActivity', 'Asthma', 'KidneyDisease']
            
            available_factors = [f for f in risk_factors if f in df.columns]
            
            if available_factors:
                selected_factor = st.selectbox("Select Risk Factor", available_factors)
                
                factor_disease = pd.crosstab(df[selected_factor], df['HeartDisease'], normalize='index') * 100
                
                fig_factor = px.bar(
                    factor_disease,
                    title=f"Heart Disease % by {selected_factor}",
                    barmode='group',
                    color_discrete_sequence=['#636EFA', '#EF553B']
                )
                st.plotly_chart(fig_factor, use_container_width=True)
        
        # Age vs Heart Disease
        if 'AgeCategory' in df.columns and 'HeartDisease' in df.columns:
            st.subheader("Heart Disease by Age Category")
            
            age_disease = pd.crosstab(df['AgeCategory'], df['HeartDisease'], normalize='index') * 100
            
            fig_age_disease = px.bar(
                age_disease,
                title="Heart Disease Prevalence by Age",
                barmode='stack',
                color_discrete_sequence=['#636EFA', '#EF553B']
            )
            fig_age_disease.update_layout(xaxis_tickangle=-45)
            st.plotly_chart(fig_age_disease, use_container_width=True)
    
    # Download options
    st.header("💾 Download Data")
    
    col1, col2 = st.columns(2)
    
    with col1:
        csv = df.to_csv(index=False)
        st.download_button(
            label="Download Data as CSV",
            data=csv,
            file_name='cardiovascular_data.csv',
            mime='text/csv'
        )
    
    with col2:
        if 'modeling_results' in st.session_state:
            import json
            model_json = str(st.session_state.modeling_results)
            st.download_button(
                label="Download Model Results",
                data=model_json,
                file_name='model_results.txt',
                mime='text/plain'
            )

# Footer
st.markdown("---")
st.markdown("""
<div style='text-align: center'>
    <p>C Cardiovascular Disease Analysis Dashboard | Built with Streamlit</p>
</div>
""", unsafe_allow_html=True)
