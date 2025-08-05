"""
Placement Prediction Streamlit App
==================================
A web application that predicts salary packages (LPA) based on CGPA
using a pre-trained linear regression model.

Author: CampusX ML Tutorial
Date: August 2025
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import joblib
import os
from sklearn.linear_model import LinearRegression

# Configure page
st.set_page_config(
    page_title="Placement Prediction App",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)

@st.cache_data
def load_data():
    """
    Load the placement dataset.
    Uses Streamlit caching for better performance.
    """
    try:
        df = pd.read_csv('placement.csv')
        return df
    except FileNotFoundError:
        st.error("placement.csv not found! Please run the data generation script first.")
        return None

@st.cache_resource
def load_model():
    """
    Load the pre-trained model and model information.
    Uses Streamlit caching for better performance.
    """
    try:
        # Load the trained model
        model = joblib.load('placement_model.joblib')
        
        # Load model information
        model_info = joblib.load('model_info.joblib')
        
        return model, model_info
    except FileNotFoundError:
        st.error("Model files not found! Please run train_model.py first.")
        return None, None

def create_scatter_plot(df, model, model_info):
    """
    Create a scatter plot with regression line.
    
    Args:
        df: DataFrame with CGPA and LPA data
        model: Trained linear regression model
        model_info: Dictionary with model information
    
    Returns:
        matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Scatter plot of actual data
    ax.scatter(df['CGPA'], df['LPA'], alpha=0.6, color='blue', s=50, label='Actual Data')
    
    # Create regression line
    cgpa_range = np.linspace(df['CGPA'].min(), df['CGPA'].max(), 100)
    lpa_pred = model.predict(cgpa_range.reshape(-1, 1))
    ax.plot(cgpa_range, lpa_pred, color='red', linewidth=2, label='Regression Line')
    
    # Formatting
    ax.set_xlabel('CGPA', fontsize=12)
    ax.set_ylabel('LPA (Lakhs Per Annum)', fontsize=12)
    ax.set_title('Placement Data: CGPA vs LPA with Regression Line', fontsize=14, fontweight='bold')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Add equation text
    equation_text = f"LPA = {model_info['slope']:.3f} × CGPA + {model_info['intercept']:.3f}"
    ax.text(0.05, 0.95, equation_text, transform=ax.transAxes, 
            fontsize=11, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    return fig

def validate_cgpa(cgpa):
    """
    Validate CGPA input.
    
    Args:
        cgpa: CGPA value to validate
    
    Returns:
        tuple: (is_valid, error_message)
    """
    if cgpa is None:
        return False, "Please enter a CGPA value."
    
    if cgpa < 0 or cgpa > 10:
        return False, "CGPA must be between 0.0 and 10.0."
    
    if cgpa < 5.0:
        return False, "CGPA below 5.0 is outside the training data range. Predictions may be unreliable."
    
    return True, ""

def main():
    """
    Main Streamlit application.
    """
    # App title and description
    st.title("🎓 Placement Prediction App")
    st.markdown("### Predict Your Salary Package from CGPA")
    st.markdown("""
    This application uses a **Linear Regression** model trained on placement data 
    to predict your expected salary package (LPA - Lakhs Per Annum) based on your CGPA.
    """)
    
    # Load data and model
    df = load_data()
    model, model_info = load_model()
    
    if df is None or model is None or model_info is None:
        st.stop()
    
    # Sidebar with model information
    st.sidebar.header("📊 Model Information")
    st.sidebar.markdown(f"**Training Data:** {model_info['training_samples']} samples")
    st.sidebar.markdown(f"**CGPA Range:** {model_info['cgpa_min']:.2f} - {model_info['cgpa_max']:.2f}")
    st.sidebar.markdown(f"**LPA Range:** {model_info['lpa_min']:.2f} - {model_info['lpa_max']:.2f}")
    st.sidebar.markdown("---")
    st.sidebar.markdown("**Model Equation:**")
    st.sidebar.latex(f"LPA = {model_info['slope']:.3f} \\times CGPA + {model_info['intercept']:.3f}")
    st.sidebar.markdown(f"**Slope:** {model_info['slope']:.3f}")
    st.sidebar.markdown(f"**Intercept:** {model_info['intercept']:.3f}")
    st.sidebar.markdown(f"**R² Score:** {model_info['r2_score']:.3f}")
    st.sidebar.markdown(f"**RMSE:** {model_info['rmse']:.3f}")
    
    # Create two columns for layout
    col1, col2 = st.columns([1, 1])
    
    with col1:
        st.header("🔮 Make Prediction")
        
        # CGPA input
        cgpa_input = st.number_input(
            "Enter your CGPA:",
            min_value=0.0,
            max_value=10.0,
            value=7.5,
            step=0.1,
            format="%.1f",
            help="Enter your CGPA between 0.0 and 10.0"
        )
        
        # Example CGPA values
        st.markdown("**Quick Test Examples:**")
        example_col1, example_col2, example_col3 = st.columns(3)
        
        with example_col1:
            if st.button("CGPA: 6.0"):
                cgpa_input = 6.0
                st.rerun()
        
        with example_col2:
            if st.button("CGPA: 7.5"):
                cgpa_input = 7.5
                st.rerun()
        
        with example_col3:
            if st.button("CGPA: 9.0"):
                cgpa_input = 9.0
                st.rerun()
        
        # Predict button
        predict_button = st.button("🚀 Predict LPA", type="primary")
        
        # Validation and prediction
        is_valid, error_msg = validate_cgpa(cgpa_input)
        
        if predict_button or cgpa_input:
            if is_valid:
                # Make prediction
                predicted_lpa = model.predict([[cgpa_input]])[0]
                
                # Display result
                st.success("✅ Prediction Complete!")
                st.metric(
                    label="Predicted LPA (Lakhs Per Annum)",
                    value=f"{predicted_lpa:.2f} LPA",
                    delta=f"CGPA: {cgpa_input:.1f}"
                )
                
                # Additional insights
                st.info(f"""
                **Interpretation:** 
                - For a CGPA of {cgpa_input:.1f}, the predicted salary is **{predicted_lpa:.2f} LPA**
                - This is based on the linear relationship: LPA = {model_info['slope']:.3f} × CGPA + {model_info['intercept']:.3f}
                - Model accuracy (R²): {model_info['r2_score']:.1%}
                """)
                
                # Show confidence range
                confidence_range = model_info['rmse']
                st.markdown(f"""
                **Confidence Range:** {predicted_lpa - confidence_range:.2f} - {predicted_lpa + confidence_range:.2f} LPA
                *(Based on model RMSE: ±{confidence_range:.2f})*
                """)
                
            else:
                st.error(f"❌ {error_msg}")
    
    with col2:
        st.header("📈 Data Visualization")
        
        # Create and display scatter plot
        fig = create_scatter_plot(df, model, model_info)
        st.pyplot(fig)
        
        # Highlight current prediction on plot if valid
        if cgpa_input and is_valid:
            predicted_lpa = model.predict([[cgpa_input]])[0]
            st.markdown(f"""
            **Your Position:** CGPA {cgpa_input:.1f} → LPA {predicted_lpa:.2f}
            *(Shown as the red line intersection)*
            """)
    
    # Dataset preview section
    st.header("📋 Dataset Preview")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.subheader("Sample Data")
        st.dataframe(df.head(10), use_container_width=True)
    
    with col2:
        st.subheader("Statistics")
        st.dataframe(df.describe(), use_container_width=True)
    
    # Footer
    st.markdown("---")
    st.markdown("""
    **About this App:**
    - Built with Streamlit and scikit-learn
    - Model trained on synthetic placement data
    - Linear regression with {:.1%} accuracy (R² score)
    - Data range: CGPA {:.1f}-{:.1f}, LPA {:.1f}-{:.1f}
    """.format(
        model_info['r2_score'],
        model_info['cgpa_min'],
        model_info['cgpa_max'],
        model_info['lpa_min'],
        model_info['lpa_max']
    ))

if __name__ == "__main__":
    main()
