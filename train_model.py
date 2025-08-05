"""
Model Training Script for Placement Prediction
==============================================
This script trains a linear regression model on the placement dataset
and saves it for use in the Streamlit application.

Author: CampusX ML Tutorial
Date: August 2025
"""

import pandas as pd
import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error
import joblib
import os

def train_and_save_model():
    """
    Train linear regression model on placement data and save it.
    """
    print("=" * 50)
    print("TRAINING AND SAVING PLACEMENT PREDICTION MODEL")
    print("=" * 50)
    
    # Check if placement.csv exists
    if not os.path.exists('placement.csv'):
        print("Error: placement.csv not found!")
        print("Please run linear_regression_placement.py first to generate the dataset.")
        return None
    
    # Load the dataset
    print("Loading placement dataset...")
    df = pd.read_csv('placement.csv')
    print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    
    # Prepare features and target
    X = df[['CGPA']].values  # Feature matrix
    y = df['LPA'].values     # Target vector
    
    print(f"Features (X): CGPA values from {X.min():.2f} to {X.max():.2f}")
    print(f"Target (y): LPA values from {y.min():.2f} to {y.max():.2f}")
    
    # Create and train the model
    print("\nTraining Linear Regression model...")
    model = LinearRegression()
    model.fit(X, y)
    
    # Get model parameters
    slope = model.coef_[0]
    intercept = model.intercept_
    
    # Calculate performance metrics
    y_pred = model.predict(X)
    r2 = r2_score(y, y_pred)
    rmse = np.sqrt(mean_squared_error(y, y_pred))
    
    print(f"\nModel Training Complete!")
    print(f"Model Equation: LPA = {slope:.3f} * CGPA + {intercept:.3f}")
    print(f"R-squared Score: {r2:.3f}")
    print(f"RMSE: {rmse:.3f}")
    
    # Save the model
    model_filename = 'placement_model.joblib'
    joblib.dump(model, model_filename)
    print(f"\nModel saved as: {model_filename}")
    
    # Save model metadata for the Streamlit app
    model_info = {
        'slope': slope,
        'intercept': intercept,
        'r2_score': r2,
        'rmse': rmse,
        'training_samples': len(X),
        'cgpa_min': float(X.min()),
        'cgpa_max': float(X.max()),
        'lpa_min': float(y.min()),
        'lpa_max': float(y.max())
    }
    
    # Save model info as joblib for easy loading
    joblib.dump(model_info, 'model_info.joblib')
    print(f"Model information saved as: model_info.joblib")
    
    return model, model_info

if __name__ == "__main__":
    model, info = train_and_save_model()
    if model is not None:
        print("\n" + "=" * 50)
        print("MODEL READY FOR STREAMLIT APP!")
        print("=" * 50)
        print("You can now run the Streamlit app with:")
        print("streamlit run streamlit_app.py")
