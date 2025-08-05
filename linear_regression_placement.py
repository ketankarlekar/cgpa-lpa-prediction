"""
Simple Linear Regression for Placement Prediction
=================================================
This script demonstrates simple linear regression using a synthetic placement dataset.
The dataset contains CGPA and corresponding LPA (Lakhs Per Annum) salary data.

Author: CampusX ML Tutorial
Date: August 2025
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
import os

# Set random seed for reproducibility
np.random.seed(42)

def generate_placement_dataset(n_samples=200):
    """
    Generate synthetic placement dataset with CGPA and LPA columns.
    
    Parameters:
    n_samples (int): Number of samples to generate (default: 200)
    
    Returns:
    pd.DataFrame: DataFrame with CGPA and LPA columns
    """
    print("=" * 50)
    print("STEP 1: GENERATING SYNTHETIC PLACEMENT DATASET")
    print("=" * 50)
    
    # Generate CGPA values between 5.0 and 10.0
    cgpa = np.random.uniform(5.0, 10.0, n_samples)
    
    # Create linear relationship: LPA = 2.5 * CGPA - 8 + noise
    # This means a student with CGPA 6.0 gets around 7 LPA
    # and a student with CGPA 10.0 gets around 17 LPA
    lpa_base = 2.5 * cgpa - 8
    
    # Add some noise to make it realistic
    noise = np.random.normal(0, 1.5, n_samples)
    lpa = lpa_base + noise
    
    # Ensure LPA is not negative (minimum 2 LPA)
    lpa = np.maximum(lpa, 2.0)
    
    # Create DataFrame
    df = pd.DataFrame({
        'CGPA': np.round(cgpa, 2),
        'LPA': np.round(lpa, 2)
    })
    
    print(f"Generated {n_samples} samples")
    print(f"CGPA range: {df['CGPA'].min():.2f} - {df['CGPA'].max():.2f}")
    print(f"LPA range: {df['LPA'].min():.2f} - {df['LPA'].max():.2f}")
    
    return df

def save_dataset(df, filename='placement.csv'):
    """
    Save the dataset to CSV file.
    
    Parameters:
    df (pd.DataFrame): Dataset to save
    filename (str): Name of the CSV file
    """
    df.to_csv(filename, index=False)
    print(f"Dataset saved as '{filename}'")

def load_and_preview_dataset(filename='placement.csv'):
    """
    Load dataset from CSV and show preview.
    
    Parameters:
    filename (str): Name of the CSV file to load
    
    Returns:
    pd.DataFrame: Loaded dataset
    """
    print("\n" + "=" * 50)
    print("STEP 2: LOADING AND PREVIEWING DATASET")
    print("=" * 50)
    
    df = pd.read_csv(filename)
    
    print(f"Dataset loaded from '{filename}'")
    print(f"Dataset shape: {df.shape}")
    print(f"Columns: {list(df.columns)}")
    
    print("DATASET PREVIEW (First 5 rows):")
    print("-" * 30)
    print(df.head())
    
    print("DATASET STATISTICS:")
    print("-" * 30)
    print(df.describe())
    
    print("EXAMPLE ROWS (3 random samples):")
    print("-" * 30)
    sample_rows = df.sample(3).reset_index(drop=True)
    for i, row in sample_rows.iterrows():
        print(f"Row {i+1}: CGPA = {row['CGPA']}, LPA = {row['LPA']}")
    
    return df

def plot_scatterplot(df):
    """
    Create scatterplot of CGPA vs LPA.
    
    Parameters:
    df (pd.DataFrame): Dataset containing CGPA and LPA columns
    """
    print("\n" + "=" * 50)
    print("STEP 3: CREATING SCATTERPLOT")
    print("=" * 50)
    
    plt.figure(figsize=(10, 6))
    plt.scatter(df['CGPA'], df['LPA'], alpha=0.6, color='blue', s=50)
    plt.xlabel('CGPA', fontsize=12)
    plt.ylabel('LPA (Lakhs Per Annum)', fontsize=12)
    plt.title('Placement Data: CGPA vs LPA', fontsize=14, fontweight='bold')
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    print("Scatterplot created")
    return plt.gcf()

def train_linear_regression(df):
    """
    Train simple linear regression model.
    
    Parameters:
    df (pd.DataFrame): Dataset containing CGPA and LPA columns
    
    Returns:
    tuple: (model, X, y) - trained model and data
    """
    print("\n" + "=" * 50)
    print("STEP 4: TRAINING LINEAR REGRESSION MODEL")
    print("=" * 50)
    
    # Prepare data
    X = df[['CGPA']].values  # Feature (independent variable)
    y = df['LPA'].values     # Target (dependent variable)
    
    # Create and train model
    model = LinearRegression()
    model.fit(X, y)
    
    # Get model parameters
    slope = model.coef_[0]
    intercept = model.intercept_
    
    # Calculate R-squared score
    y_pred = model.predict(X)
    r2 = r2_score(y, y_pred)
    
    print("Model trained successfully!")
    print(f"Model Equation: LPA = {slope:.3f} × CGPA + {intercept:.3f}")
    print(f"Slope (Coefficient): {slope:.3f}")
    print(f"Intercept: {intercept:.3f}")
    print(f"R-squared Score: {r2:.3f}")
    
    return model, X, y

def plot_regression_line(df, model):
    """
    Plot regression line along with scatter plot.
    
    Parameters:
    df (pd.DataFrame): Dataset
    model: Trained linear regression model
    """
    print("\n" + "=" * 50)
    print("STEP 5: PLOTTING REGRESSION LINE")
    print("=" * 50)
    
    plt.figure(figsize=(12, 8))
    
    # Scatter plot
    plt.scatter(df['CGPA'], df['LPA'], alpha=0.6, color='blue', s=50, label='Actual Data')
    
    # Regression line
    X_range = np.linspace(df['CGPA'].min(), df['CGPA'].max(), 100).reshape(-1, 1)
    y_pred_range = model.predict(X_range)
    plt.plot(X_range, y_pred_range, color='red', linewidth=2, label='Regression Line')
    
    # Formatting
    plt.xlabel('CGPA', fontsize=12)
    plt.ylabel('LPA (Lakhs Per Annum)', fontsize=12)
    plt.title('Simple Linear Regression: CGPA vs LPA\nPlacement Prediction Model', 
              fontsize=14, fontweight='bold')
    plt.legend(fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Add equation text
    slope = model.coef_[0]
    intercept = model.intercept_
    equation_text = f'LPA = {slope:.3f} × CGPA + {intercept:.3f}'
    plt.text(0.05, 0.95, equation_text, transform=plt.gca().transAxes, 
             fontsize=11, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    print("Regression line plotted")
    return plt.gcf()

def make_predictions(model, cgpa_values=[6.0, 7.5, 9.0]):
    """
    Make predictions for given CGPA values.
    
    Parameters:
    model: Trained linear regression model
    cgpa_values (list): List of CGPA values to predict
    """
    print("\n" + "=" * 50)
    print("STEP 6: MAKING PREDICTIONS")
    print("=" * 50)
    
    print("SALARY PREDICTIONS:")
    print("-" * 30)
    
    for cgpa in cgpa_values:
        predicted_lpa = model.predict([[cgpa]])[0]
        print(f"CGPA: {cgpa:.1f} -> Predicted LPA: {predicted_lpa:.2f} Lakhs")
    
    print("INTERPRETATION:")
    print("-" * 30)
    slope = model.coef_[0]
    print(f"For every 1 point increase in CGPA, the expected salary increases by {slope:.3f} LPA")

def main():
    """
    Main function to execute the complete linear regression pipeline.
    """
    print("SIMPLE LINEAR REGRESSION FOR PLACEMENT PREDICTION")
    print("=" * 60)
    print("This project demonstrates linear regression on placement data")
    print("Dataset: CGPA vs LPA (Lakhs Per Annum)")
    print("=" * 60)
    
    # Step 1: Generate dataset
    df = generate_placement_dataset(200)
    
    # Step 2: Save dataset
    save_dataset(df, 'placement.csv')
    
    # Step 3: Load and preview dataset
    df_loaded = load_and_preview_dataset('placement.csv')
    
    # Step 4: Create initial scatterplot
    fig1 = plot_scatterplot(df_loaded)
    plt.savefig('scatterplot.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Step 5: Train model
    model, X, y = train_linear_regression(df_loaded)
    
    # Step 6: Plot with regression line
    fig2 = plot_regression_line(df_loaded, model)
    plt.savefig('regression_plot.png', dpi=300, bbox_inches='tight')
    plt.show()
    
    # Step 7: Make predictions
    make_predictions(model, [6.0, 7.5, 9.0])
    
    print("\n" + "=" * 60)
    print("PROJECT COMPLETED SUCCESSFULLY!")
    print("=" * 60)
    print("Files generated:")
    print("• placement.csv - The synthetic dataset")
    print("• scatterplot.png - Initial data visualization")
    print("• regression_plot.png - Final plot with regression line")
    print("Key Results:")
    slope = model.coef_[0]
    intercept = model.intercept_
    print(f"• Model Equation: LPA = {slope:.3f} × CGPA + {intercept:.3f}")
    print(f"• Model Performance: R² = {r2_score(y, model.predict(X)):.3f}")

if __name__ == "__main__":
    main()
