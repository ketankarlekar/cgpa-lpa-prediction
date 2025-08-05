# Simple Linear Regression - Placement Prediction

This project demonstrates simple linear regression using a synthetic placement dataset that shows the relationship between CGPA and salary packages (LPA - Lakhs Per Annum).

## Project Overview

The project creates a realistic placement scenario where:
- **Input (X)**: CGPA values ranging from 5.0 to 10.0
- **Output (Y)**: Corresponding salary packages in Lakhs Per Annum
- **Relationship**: Linear relationship with realistic noise

## Files in this Project

- `linear_regression_placement.py` - Main Python script with complete implementation
- `placement.csv` - Generated synthetic dataset (200 rows)
- `requirements.txt` - Required Python packages
- `README.md` - This documentation file

## Features

### 1. Dataset Generation
- Creates 200 synthetic data points
- CGPA values between 5.0 and 10.0
- LPA values with linear relationship plus realistic noise
- Saves data as CSV file

### 2. Data Analysis
- Loads and previews the dataset
- Shows statistical summary
- Displays sample rows

### 3. Visualization
- Scatterplot of CGPA vs LPA
- Regression line overlay
- Professional plots with labels and legends

### 4. Machine Learning
- Trains simple linear regression model using scikit-learn
- Calculates and displays model coefficients
- Shows R-squared score for model performance

### 5. Predictions
- Makes predictions for example CGPA values (6.0, 7.5, 9.0)
- Provides interpretation of results

## Installation

1. Install required packages:
```bash
pip install -r requirements.txt
```

## Usage

### Option 1: Run the Complete Analysis
Run the main script:
```bash
python linear_regression_placement.py
```

### Option 2: Run the Interactive Streamlit Web App

#### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

#### Step 2: Train and Save the Model
```bash
python train_model.py
```

#### Step 3: Launch the Streamlit App
```bash
streamlit run streamlit_app.py
```

#### Step 4: Access the App
Open your web browser and go to:
- **Local URL:** http://localhost:8501
- The app will automatically open in your default browser

#### Alternative: Run with Custom Port
```bash
streamlit run streamlit_app.py --server.port 8502
```

### Streamlit App Features

- **Interactive CGPA Input:** Enter any CGPA value between 5.0-10.0
- **Real-time Predictions:** Get instant LPA predictions
- **Model Transparency:** View model equation, slope, intercept, and R² score
- **Data Visualization:** Interactive scatter plot with regression line
- **Quick Examples:** Test with pre-set CGPA values (6.0, 7.5, 9.0)
- **Input Validation:** Error handling for invalid inputs
- **Confidence Range:** Shows prediction uncertainty
- **Dataset Preview:** Browse the training data

### Troubleshooting

**If Streamlit is not installed:**
```bash
pip install streamlit
```

**If model files are missing:**
```bash
python train_model.py
```

**If placement.csv is missing:**
```bash
python linear_regression_placement.py
```

**To stop the Streamlit app:**
Press `Ctrl + C` in the terminal where the app is running

## Expected Output

The script will:
1. Generate and save `placement.csv`
2. Display dataset statistics and sample rows
3. Show scatterplot visualization
4. Train linear regression model
5. Display model coefficients and equation
6. Show final plot with regression line
7. Make predictions for sample CGPA values
8. Save visualization plots as PNG files

## Sample Results

**Model Equation**: LPA = 2.5 × CGPA - 8.0 (approximately)

**Sample Predictions**:
- CGPA 6.0 → ~7 LPA
- CGPA 7.5 → ~10.75 LPA  
- CGPA 9.0 → ~14.5 LPA

## Learning Objectives

This project demonstrates:
- Synthetic data generation
- Data loading and preprocessing with pandas
- Data visualization with matplotlib
- Simple linear regression with scikit-learn
- Model evaluation and interpretation
- Making predictions with trained models

## Author

**Ketan** - CampusX ML Tutorial - August 2025
