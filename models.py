"""
models.py - Machine Learning functions for credit card default prediction

This module contains functions for:
- Loading and preprocessing credit card data
- Building feature matrices and target variables
- Training regression and classification models
- Evaluating model performance
"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    mean_absolute_error,
    r2_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)


def load_credit_data(filepath):
    """
    Load credit card dataset from CSV file.
    
    Parameters:
    -----------
    filepath : str
        Path to the CSV file
        
    Returns:
    --------
    pd.DataFrame
        Loaded dataset
    """
    df = pd.read_csv(filepath)
    print(f"Dataset loaded: {df.shape[0]} rows, {df.shape[1]} columns")
    return df


def build_targets_and_features(df):
    """
    Build feature matrix X and target variables for regression and classification.
    
    Parameters:
    -----------
    df : pd.DataFrame
        Input dataframe with credit card data
        
    Returns:
    --------
    tuple
        (X, y_reg, y_clf) where:
        - X: feature matrix
        - y_reg: regression target (PAY_AMT1 - amount paid in most recent month)
        - y_clf: classification target (default.payment.next.month)
    """
    # Define feature columns
    feature_cols = [
        'LIMIT_BAL', 'SEX', 'EDUCATION', 'MARRIAGE', 'AGE',
        'PAY_0', 'PAY_2', 'PAY_3', 'PAY_4', 'PAY_5', 'PAY_6',
        'BILL_AMT1', 'BILL_AMT2', 'BILL_AMT3', 'BILL_AMT4', 'BILL_AMT5', 'BILL_AMT6',
        'PAY_AMT2', 'PAY_AMT3', 'PAY_AMT4', 'PAY_AMT5', 'PAY_AMT6'
    ]
    
    # Regression target: PAY_AMT1 (amount paid in most recent month)
    regression_target = 'PAY_AMT1'
    
    # Classification target: default.payment.next.month
    classification_target = 'default.payment.next.month'
    
    # Create a copy and select relevant columns
    required_cols = feature_cols + [regression_target, classification_target]
    df_clean = df[required_cols].copy()
    
    # Drop rows with missing values
    df_clean = df_clean.dropna()
    
    # Build feature matrix and targets
    X = df_clean[feature_cols]
    y_reg = df_clean[regression_target]
    y_clf = df_clean[classification_target]
    
    print(f"Features shape: {X.shape}")
    print(f"Regression target shape: {y_reg.shape}")
    print(f"Classification target shape: {y_clf.shape}")
    print(f"Class distribution: {y_clf.value_counts().to_dict()}")
    
    return X, y_reg, y_clf


def split_and_scale(X, y_reg, y_clf, test_size=0.2, random_state=42):
    """
    Split data into train/test sets and standardize features.
    
    Parameters:
    -----------
    X : pd.DataFrame
        Feature matrix
    y_reg : pd.Series
        Regression target
    y_clf : pd.Series
        Classification target
    test_size : float
        Proportion of data for testing (default: 0.2)
    random_state : int
        Random seed for reproducibility (default: 42)
        
    Returns:
    --------
    dict
        Dictionary containing train/test splits and scaler
    """
    # Split for regression
    X_train_reg, X_test_reg, y_reg_train, y_reg_test = train_test_split(
        X, y_reg, test_size=test_size, random_state=random_state
    )
    
    # Split for classification (same split)
    X_train_clf, X_test_clf, y_clf_train, y_clf_test = train_test_split(
        X, y_clf, test_size=test_size, random_state=random_state
    )
    
    # Fit scaler on training data only
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train_reg)
    X_test_scaled = scaler.transform(X_test_reg)
    
    print(f"Training set size: {X_train_scaled.shape[0]}")
    print(f"Test set size: {X_test_scaled.shape[0]}")
    
    return {
        'X_train': X_train_scaled,
        'X_test': X_test_scaled,
        'y_reg_train': y_reg_train,
        'y_reg_test': y_reg_test,
        'y_clf_train': y_clf_train,
        'y_clf_test': y_clf_test,
        'scaler': scaler
    }


def train_regression_model(X_train, y_train):
    """
    Train a linear regression model.
    
    Parameters:
    -----------
    X_train : np.ndarray
        Training features
    y_train : pd.Series
        Training target
        
    Returns:
    --------
    LinearRegression
        Trained model
    """
    model = LinearRegression()
    model.fit(X_train, y_train)
    print("Linear Regression model trained successfully")
    return model


def evaluate_regression_model(model, X_test, y_test):
    """
    Evaluate regression model performance.
    
    Parameters:
    -----------
    model : LinearRegression
        Trained regression model
    X_test : np.ndarray
        Test features
    y_test : pd.Series
        Test target
        
    Returns:
    --------
    dict
        Dictionary containing evaluation metrics and predictions
    """
    y_pred = model.predict(X_test)
    
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print("\n=== Regression Model Evaluation ===")
    print(f"Mean Absolute Error (MAE): ${mae:.2f}")
    print(f"R² Score: {r2:.4f}")
    
    return {
        'mae': mae,
        'r2': r2,
        'predictions': y_pred,
        'actuals': y_test
    }


def train_classification_model(X_train, y_train):
    """
    Train a logistic regression classifier.
    
    Parameters:
    -----------
    X_train : np.ndarray
        Training features
    y_train : pd.Series
        Training target
        
    Returns:
    --------
    LogisticRegression
        Trained classifier
    """
    model = LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced')
    model.fit(X_train, y_train)
    print("Logistic Regression classifier trained successfully")
    return model


def evaluate_classification_model(model, X_test, y_test):
    """
    Evaluate classification model performance.
    
    Parameters:
    -----------
    model : LogisticRegression
        Trained classification model
    X_test : np.ndarray
        Test features
    y_test : pd.Series
        Test target
        
    Returns:
    --------
    dict
        Dictionary containing evaluation metrics and predictions
    """
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred)
    recall = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    conf_matrix = confusion_matrix(y_test, y_pred)
    
    print("\n=== Classification Model Evaluation ===")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1-Score: {f1:.4f}")
    print("\nConfusion Matrix:")
    print(conf_matrix)
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred))
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1': f1,
        'confusion_matrix': conf_matrix,
        'predictions': y_pred,
        'probabilities': y_proba,
        'actuals': y_test
    }
