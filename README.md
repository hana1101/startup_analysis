# Startup Investment Analysis

This project analyzes startup funding data from Crunchbase to identify investment trends, evaluate predictive metrics, and support strategic investment decisions for Hemisphere Venture, a Venture Capital firm that recently expanded their market to Asia, especially South-East Asia and East Asian startups.

It explores startup survival prediction, investment regression, and the patterns underlying successful funding rounds.

## Overview

This notebook explores **over 50,000 startups** spanning various sectors and regions from 1840 to 2014. The analysis includes data cleaning, feature engineering, trend visualization, and three core machine learning models:

- **Startup Survival Prediction (CART/Decision Tree)**
- **Round A-to-B Success Prediction (Logistic Regression)**
- **Round B Investment Amount Estimation (Linear Regression)**

## Dataset

- **Main source:** Crunchbase's startup database
- **Size:** 50,000+ startups
- **Fields:** Funding rounds, amounts, dates, location, operational status, sector tags, investor types, etc.

## Installation

Required libraries:
pip install pandas numpy matplotlib seaborn plotly scikit-learn imbalanced-learn shap

## Models

### Three main predictive tasks:

#### Startup Survival Classification (Decision Tree / CART)
- Predict if a startup will survive 1 year after funding.
- Handles class imbalance with SMOTE and balanced weights.

#### Round A-to-B Funding Success (Logistic Regression)
- Predicts which startups passing Round A are likely to secure Round B funding.

#### Round B Funding Regression (Linear Regression)
- Estimates Round B funding amount for financial planning.

**Model metrics:**  
- Accuracy
- Recall (class 0 and class 1)
- Precision
- Confusion matrix
- K-fold cross-validation

## Visualization

- Funding distribution (log-scaled histograms)
- Market group performance and distribution (pie/bar charts)
- Geographical distribution (scatter maps)
- Yearly startup count and funding per group (line plots)
- Investment count heatmaps across continents and markets
- Feature importance from decision tree model

