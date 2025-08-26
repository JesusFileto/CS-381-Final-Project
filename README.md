# CPSC 381 Final Project. Jesus Fileto, Rowan Jen, Danny Assi

# Credit Risk Forecasting and Simulation

This project explores machine learning methods for predicting credit card default and simulating future financial behavior. Using the UCI Default of Credit Card Clients dataset, we built a multi-stage pipeline to classify default risk, engineer features from historical billing and payment data, and forecast repayment trends across several future months. The final system produces individual risk scores and assigns customers to interpretable risk tiers.

## Project Components

- `CPSC 381 - Final Project Code.ipynb`: Full implementation, including:
  - Classification models (Logistic Regression, Decision Tree, Neural Networks)
  - PCA-based dimensionality reduction
  - Feature engineering for repayment, billing, and payment trends
  - Recursive multi-month forecasting using MultiOutputRegressor
  - Risk scoring and tier assignment

## Dataset

We use the UCI Default of Credit Card Clients dataset, which contains 30,000 anonymized financial records with monthly billing, payment, demographic, and default information.

Here is the link to the dataset: https://archive.ics.uci.edu/dataset/350/default+of+credit+card+clients

## Requirements

This project was developed entirely in google colab and used mostly built-in packages. We had to do the following pip installs, which are featured as the first code block of our code.

!pip install ucimlrepo
!pip install skorch