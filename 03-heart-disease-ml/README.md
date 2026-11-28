# Performance Measurement in the Diagnosis of Heart Disease Using Fisher Score

Nusrat Enam, Jannatul Maowa, Amreen Khan, Md Mahiuddin · International Islamic University Chittagong (unpublished)

📄 [Paper (PDF)](paper/Heart_Disease_Fisher_Score.pdf)

## Overview
This study uses supervised machine learning to detect heart disease early. It combines two datasets, compares feature-selection methods, and benchmarks several classifiers.

- **Datasets:** UCI Heart Disease and Framingham Heart Study, combined
- **Missing values:** MICE imputation, simple imputer, median imputation
- **Feature selection:** Fisher Score (2 configurations) and Chi-square (3 configurations), giving five models
- **Classifiers:** Gradient Boosting, Logistic Regression, SVM, K-Nearest Neighbours, XGBoost, AdaBoost, Naive Bayes
- **Evaluation:** accuracy, cross-validation, ROC/AUC

## Tools
Python, scikit-learn, XGBoost, pandas
