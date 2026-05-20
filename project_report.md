# Project Report: Outlier Selection and Comparing Results

## Introduction
Outliers are data points that are very different from the majority of the dataset. They can appear because of measurement errors, incorrect entries, rare cases, or natural variation in data. In machine learning, outliers can affect model training and reduce prediction performance.

This project focuses on selecting outliers using different techniques and comparing model results before and after removing them.

## Objective
The main objective of this project is:
- To detect outliers from a dataset.
- To remove selected outliers.
- To train machine learning models before and after outlier removal.
- To compare performance results.
- To identify whether outlier removal improves the model.

## Dataset
The project uses the Breast Cancer Wisconsin dataset from scikit-learn. It contains numerical medical features and a target column for classification.

## Outlier Detection Methods

### 1. Z-Score Method
Z-Score measures how far a data point is from the mean in terms of standard deviation. If the Z-score is greater than a threshold, the point is considered an outlier.

### 2. IQR Method
IQR means Interquartile Range. It uses Q1 and Q3 to identify data points that are extremely low or extremely high.

### 3. Isolation Forest
Isolation Forest is a machine learning based outlier detection method. It isolates abnormal points faster than normal points.

### 4. Local Outlier Factor
Local Outlier Factor compares the density of each point with its nearby points. If a point has much lower density than its neighbours, it is treated as an outlier.

## Machine Learning Models Used
- Random Forest
- K-Nearest Neighbours
- Support Vector Machine

## Evaluation Metrics
- Accuracy
- Precision
- Recall
- F1 Score

## Result Comparison
The web app compares the selected model performance before and after removing outliers. The result is shown in a table and bar chart.

## Conclusion
Outlier selection is an important preprocessing step in machine learning. In some cases, removing outliers improves the model's performance. In other cases, it may reduce performance if important rare data points are removed. Therefore, comparing results before and after outlier removal is necessary.
