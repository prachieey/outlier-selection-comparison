# Outlier Selection and Comparing Results

## Project Overview
This project is based on the topic **Outlier Selection and Comparing Results**.  
It detects outliers using different techniques and compares machine learning model performance before and after removing outliers.

## Features
- Dataset preview
- Outlier detection using:
  - Z-Score
  - IQR
  - Isolation Forest
  - Local Outlier Factor
- Machine learning models:
  - Random Forest
  - KNN
  - SVM
- Performance comparison using:
  - Accuracy
  - Precision
  - Recall
  - F1 Score
- Graph visualization
- Streamlit web app
- Ready for deployment

## Dataset Used
The project uses the Breast Cancer Wisconsin dataset available in scikit-learn.

## How to Run Locally
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deployment on Streamlit Cloud
1. Upload this folder to GitHub.
2. Go to Streamlit Cloud.
3. Click **New App**.
4. Select your GitHub repository.
5. Set main file path as:
```bash
app.py
```
6. Click **Deploy**.

## Project Conclusion
Outliers can strongly affect machine learning results.  
By removing outliers and comparing results, we can check whether model performance improves or decreases.
