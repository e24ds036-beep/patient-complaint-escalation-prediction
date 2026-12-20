
# Patient Complaint Escalation Prediction

## Project Overview
This project uses Machine Learning to predict whether a patient complaint may escalate into a formal grievance. It supports proactive complaint management in healthcare organizations.

## Problem Statement
Healthcare providers face reputational and regulatory risks when patient complaints escalate beyond initial resolution. This project predicts formal escalation using complaint-related features.

## Objectives
- Identify complaints with a higher risk of formal escalation.
- Apply machine learning classification algorithms.
- Handle class imbalance.
- Evaluate model performance.
- Develop a modular and reusable prediction application.

## Dataset
- Dataset: Healthcare Service Assurance
- Records: 110,892
- Original features: 37
- Selected features: 21
- Target: formal_escalation
- 0: Not Escalated
- 1: Escalated

## Machine Learning Algorithms
1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Support Vector Machine (SVM)
5. XGBoost

## Data Splitting
- Training: 80%
- Testing: 20%
- Stratified splitting

## Model Evaluation

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 78.80% | 36.86% | 73.69% | 49.14% | 84.88% |
| Decision Tree | 81.81% | 36.23% | 40.64% | 38.31% | 64.55% |
| Random Forest | 88.32% | 67.15% | 31.30% | 42.70% | 84.11% |
| SVM | 79.30% | 37.45% | 72.98% | 49.50% | 84.82% |
| XGBoost | 79.91% | 38.06% | 70.91% | 49.53% | 83.70% |

## Final Model
Balanced Logistic Regression was selected based on its highest recall (73.69%) and ROC-AUC (84.88%).

## Technology Stack
- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Matplotlib
- Seaborn
- Joblib
- Jupyter Notebook

## Application Workflow
1. Data loading
2. Feature selection
3. Train-test splitting
4. Data preprocessing
5. Model training
6. Model evaluation
7. Final model saving
8. Complaint escalation prediction

## Installation

Install dependencies:

    pip install -r requirements.txt

## Run Training Pipeline

    python -c "from main import run_training_pipeline; run_training_pipeline()"

## Prediction
The prediction module loads the saved model and returns:
- Predicted escalation status
- Escalation probability

## Future Enhancements
- Web-based prediction interface
- Real-time complaint assessment
- Explainable AI integration
- Model monitoring

## Disclaimer
This project is developed for academic purposes. Predictions support complaint-risk assessment and do not replace human review or regulatory decisions.
