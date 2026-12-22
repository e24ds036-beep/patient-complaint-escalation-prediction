# Patient Complaint Escalation Prediction

## 1. Project Overview
This project uses Machine Learning to predict whether a patient complaint may escalate into a formal grievance. It supports proactive complaint management in healthcare organizations.

## 2. Problem Statement
Healthcare providers face reputational and regulatory risks when patient complaints escalate beyond initial resolution. This project predicts formal escalation using complaint-related features.

## 3. Objectives
- Identify complaints with a higher risk of formal escalation.
- Apply multiple machine learning classification algorithms.
- Handle class imbalance.
- Evaluate model performance.
- Develop a modular and reusable ML pipeline.

## 4. Dataset
- Dataset: Healthcare Service Assurance
- Records: 110,892
- Original features: 37
- Selected features: 21
- Target: formal_escalation
- 0: Not Escalated
- 1: Escalated

## 5. Machine Learning Algorithms
1. Logistic Regression
2. Decision Tree
3. Random Forest
4. Support Vector Machine (SVM)
5. XGBoost

## 6. Data Splitting
- Training: 80%
- Testing: 20%
- Stratified splitting

## 7. Model Evaluation

| Model | Accuracy | Precision | Recall | F1-score | ROC-AUC |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 78.80% | 36.86% | 73.69% | 49.14% | 84.88% |
| Decision Tree | 81.81% | 36.23% | 40.64% | 38.31% | 64.55% |
| Random Forest | 88.32% | 67.15% | 31.30% | 42.70% | 84.11% |
| SVM | 79.30% | 37.45% | 72.98% | 49.50% | 84.82% |
| XGBoost | 79.91% | 38.06% | 70.91% | 49.53% | 83.70% |

## 8. Final Model
Balanced Logistic Regression was selected based on its highest recall (73.69%) and ROC-AUC (84.88%).

## 9. Enterprise ML Architecture
- Config: Centralized configuration.
- Preprocessing: Data loading, splitting, and transformation.
- Features: Feature selection.
- Models: Training, saving, and loading.
- Evaluation: Model performance measurement.
- Prediction: Complaint escalation prediction.
- Utils: Input data validation.
- Logging: Application activity and error logging.
- Exceptions: Custom exception handling.
- Artifacts: Saved model and metadata.
- Outputs: Evaluation reports and logs.

## 10. Technology Stack
- Python
- Pandas
- NumPy
- Scikit-learn
- XGBoost
- Matplotlib
- Seaborn
- Joblib
- Jupyter Notebook

## 11. Enterprise Features
- Modular code organization
- Centralized configuration
- Reusable preprocessing and prediction components
- Input data validation
- Custom exception handling
- Application logging
- Model artifact management
- Evaluation report generation

## 12. Application Workflow
1. Data loading
2. Feature selection
3. Data validation
4. Train-test splitting
5. Data preprocessing
6. Model training
7. Model evaluation
8. Final model selection
9. Model saving
10. Model loading and prediction

## 13. Installation

Install dependencies:

    pip install -r requirements.txt

## 14. Run Training Pipeline

    python -c "from main import run_training_pipeline; run_training_pipeline()"

## 15. Prediction
The prediction module loads the saved model and returns:
- Predicted escalation status
- Escalation probability

## 16. Future Enhancements
- Web-based prediction interface
- Real-time complaint assessment
- Explainable AI integration
- Model monitoring
- Prediction history management

## 17. Disclaimer
This project is developed for academic purposes. Predictions support complaint-risk assessment and do not replace human review or regulatory decisions.
