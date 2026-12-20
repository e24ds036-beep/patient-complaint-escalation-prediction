
# System Architecture

## Project Title
Patient Complaint Escalation Prediction

## Architecture Overview

The application follows a modular machine learning architecture.
Each component is separated into individual modules to improve
maintainability, reusability and scalability.

## 1. Configuration Layer
File: config/config.py

Responsibilities:
- Define project root and dataset path.
- Define target variable.
- Maintain selected features.

## 2. Data Preprocessing Layer
Location: src/preprocessing/

Modules:
- data_loader.py: Loads the healthcare complaint dataset.
- data_splitter.py: Splits data into training and testing sets.
- preprocessor.py: Scales numerical features and encodes categorical features.

## 3. Feature Selection Layer
File: src/features/feature_selection.py

Responsibilities:
- Select the 21 relevant input features.
- Validate required feature availability.

## 4. Model Training Layer
File: src/models/train_models.py

Algorithms:
- Balanced Logistic Regression
- Decision Tree
- Random Forest
- Support Vector Machine
- XGBoost

Responsibilities:
- Train classification models.
- Handle class imbalance.

## 5. Model Evaluation Layer
File: src/evaluation/evaluate.py

Evaluation metrics:
- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

## 6. Model Persistence Layer
File: src/models/save_model.py

Responsibilities:
- Save the selected trained model.
- Save the preprocessing pipeline.
- Save the selected feature list.

Artifact:
artifacts/final_complaint_escalation_model.pkl

## 7. Prediction Layer
File: src/prediction/predict.py

Responsibilities:
- Load the saved model artifact.
- Validate complaint input features.
- Apply preprocessing.
- Predict escalation status and probability.

## 8. Application Orchestration
File: main.py

Responsibilities:
- Coordinate data loading.
- Execute feature selection and preprocessing.
- Train and evaluate models.
- Save the selected final model.

## End-to-End Workflow

Dataset
   |
   v
Data Loading
   |
   v
Feature Selection
   |
   v
Train-Test Split
   |
   v
Preprocessing
   |
   v
Model Training
   |
   v
Model Evaluation
   |
   v
Final Model Selection
   |
   v
Model Saving
   |
   v
Complaint Prediction

## Design Principles

- Modular architecture
- Separation of concerns
- Reusable components
- Centralized configuration
- Maintainable code structure
- Independent model prediction

## Future Improvements

- REST API integration
- Web application interface
- Model monitoring
- Explainable AI
- Production deployment
