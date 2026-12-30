# Patient Complaint Escalation Prediction

## Enterprise-Level Modular Project Structure

### 1. Project Overview

**Project Title:** Predicting Escalation Risk in Patient Complaints for Proactive Regulatory Mitigation



**Objective:**\
Develop a machine learning application that predicts whether a patient complaint is likely to escalate into a formal grievance. The system helps healthcare service teams identify high-risk complaints and prioritize timely review.



**Dataset:** `Healthcare_Service_Assurance.csv`

- Total records: 110,892
- Total columns: 37
- Target column: `formal_escalation`
- Target values:
  - `0` – Not Escalated
  - `1` – Escalated
- Selected input features: 21
- Selected model: Balanced Logistic Regression

---

### 2. Complete Modular Project Structure
```
Patient_Complaint_Escalation_Prediction/
│
├── config/
│   ├── __init__.py
│   ├── config.py
│   └── model_config.py
│
├── dataset/
│   ├── Healthcare_Service_Assurance.csv
│   └── Healthcare_Service_Assurance_Cleaned.csv
│
├── notebooks/
│   └── exploratory_data_analysis.ipynb
│
├── src/
│   ├── __init__.py
│   │
│   ├── data/
│   │   ├── __init__.py
│   │   ├── data_loader.py
│   │   └── data_cleaning.py
│   │
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   └── data_preprocessing.py
│   │
│   ├── features/
│   │   ├── __init__.py
│   │   └── feature_engineering.py
│   │
│   ├── models/
│   │   ├── __init__.py
│   │   ├── model_training.py
│   │   └── model_pipeline.py
│   │
│   ├── evaluation/
│   │   ├── __init__.py
│   │   └── model_evaluation.py
│   │
│   ├── prediction/
│   │   ├── __init__.py
│   │   ├── model_loader.py
│   │   └── prediction_engine.py
│   │
│   ├── pipeline/
│   │   ├── __init__.py
│   │   └── pipeline_runner.py
│   │
│   └── utils/
│       ├── __init__.py
│       ├── logger.py
│       └── exceptions.py
│
├── artifacts/
│   └── final_complaint_escalation_model.pkl
│
├── outputs/
│   ├── model_evaluation_results.csv
│   ├── confusion_matrix.png
│   └── classification_report.txt
│
├── backend/
│   └── app/
│       ├── __init__.py
│       ├── main.py
│       │
│       ├── api/
│       │   ├── __init__.py
│       │   ├── health.py
│       │   └── predictions.py
│       │
│       ├── schemas/
│       │   ├── __init__.py
│       │   └── prediction_schema.py
│       │
│       ├── services/
│       │   ├── __init__.py
│       │   └── prediction_service.py
│       │
│       └── core/
│           ├── __init__.py
│           └── settings.py
│
├── frontend/
│   ├── index.html
│   ├── pages/
│   │   └── prediction.html
│   ├── css/
│   │   └── style.css
│   └── js/
│       └── prediction.js
│
├── tests/
│   ├── test_data_cleaning.py
│   ├── test_preprocessing.py
│   ├── test_model_pipeline.py
│   ├── test_prediction.py
│   └── test_api.py
│
├── documentation/
│   └── ARCHITECTURE.md
│
├── main.py
├── pipeline.py
├── requirements.txt
├── .gitignore
└── README.md
```

---

### 3. Module Responsibilities

| Module                                | Responsibility                                                                                 |
| ------------------------------------- | ---------------------------------------------------------------------------------------------- |
| `config/`                             | Stores dataset paths, target column, selected features and model settings.                     |
| `dataset/`                            | Stores the original and cleaned healthcare complaint datasets.                                 |
| `notebooks/`                          | Contains exploratory data analysis, visualizations and experimentation.                        |
| `data/data_loader.py`                 | Loads the complaint dataset and validates file availability.                                   |
| `data/data_cleaning.py`               | Removes duplicates, validates complaint IDs, handles dates and target values.                  |
| `preprocessing/data_preprocessing.py` | Performs stratified train-test splitting, numerical scaling and categorical encoding.          |
| `features/feature_engineering.py`     | Selects and validates the 21 features required for model training.                             |
| `models/model_training.py`            | Trains the selected balanced Logistic Regression model.                                        |
| `models/model_pipeline.py`            | Combines preprocessing and model training into a reusable ML pipeline.                         |
| `evaluation/model_evaluation.py`      | Calculates accuracy, precision, recall, F1-score, ROC-AUC and confusion matrix.                |
| `prediction/model_loader.py`          | Loads the saved model artifact for application use.                                            |
| `prediction/prediction_engine.py`     | Generates escalation predictions and probability scores.                                       |
| `pipeline/pipeline_runner.py`         | Coordinates the complete machine learning workflow.                                            |
| `utils/`                              | Provides shared logging and exception-handling utilities.                                      |
| `artifacts/`                          | Stores the trained model and preprocessing pipeline.                                           |
| `outputs/`                            | Stores evaluation metrics and visualization results.                                           |
| `backend/app/`                        | Provides the FastAPI application and connects the ML prediction module to the frontend.        |
| `frontend/`                           | Provides the user interface for entering complaint information and viewing prediction results. |
| `tests/`                              | Contains automated tests for data processing, model prediction and API functionality.          |
| `documentation/`                      | Contains project architecture and technical documentation.                                     |

---

### 4. End-to-End Application Architecture
```
                  USER
                    |
                    v
             FRONTEND INTERFACE
              (HTML, CSS, JS)
                    |
                    v
              FASTAPI BACKEND
                    |
                    v
             API REQUEST VALIDATION
                    |
                    v
             PREDICTION SERVICE
                    |
                    v
              MODEL LOADER
                    |
                    v
             SAVED ML PIPELINE
                    |
                    v
          ESCALATION PREDICTION
                    |
                    v
             PREDICTION RESULT
                    |
                    v
              FRONTEND DISPLAY
```

The machine learning training workflow and the prediction application are separate but connected through the saved model artifact.

---

### 5. Machine Learning Workflow
```
Healthcare Complaint Dataset
             |
             v
         Data Loading
             |
             v
         Data Cleaning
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
      Selected Model
             |
             v
       Model Saving
             |
             v
       Model Artifact
```

**Training and evaluation details:**

- Dataset: 110,892 records.
- Selected features: 21.
- Training data: 80%.
- Testing data: 20%.
- Split strategy: Stratified sampling.
- Numerical preprocessing: Median imputation and StandardScaler.
- Categorical preprocessing: Most-frequent imputation and OneHotEncoder.
- Class imbalance handling: Balanced class weights.
- Selected model: Balanced Logistic Regression.

**Evaluation metrics:**

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix
- Classification Report

The selected model is saved as a reusable artifact containing the fitted preprocessing and prediction pipeline.

---

### 6. FastAPI Backend Workflow

The backend connects the trained machine learning model with the frontend.

| Backend Component                | Responsibility                                                           |
| -------------------------------- | ------------------------------------------------------------------------ |
| `main.py`                        | Initializes the FastAPI application and registers API routes.            |
| `api/health.py`                  | Provides an endpoint to check application availability.                  |
| `api/predictions.py`             | Accepts complaint prediction requests.                                   |
| `schemas/prediction_schema.py`   | Validates incoming complaint information and defines response structure. |
| `services/prediction_service.py` | Coordinates model loading and prediction generation.                     |
| `core/settings.py`               | Manages application configuration and model artifact paths.              |

**Required API endpoints:**

| Method | Endpoint   | Purpose                                                         |
| ------ | ---------- | --------------------------------------------------------------- |
| GET    | `/health`  | Checks whether the backend is running.                          |
| POST   | `/predict` | Accepts complaint details and returns an escalation prediction. |

**Prediction response should include:**

- Predicted class: Escalated / Not Escalated
- Escalation probability
- Risk classification based on the configured threshold

---

### 7. Frontend Workflow

The frontend provides a simple interface for healthcare complaint teams.

| Frontend Component      | Responsibility                                                                        |
| ----------------------- | ------------------------------------------------------------------------------------- |
| `index.html`            | Main application page.                                                                |
| `pages/prediction.html` | Complaint information entry form.                                                     |
| `css/style.css`         | Application layout and styling.                                                       |
| `js/prediction.js`      | Sends complaint details to the FastAPI prediction endpoint and displays the response. |

**Application features:**

1. Enter patient complaint-related information.
2. Submit complaint details for prediction.
3. Connect to the FastAPI backend.
4. Display escalation prediction.
5. Display escalation probability.
6. Show the result in a clear format.

---

### 8. Application Execution Workflow

**Model training and saving:**
```
main.py
   |
   v
pipeline.py
   |
   v
pipeline_runner.py
   |
   v
Data Loading and Cleaning
   |
   v
Preprocessing and Feature Selection
   |
   v
Model Training and Evaluation
   |
   v
Save Trained Model
   |
   v
artifacts/final_complaint_escalation_model.pkl
```

**Application prediction:**
```
FastAPI Application
       |
       v
Load Saved Model
       |
       v
Receive Complaint Details
       |
       v
Validate Input
       |
       v
Generate Prediction
       |
       v
Return Prediction Response
       |
       v
Display Result in Frontend
```

---

### 9. Testing and Deployment

**Testing**



The `tests/` directory contains software tests for:

- Dataset loading and validation.
- Data cleaning and preprocessing.
- Feature selection.
- Model pipeline execution.
- Saved model loading.
- Prediction generation.
- FastAPI endpoints.

**Deployment**



The application can be run locally during development.

- Machine learning pipeline: Python.
- Backend: FastAPI.
- API server: Uvicorn.
- Frontend: HTML, CSS and JavaScript.
- Model storage: Joblib artifact.
- Version control: Git and GitHub.

A database is not required for the current prediction workflow. It can be introduced later if prediction history or complaint records need to be stored.

---

### Final Architecture Principle

The project follows a modular architecture in which data processing, feature preparation, model training, evaluation, prediction, backend API and frontend presentation are maintained separately.



Each module has a clearly defined responsibility and communicates with the required modules through reusable functions and interfaces.



The trained model provides an escalation-risk prediction to support complaint review prioritization. It is a decision-support tool and does not independently determine whether a complaint is a formal regulatory grievance.
