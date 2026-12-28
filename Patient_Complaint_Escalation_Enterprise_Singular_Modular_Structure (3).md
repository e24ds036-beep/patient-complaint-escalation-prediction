# Patient Complaint Escalation Prediction
## Enterprise-Level Singular Modular Project Structure

**Project purpose:** Predict the likelihood that a patient complaint will be formally escalated, helping authorized healthcare service teams prioritize review and take timely, appropriate action.

**Dataset:** `Healthcare_Service_Assurance.csv`  
**Target column:** `formal_escalation`  
**Dataset profile previously checked:** 110,892 records and 37 columns  
**Target values:** `0` = not escalated; `1` = escalated

> This is one unified project structure. It does not create separate train/test dataset folders or separate model-testing folders. Software quality tests are included because they verify application code and are different from splitting the ML dataset.

---

# 1. Complete Enterprise Project Structure

```text
Patient_Complaint_Escalation_Prediction/
│
├── machine_learning/
│   ├── datasets/
│   │   ├── raw/
│   │   │   └── Healthcare_Service_Assurance.csv
│   │   ├── processed/
│   │   │   └── Healthcare_Service_Assurance_Cleaned.csv
│   │   └── data_dictionary.csv
│   │
│   ├── notebooks/
│   │   ├── 01_dataset_understanding.ipynb
│   │   ├── 02_data_cleaning.ipynb
│   │   ├── 03_exploratory_data_analysis.ipynb
│   │   ├── 04_data_preprocessing.ipynb
│   │   ├── 05_feature_selection.ipynb
│   │   └── 06_model_training_and_evaluation.ipynb
│   │
│   ├── src/
│   │   ├── __init__.py
│   │   ├── config.py
│   │   ├── data_loader.py
│   │   ├── data_validation.py
│   │   ├── data_cleaning.py
│   │   ├── exploratory_analysis.py
│   │   ├── preprocessing.py
│   │   ├── feature_selection.py
│   │   ├── model_training.py
│   │   ├── model_evaluation.py
│   │   ├── model_saving.py
│   │   ├── prediction.py
│   │   └── explainability.py
│   │
│   ├── artifacts/
│   │   ├── final_complaint_escalation_pipeline.pkl
│   │   └── model_metadata.json
│   │
│   ├── metrics/
│   │   ├── model_metrics.csv
│   │   ├── classification_report.txt
│   │   └── evaluation_summary.md
│   │
│   ├── outputs/
│   │   ├── figures/
│   │   └── reports/
│   │
│   └── README.md
│
├── backend/
│   ├── app/
│   │   ├── __init__.py
│   │   ├── main.py
│   │   │
│   │   ├── api/
│   │   │   ├── __init__.py
│   │   │   ├── health.py
│   │   │   ├── complaints.py
│   │   │   ├── predictions.py
│   │   │   └── users.py
│   │   │
│   │   ├── core/
│   │   │   ├── config.py
│   │   │   ├── security.py
│   │   │   ├── authentication.py
│   │   │   ├── authorization.py
│   │   │   ├── model_loader.py
│   │   │   ├── input_validator.py
│   │   │   └── exceptions.py
│   │   │
│   │   ├── schemas/
│   │   │   ├── complaint_schema.py
│   │   │   ├── prediction_schema.py
│   │   │   └── user_schema.py
│   │   │
│   │   ├── services/
│   │   │   ├── complaint_service.py
│   │   │   ├── prediction_service.py
│   │   │   ├── user_service.py
│   │   │   └── audit_service.py
│   │   │
│   │   ├── repositories/
│   │   │   ├── complaint_repository.py
│   │   │   ├── prediction_repository.py
│   │   │   └── user_repository.py
│   │   │
│   │   ├── middleware/
│   │   │   ├── request_logging.py
│   │   │   └── security_headers.py
│   │   │
│   │   └── utils/
│   │       ├── logger.py
│   │       ├── response_handler.py
│   │       └── validators.py
│   │
│   ├── tests/
│   │   ├── test_api.py
│   │   ├── test_services.py
│   │   └── test_security.py
│   │
│   ├── requirements.txt
│   └── README.md
│
├── frontend/
│   ├── index.html
│   ├── pages/
│   │   ├── login.html
│   │   ├── dashboard.html
│   │   ├── complaint_form.html
│   │   ├── prediction_result.html
│   │   └── complaint_history.html
│   │
│   ├── components/
│   │   ├── navigation.html
│   │   ├── complaint_card.html
│   │   ├── risk_indicator.html
│   │   └── notification.html
│   │
│   ├── assets/
│   │   ├── css/
│   │   │   └── style.css
│   │   ├── js/
│   │   │   ├── authentication.js
│   │   │   ├── dashboard.js
│   │   │   ├── complaint_form.js
│   │   │   ├── prediction.js
│   │   │   └── api.js
│   │   └── images/
│   │
│   ├── tests/
│   │   └── interface_checks.md
│   └── README.md
│
├── database/
│   ├── schema.sql
│   ├── tables/
│   │   ├── users.sql
│   │   ├── complaints.sql
│   │   ├── prediction_history.sql
│   │   └── audit_logs.sql
│   ├── migrations/
│   │   └── README.md
│   ├── queries/
│   │   └── complaint_queries.sql
│   ├── indexes.sql
│   └── README.md
│
├── security/
│   ├── access_control_policy.md
│   ├── data_protection_policy.md
│   ├── audit_logging_policy.md
│   └── incident_response_plan.md
│
├── monitoring/
│   ├── application_logging.md
│   ├── model_monitoring.md
│   ├── health_checks.md
│   └── alerting_rules.md
│
├── deployment/
│   ├── Dockerfile
│   ├── docker-compose.yml
│   ├── nginx/
│   │   └── nginx.conf
│   ├── scripts/
│   │   ├── start.sh
│   │   └── health_check.sh
│   └── README.md
│
├── documentation/
│   ├── project_overview.md
│   ├── system_architecture.md
│   ├── dataset_description.md
│   ├── data_dictionary.md
│   ├── data_preprocessing.md
│   ├── feature_selection.md
│   ├── model_development.md
│   ├── model_evaluation.md
│   ├── model_card.md
│   ├── api_documentation.md
│   ├── database_documentation.md
│   ├── security_and_privacy.md
│   ├── monitoring_and_maintenance.md
│   ├── deployment_guide.md
│   └── user_manual.md
│
├── .env.example
├── .gitignore
├── requirements.txt
└── README.md
```

---

# 2. Module Responsibilities

## 2.1 Machine Learning

| Module | Responsibility |
|---|---|
| `datasets/raw/` | Preserves the original healthcare service assurance CSV. |
| `datasets/processed/` | Stores the cleaned and prepared dataset. |
| `data_dictionary.csv` | Documents all dataset columns, data types and meanings. |
| `notebooks/` | Provides the ordered analysis and model-development workflow. |
| `data_loader.py` | Loads data from the configured dataset location. |
| `data_validation.py` | Checks schema, required columns, data types and valid values. |
| `data_cleaning.py` | Handles identified missing, duplicate and inconsistent records. |
| `exploratory_analysis.py` | Generates statistical summaries and visual analysis. |
| `preprocessing.py` | Applies encoding, scaling and transformations required by the selected model. |
| `feature_selection.py` | Selects approved model inputs based on the defined prediction point. |
| `model_training.py` | Trains and compares candidate classification algorithms. |
| `model_evaluation.py` | Evaluates classification performance using appropriate metrics. |
| `model_saving.py` | Saves the selected fitted model and preprocessing pipeline. |
| `prediction.py` | Generates predictions using the saved pipeline. |
| `explainability.py` | Provides feature-contribution explanations where supported by the chosen model. |
| `artifacts/` | Stores the final model pipeline and its metadata. |
| `metrics/` | Stores all model evaluation results in one location. |
| `outputs/` | Stores analysis charts and generated reports. |

**Target:** `formal_escalation`

The target represents whether a complaint was formally escalated (`1`) or not (`0`). The final input-feature list must be explicitly recorded in `feature_selection.md` and `model_metadata.json`. Keep the original CSV column names in the data dictionary.

## 2.2 Backend

| Module | Responsibility |
|---|---|
| `main.py` | Initializes the API application and registers routes and middleware. |
| `api/` | Exposes endpoints for authentication, complaints, predictions and health checks. |
| `core/config.py` | Loads application configuration from environment variables. |
| `security.py` | Provides security-related utilities. |
| `authentication.py` | Verifies user identity. |
| `authorization.py` | Enforces role-based access permissions. |
| `model_loader.py` | Loads the approved model pipeline at application startup. |
| `input_validator.py` | Validates prediction input against the expected schema. |
| `schemas/` | Defines validated API request and response structures. |
| `services/` | Implements complaint, prediction, user and audit business logic. |
| `repositories/` | Encapsulates database operations. |
| `middleware/` | Handles request logging and security headers. |
| `utils/` | Provides common logging, validation and response utilities. |
| `tests/` | Verifies API, service and security behaviour. |

## 2.3 Frontend

| Module | Responsibility |
|---|---|
| `login.html` | Provides the authorized user sign-in interface. |
| `dashboard.html` | Displays complaint summaries and escalation-risk information. |
| `complaint_form.html` | Collects complaint information. |
| `prediction_result.html` | Displays the predicted class, risk score if available, and review guidance. |
| `complaint_history.html` | Displays complaint records available to the signed-in user. |
| `components/` | Contains reusable navigation, complaint, risk and notification elements. |
| `assets/css/` | Contains interface styling. |
| `assets/js/` | Handles user interactions and backend API communication. |
| `tests/` | Records interface verification checks. |

## 2.4 Database

| Module | Responsibility |
|---|---|
| `schema.sql` | Defines the overall database structure. |
| `users.sql` | Stores authorized user and role information. |
| `complaints.sql` | Stores complaint details required by the application. |
| `prediction_history.sql` | Stores prediction outputs, model version and timestamps. |
| `audit_logs.sql` | Stores security-relevant and user activity audit events. |
| `migrations/` | Tracks controlled database schema changes. |
| `queries/` | Contains reusable database queries. |
| `indexes.sql` | Defines indexes for commonly queried fields. |

## 2.5 Security

- Authentication verifies the identity of each user.
- Role-based access control limits actions and records to authorized roles.
- Sensitive values and credentials are stored outside source code.
- Data protection controls cover encryption in transit and at rest where supported by the deployment environment.
- Audit records capture relevant access and modification events without unnecessarily logging sensitive patient information.
- Retention and deletion rules are defined for complaint and prediction records.

## 2.6 Monitoring

- Application logs record operational events and errors.
- Health checks report service availability.
- Model monitoring tracks prediction volume, input-data quality and changes in model performance when outcome labels become available.
- Alerts identify application failures and configured operational thresholds.

## 2.7 Deployment

- `Dockerfile` defines the application image.
- `docker-compose.yml` coordinates application services for environments where Compose is used.
- `nginx/` contains reverse-proxy configuration if Nginx is deployed.
- `scripts/` contains startup and health-check commands.

---

# 3. End-to-End Application Architecture

```text
                 Authorized Healthcare User
                            |
                            v
                       Frontend UI
                            |
                            v
                       Backend API
                            |
                 Authentication / RBAC
                            |
                            v
                     Input Validation
                            |
                            v
                  Prediction Service
                            |
                            v
              Saved ML Preprocessing Pipeline
                            |
                            v
                Complaint Escalation Model
                            |
                            v
                Prediction + Risk Score
                            |
                 Human Review / Action
                            |
                +-----------+-----------+
                |                       |
                v                       v
          Frontend Result          Database
                                        |
                                  Audit Records
                                        |
                                  Monitoring
```

The prediction is a decision-support signal. It must not automatically make clinical, regulatory or patient-care decisions. Authorized staff should review the complaint and determine the appropriate action.

---

# 4. Application Workflow

1. An authorized user signs in.
2. The user enters complaint information through the frontend.
3. The frontend sends the information to the backend API over a secure connection.
4. The backend authenticates the user and checks their permissions.
5. The input validator checks required fields and data formats.
6. The prediction service calls the saved ML pipeline.
7. The model returns the predicted escalation class and a risk score if the model supports a calibrated score.
8. The backend records the prediction, model version and relevant timestamps.
9. The frontend displays the result for human review.
10. Authorized users can view complaint history and relevant audit information.

---

# 5. ML Development and Evaluation

- Keep the original dataset unchanged in `machine_learning/datasets/raw/`.
- Use `formal_escalation` as the target column.
- Document the prediction point and the approved feature list.
- Use the same fitted preprocessing steps during model training and inference.
- Save the preprocessing pipeline together with the selected model.
- Evaluate the model using suitable measures such as precision, recall, F1-score, confusion matrix and ROC-AUC; consider PR-AUC and class-specific recall when appropriate for class imbalance.
- Record the model version, training date, feature list and evaluation results in `model_metadata.json`.
- Keep all model evaluation outputs in the single `machine_learning/metrics/` folder.
- Do not create separate train/test dataset folders or separate testing-model folders. Document the actual validation and evaluation method used in the model documentation.

---

# 6. Integration Responsibilities

1. **Frontend to backend:** Sends validated complaint form data to the API and displays returned results.
2. **Backend to ML:** Calls the saved prediction pipeline through `prediction_service.py`.
3. **Backend to database:** Stores complaint records and prediction history through repository modules.
4. **Backend to security:** Applies authentication, authorization and audit logging.
5. **Application to monitoring:** Emits operational logs and health information.
6. **Deployment:** Runs the application services using the selected deployment configuration.

---

# 7. Implementation Phases

| Phase | Work |
|---|---|
| 1. Dataset preparation | Understand the dataset, document columns and validate data quality. |
| 2. ML development | Clean, analyze, preprocess, select features, train and evaluate models. |
| 3. Model packaging | Save the final model pipeline and metadata. |
| 4. Backend development | Implement API endpoints, validation, authentication and authorization. |
| 5. Database development | Create tables, indexes and schema migration process. |
| 6. Frontend development | Build sign-in, dashboard, complaint form, prediction and history pages. |
| 7. Integration | Connect frontend, backend, ML pipeline and database. |
| 8. Security and monitoring | Configure access controls, audit logging, health checks and monitoring. |
| 9. Deployment | Package and deploy services in the target environment. |
| 10. Documentation | Complete technical, model, security, deployment and user documentation. |

---

# 8. Enterprise Design Principles

1. **Modularity:** Each component has a defined responsibility.
2. **Single source of truth:** The raw dataset is maintained in one location; the deployed backend loads the approved model artifact from a controlled, configured path.
3. **Consistent inference:** Training and prediction use the same saved preprocessing pipeline.
4. **Security by design:** Authentication, authorization, secret management and audit logging are included in the architecture.
5. **Privacy by design:** Patient data is collected, displayed, logged and retained only as required and permitted.
6. **Traceability:** Prediction records identify the model version and prediction timestamp.
7. **Maintainability:** Configuration, business logic, API routes and data access are separated.
8. **Observability:** Logs, health checks and model monitoring support operational oversight.
9. **Human oversight:** Model predictions support staff review rather than replace professional judgement.
10. **Controlled change:** Model and database changes are documented and versioned.

---

# 9. Final Notes

- This is a **singular, enterprise-style modular blueprint** for one integrated application.
- The project contains one ML dataset location and one metrics folder.
- It does not introduce train/test dataset folders or separate testing models.
- The `tests/` folders are for software quality checks, not ML dataset splitting.
- The actual model algorithm, feature list, database technology, authentication provider, hosting platform and monitoring stack should be selected and documented based on implementation requirements.
- The folder structure alone does not certify regulatory compliance or production readiness. Before using real patient data, the implementation must undergo appropriate security, privacy, legal, clinical and operational review.
