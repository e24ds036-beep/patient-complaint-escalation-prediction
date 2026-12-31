
# Patient Complaint Escalation Prediction
## Final Testing Report

### 1. Project Overview

**Project Title:** Predicting Escalation Risk in Patient Complaints for Proactive Regulatory Mitigation.

**Objective:** To predict whether a patient complaint may escalate into a formal grievance using machine learning, helping healthcare providers identify high-risk complaints and prioritize timely intervention.

### 2. Dataset Information

- Total Records: 110,892
- Total Original Features: 37
- Selected Features: 21
- Target Variable: formal_escalation
- Training Data: 88,713 records
- Testing Data: 22,179 records
- Train-Test Split: 80:20

### 3. Selected Model

**Model:** Balanced Logistic Regression

**Preprocessing:**
- Numerical feature imputation
- Standard Scaling
- Categorical feature imputation
- One-Hot Encoding

### 4. Model Evaluation Results

| Metric | Score |
|---|---:|
| Accuracy | 78.80% |
| Precision | 36.86% |
| Recall | 73.69% |
| F1-Score | 49.14% |
| ROC-AUC | 84.88% |

### 5. Testing Results

| Test Case | Result |
|---|---|
| Complete ML Pipeline Execution | PASSED |
| Saved Model Loading | PASSED |
| High-Risk Prediction | PASSED |
| Low-Risk Prediction | PASSED |
| Medium-Risk Prediction | PASSED |
| Invalid Input Validation | PASSED (Basic Checks) |
| Missing Value Detection | PASSED |
| Incorrect Data Type Detection | PASSED |
| Prediction Consistency | PASSED |
| Complete 21-Feature Validation | PASSED |
| Unexpected Category Handling | PASSED |
| Batch Prediction | PASSED |

### 6. Prediction Testing

**High-Risk Sample**
- Prediction: Escalated
- Risk: 96.04%

**Low-Risk Sample**
- Prediction: Not Escalated
- Risk: 6.85%

**Medium-Risk Sample**
- Prediction: Not Escalated
- Risk: 13.07%

### 7. Prediction Consistency

The same complaint input was tested five times.

- All five predictions were identical.
- Prediction: Not Escalated
- Escalation Risk: 7.64%

**Result:** PASSED

### 8. Batch Prediction Testing

Five complaint records were provided simultaneously.

- All five complaints received individual predictions.
- Individual escalation risk probabilities were generated successfully.

**Result:** PASSED

### 9. Final Testing Conclusion

The machine learning pipeline successfully completed the planned functional testing activities.

The saved model was loaded successfully and generated predictions for individual complaints and multiple complaints. Input validation, missing value detection, unexpected category handling, and prediction consistency were also tested successfully.

The model can support healthcare complaint management teams by identifying complaints that may require additional attention.

Further improvements may include enhanced validation, model performance optimization, and real-time application integration.

**Overall Status: Planned Functional Tests Completed.**
