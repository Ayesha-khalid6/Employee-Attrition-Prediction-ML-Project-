# Employee Attrition Prediction | End-to-End Machine Learning

## Project Overview

Employee attrition is a significant challenge for organizations because employee turnover can affect productivity, recruitment costs, team stability, and organizational performance.

This project explores how Machine Learning can be used to identify patterns associated with employee attrition and predict whether an employee is likely to leave an organization.

Using the IBM HR Analytics Employee Attrition dataset, I developed and evaluated multiple classification models through a complete Machine Learning workflow. The project focuses not only on model training but also on preprocessing, feature engineering, feature selection, class imbalance, model evaluation, hyperparameter tuning, and classification threshold optimization.

The primary objective was to understand how different ML techniques and decisions influence model performance, particularly when identifying the minority class, employees who leave.

---

## Objectives

- Explore and understand employee-related data through Exploratory Data Analysis (EDA).
- Prepare the dataset for Machine Learning.
- Engineer meaningful features to explore additional relationships.
- Compare multiple classification algorithms.
- Investigate the effect of feature selection on different models.
- Address class imbalance and its impact on prediction performance.
- Tune model hyperparameters using cross-validation.
- Explore classification thresholds to balance Precision and Recall.
- Evaluate the final model using multiple performance metrics.

---

## Dataset

**Dataset:** IBM HR Analytics Employee Attrition

- Total records: 1,470 employees
- Original features: 35
- Target variable: `Attrition`
- Classification type: Binary Classification

The target variable represents whether an employee left the organization:

- `Yes`: Employee left the organization
- `No`: Employee stayed with the organization

The dataset includes employee-related information such as age, job role, salary, work experience, job satisfaction, overtime, work-life balance, and other organizational attributes.

---

## Tools and Technologies

- Python
- Jupyter Notebook
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

---

## Project Workflow

### 1. Data Understanding and Quality Checks

Before model development, I examined the dataset structure and data quality.

The initial checks included:

- Dataset dimensions and data types
- Missing values
- Duplicate records
- Constant and irrelevant columns
- Identifier columns
- Categorical feature cardinality
- Target class distribution

Columns such as `EmployeeCount`, `StandardHours`, and `Over18` were examined as constant or redundant features, while `EmployeeNumber` was identified as an employee identifier rather than a meaningful predictive feature.

These checks helped determine which features required preprocessing or removal.

### 2. Exploratory Data Analysis (EDA)

EDA was performed to understand employee characteristics and their relationships with attrition.

The analysis included:

- Univariate analysis to examine feature distributions.
- Bivariate analysis to explore relationships between features and attrition.
- Correlation analysis to investigate relationships among numerical features.
- Attrition rate comparisons across different employee groups.

Rather than relying only on raw counts, attrition rates were also examined to account for differences in group sizes.

This helped identify patterns that could be relevant to employee turnover.

### 3. Feature Engineering

Additional features were created to explore meaningful relationships within the existing employee data.

Examples included:

- `CompanyTenureRatio`
- `ManagerTenureRatio`
- `PromotionWaitRatio`

These features were designed to represent relationships involving company tenure, manager tenure, and promotion-related timelines.

Feature engineering was used as an experiment to explore whether derived relationships could provide additional predictive information.

### 4. Data Preprocessing

The data was prepared for model training through the following steps:

- Removal of irrelevant and redundant columns.
- Encoding the target variable.
- One-Hot Encoding of categorical features.
- Feature scaling where required.

`StandardScaler` was used for scale-sensitive models.

To avoid data leakage, the scaler was fitted on the training data rather than the entire dataset.

### 5. Train-Test Split

The dataset was divided into training and testing subsets using an 80:20 split.

Stratified splitting was used to preserve the class distribution of the target variable across both subsets.

The training data was used for model development and experimentation, while the test data was reserved for model evaluation.

### 6. Baseline Model Comparison

Five classification algorithms were implemented:

- Logistic Regression
- K-Nearest Neighbors (KNN)
- Support Vector Machine (SVM)
- Decision Tree
- Random Forest

Each model was evaluated using the available feature set and selected features to investigate the impact of feature selection.

The following metrics were used:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC

The comparison helped identify differences in model behavior, particularly in detecting employees belonging to the minority Attrition class.

### 7. Feature Selection

Feature selection was explored to investigate whether reducing the number of input features could improve model performance.

SelectKBest with the ANOVA F-test was used as a feature selection approach to evaluate the relevance of features for the classification task.

Model performance was compared before and after feature selection.

The experiments demonstrated that feature selection did not affect all models in the same way. Performance improved for some models while decreasing for others.

This highlighted that feature selection is not universally beneficial and depends on the model and dataset.

### 8. Handling Class Imbalance

The target variable was imbalanced, with employees who left the organization representing the minority class.

This imbalance affected how models classified employees and contributed to relatively low recall for Attrition in some baseline models.

To investigate this issue, class weighting was applied using:

`class_weight='balanced'`

This approach adjusts the importance assigned to classes during training so that the minority class receives greater consideration.

The experiment showed an improvement in Attrition recall, although it also introduced a trade-off with Precision and Accuracy.

### 9. Hyperparameter Tuning

Logistic Regression was further tuned using GridSearchCV.

The hyperparameters explored included:

- `C`: Controls the strength of regularization.
- `solver`: Specifies the optimization algorithm used to estimate model coefficients.

The search included multiple values of C and different solvers, with 5-fold cross-validation used to evaluate combinations.

F1-score was selected as the optimization metric to consider both Precision and Recall.

Hyperparameter tuning helped identify a combination that performed better than the previous balanced Logistic Regression configuration in the tested experiments.

### 10. Classification Threshold Tuning

The default classification threshold of 0.50 was explored along with alternative thresholds.

The purpose of threshold tuning was to understand how changing the probability cutoff affects the classification of employees as likely to leave.

Lower thresholds generally increase the number of positive predictions, which can increase Recall but may also increase false positives.

Higher thresholds generally reduce positive predictions and can improve Precision while reducing Recall.

Different thresholds were evaluated to investigate the Precision-Recall trade-off and select a threshold based on F1-score.

Threshold selection was performed using cross-validation predictions from the training data, while the test set was reserved for final evaluation.

### 11. Final Model Evaluation

The selected Logistic Regression model was evaluated using the final test set.

The evaluation included:

- Accuracy
- Precision
- Recall
- F1-score
- ROC-AUC
- Confusion Matrix

The confusion matrix was used to examine correctly and incorrectly classified employees, including false positives and false negatives.

ROC-AUC was used to evaluate the model's ability to distinguish between employees who left and employees who stayed across different classification thresholds.

---

## Experiments and Key Findings

### Feature Selection

Feature selection did not provide a consistent improvement across all models.

It improved performance for some models while reducing performance for others. This demonstrated that reducing the number of features does not necessarily improve a model and should be evaluated experimentally.

### Accuracy vs Recall

SVM achieved the highest baseline Accuracy and Precision in the tested configurations, but its Attrition Recall was considerably lower.

This demonstrated why Accuracy alone is not sufficient for evaluating a model on an imbalanced classification problem.

A model can achieve high Accuracy while missing a considerable number of employees who actually left.

### Class Imbalance

Applying class weighting improved the model's ability to identify employees belonging to the minority class.

However, increasing Recall also resulted in more false-positive predictions and a reduction in Accuracy and Precision.

This demonstrated the trade-off involved in prioritizing minority-class detection.

### Hyperparameter Tuning

Hyperparameter tuning provided a modest improvement in the tested Logistic Regression configuration.

It helped explore how regularization strength and optimization algorithms influence model performance.

### Threshold Tuning

Threshold tuning provided additional control over the model's classification behavior.

The experiment highlighted that model predictions are not determined only by the selected algorithm, but also by the decision threshold used to convert predicted probabilities into binary labels.

---

## Final Model

**Selected Model:** Tuned Logistic Regression

The model was selected based on the experiments conducted, with emphasis on F1-score and its ability to identify employees who left rather than relying solely on Accuracy.

The selected threshold was determined through threshold experimentation.

### Final Performance

| Metric | Score |
|---|---|
| Accuracy | 79.9% |
| Precision | 40.9% |
| Recall | 57.4% |
| F1-score | 47.8% |
| ROC-AUC | 0.799 |

*Note: These are the previously obtained results using the test-selected threshold of 0.55. The results should be updated after completing threshold selection using cross-validation predictions and performing the final evaluation on the untouched test set.*

---


## Future Improvements

- Explore additional classification algorithms and ensemble methods.
- Investigate alternative class imbalance techniques such as SMOTE.
- Explore explainability techniques such as SHAP.
- Evaluate model fairness across employee groups.
- Improve generalization through additional data.
- Develop an interactive dashboard for HR analytics.
- Investigate model calibration and probability reliability.

---

## What I Learned

This project strengthened my understanding of Machine Learning through practical experimentation rather than relying solely on theoretical concepts.

Working through the complete pipeline helped me understand:

- Why preprocessing decisions matter.
- How feature engineering can represent additional relationships.
- Why feature selection may help one model but not another.
- How class imbalance affects classification performance.
- Why Accuracy alone can be misleading.
- How Precision and Recall represent different objectives.
- How regularization influences Logistic Regression.
- How cross-validation helps evaluate model configurations.
- How classification thresholds influence model predictions.
- How to interpret confusion matrices and ROC-AUC.
- Why model evaluation should be based on the problem's objective.

The most valuable part of this project was not just obtaining a final model, but understanding the reasoning behind the experiments, evaluating trade-offs, and learning how individual ML decisions affect results.

---

## Repository Structure

```text
Employee-Attrition-Prediction/
│
├── notebooks/
│   └── employee_attrition_prediction.ipynb
│
├── README.md


