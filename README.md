# UK Telecoms Customer Churn Prediction

## Business Problem

UK Telecoms LTD aims to improve customer retention by proactively identifying customers at high risk of placing a cease request and leaving the company.

The objective of this project is to build a churn prediction framework capable of identifying customers likely to churn within the next 30 days, enabling targeted retention interventions and more efficient allocation of outbound retention resources.

## Project Objective

The project focuses on:

- Predicting customer churn intent using historical behavioural and contractual data
- Building a temporally valid machine learning pipeline
- Preventing temporal leakage during feature engineering and validation
- Generating actionable churn-risk prioritization outputs
- Providing business insights into key churn drivers

## Datasets

The project uses four primary datasets:

### 1. Cease Data
Contains customer cease request information including:
- cease placement dates
- cease completion dates
- churn reasons

### 2. Customer Information
Monthly customer snapshots including:
- contract status
- tenure
- broadband technology
- payment behaviour
- service information

### 3. Call Centre Data
Historical customer support interactions including:
- call types
- talk time
- hold duration

### 4. Broadband Usage Data
Customer broadband usage behaviour including:
- upload usage
- download usage

## Target Definition

Each customer-month snapshot was labelled as churn-positive if the customer placed a cease request within the subsequent 30-day prediction window.

This transforms the problem into a forward-looking churn risk prediction task rather than a retrospective churn classification problem.

Snapshots occurring after cease placement were removed to avoid non-predictive observations.

## Temporal Leakage Prevention

Special care was taken to avoid temporal leakage.

For each customer snapshot:
- only historical call activity prior to the snapshot date was used
- only historical broadband usage prior to the snapshot date was used
- train/test splitting was performed chronologically using future holdout periods

This ensures the modelling setup realistically simulates real-world deployment conditions.

## Feature Engineering

Behavioural and contractual features were engineered including:

### Contract Features
- contract status
- out-of-contract days
- tenure

### Payment Behaviour
- direct debit cancellation activity

### Service Quality Features
- expected vs actual broadband speed gap

### Customer Support Features
- loyalty team interactions
- total support calls
- average hold time

### Broadband Usage Features
- average download usage
- average upload usage
- peak download behaviour

## Modeling Approach

A Logistic Regression pipeline was implemented using:
- median imputation for numeric variables
- categorical encoding using OneHotEncoder
- numeric scaling using StandardScaler
- class balancing to address churn imbalance

Logistic Regression was selected as an interpretable baseline model suitable for business explainability.

## Model Evaluation

Model performance was evaluated using:
- ROC AUC
- Precision-Recall analysis
- Confusion Matrix
- Classification metrics

Temporal validation was used instead of random train/test splitting to better reflect production deployment scenarios.

## Business Outputs

The project generates:
- churn probabilities for customer prioritization
- high-risk customer lists
- churn-risk segments
- feature importance analysis
- executive-facing churn insights

## Key Insights

Key observations identified during analysis included:
- elevated churn among out-of-contract customers
- strong churn association with loyalty-team interactions
- evidence of service-quality related churn behaviour
- churn variation across acquisition channels and technologies

## Limitations

Current limitations include:
- simplified rolling historical windows for computational efficiency
- sampled broadband usage dataset due to memory constraints
- limited behavioural trend-based features
- customer-level temporal dependence across snapshots

## Future Improvements

Potential future enhancements include:
- XGBoost / LightGBM benchmarking
- SHAP explainability
- trend-based behavioural features
- retention uplift modelling
- real-time scoring pipelines

## *INTERESTING OBSERVAYION*

Initial modelling produced near-perfect ROC AUC performance, which suggested potential near-event behavioural leakage rather than genuinely early predictive signals.

Features such as loyalty-team interactions and recent support behaviour may partially capture customer churn intent occurring immediately prior to cease placement.

This highlighted the importance of distinguishing between:

1. actionable early-warning indicators
2. versus behavioural signals generated during the churn process itself.

Additional experimentation was therefore conducted to evaluate model robustness under reduced behavioural leakage conditions.

The initial model achieved near-perfect predictive performance, suggesting the presence of near-event behavioural signals closely tied to churn intent. A secondary experiment was therefore conducted after removing retention-interaction features to better evaluate realistic early-warning predictive capability.