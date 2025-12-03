# Bank Churn Prediction - Demo with Synthetic Data

This project demonstrates a comprehensive approach to bank customer churn prediction using both survival analysis (Cox Proportional Hazards) and machine learning (XGBoost).

## Overview

Since the original bank data cannot be shared due to privacy constraints, this demo uses synthetically generated data that mimics the structure and patterns of real bank customer data.

## Dataset Structure

The synthetic dataset includes:

### 1. Customer Demographics (`customer_demographics.csv`)
- Customer ID
- Age, Gender, Geography
- Credit Score
- Account tenure (years)
- Account balance
- Annual income
- Number of products held
- Credit card ownership
- Active member status
- Churn label (binary)
- Time to event (days) - for survival analysis

### 2. Transaction Time Series (`customer_transactions.csv`)
- Customer ID
- Transaction date and datetime
- Transaction type (purchase, withdrawal, deposit, transfer, bill payment, etc.)
- Transaction amount
- Merchant category (for purchases)
- Day of week and hour

## Methodology

### Cox Proportional Hazards Model
The Cox model is used for survival analysis to:
- Model time-to-churn as a function of customer features
- Identify risk factors that accelerate churn
- Generate survival curves for different customer segments
- Provide interpretable hazard ratios

### XGBoost Classifier
XGBoost is used for binary classification to:
- Predict churn probability for each customer
- Handle complex non-linear relationships
- Rank feature importance
- Achieve high predictive accuracy

## Installation

```bash
pip install -r requirements.txt
```

## Usage

### Step 1: Generate Synthetic Dataset

```bash
python generate_bank_data.py
```

This will create:
- `customer_demographics.csv` - 5,000 synthetic customer records
- `customer_transactions.csv` - Transaction history for all customers

You can customize the dataset size:

```python
generator = BankDataGenerator(n_customers=10000, observation_period_days=730)
demographics_df, transactions_df = generator.generate_dataset()
```

### Step 2: Run Churn Analysis

```bash
python demo_churn_analysis.py
```

This will:
1. Load the synthetic data
2. Engineer features from transaction time series
3. Train Cox Proportional Hazards model
4. Train XGBoost classifier
5. Generate visualizations and performance metrics

## Outputs

The analysis generates:
- **Cox Survival Curves** (`cox_survival_curves.png`) - Survival probability over time for different customer segments
- **XGBoost Confusion Matrix** (`xgboost_confusion_matrix.png`) - Classification performance
- **Feature Importance Plot** (`xgboost_feature_importance.png`) - Most important churn predictors
- Console output with model coefficients, AUC scores, and classification reports

## Key Features Engineered

From transaction time series:
- Transaction count, sum, mean, std, min, max
- Count by transaction type
- Average monthly transactions
- Active months
- Days since last transaction
- Recent activity (last 30, 90 days)

From demographics:
- Age, gender, geography
- Credit score
- Tenure (years)
- Account balance
- Number of products
- Active member status

## Realistic Churn Patterns

The synthetic data includes realistic churn patterns:
- New customers (< 1 year tenure) have higher churn
- Inactive members are more likely to churn
- Customers with more products are less likely to churn
- Very low balance increases churn risk
- Transaction frequency decreases before churn
- Age and income effects on churn

## Model Performance

Expected performance on synthetic data:
- **Cox Model**: Concordance Index ~ 0.85-0.90
- **XGBoost**: ROC-AUC ~ 0.90-0.95

## Customization

You can customize various aspects:

### Dataset Generation
- Number of customers
- Observation period
- Churn rate (by adjusting `_calculate_churn_probability`)
- Transaction patterns

### Model Training
- Feature selection
- Hyperparameters for XGBoost
- Train-test split ratio
- Evaluation metrics

## Notes

This is synthetic data generated for demonstration purposes. The patterns and relationships are designed to be realistic but do not represent any actual bank or customers.

## License

MIT License - Free to use for educational and demonstration purposes.
