"""
Synthetic Bank Churn Dataset Generator
Generates realistic customer demographics and transaction time series for churn prediction
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Set random seed for reproducibility
np.random.seed(42)


class BankDataGenerator:
    def __init__(self, n_customers=5000, observation_period_days=730):
        """
        Parameters:
        -----------
        n_customers : int
            Number of customers to generate
        observation_period_days : int
            Period of observation in days (default 2 years)
        """
        self.n_customers = n_customers
        self.observation_period_days = observation_period_days
        self.start_date = datetime(2022, 1, 1)
        self.end_date = self.start_date + timedelta(days=observation_period_days)

    def generate_demographics(self):
        """Generate customer demographic data"""
        print("Generating customer demographics...")

        customers = []
        for customer_id in range(1, self.n_customers + 1):
            # Basic demographics
            age = np.random.normal(45, 15)
            age = np.clip(age, 18, 80)

            # Income correlates with age (peak earning years)
            base_income = 30000 + (age - 18) * 1000 - (max(0, age - 50)) * 500
            income = np.random.lognormal(np.log(base_income), 0.5)

            # Credit score
            credit_score = np.random.normal(680, 80)
            credit_score = np.clip(credit_score, 300, 850)

            # Account tenure (years) - correlated with age
            max_tenure = min(age - 18, 30)
            tenure_years = np.random.uniform(0.5, max_tenure)

            # Account opening date
            account_open_date = self.start_date - timedelta(days=int(tenure_years * 365))

            # Number of products
            n_products = np.random.choice([1, 2, 3, 4, 5], p=[0.3, 0.3, 0.2, 0.15, 0.05])

            # Has credit card
            has_credit_card = np.random.choice([0, 1], p=[0.3, 0.7])

            # Active member
            is_active = np.random.choice([0, 1], p=[0.2, 0.8])

            # Geography
            geography = np.random.choice(['Urban', 'Suburban', 'Rural'], p=[0.5, 0.35, 0.15])

            # Gender
            gender = np.random.choice(['M', 'F'], p=[0.48, 0.52])

            # Balance
            balance = np.random.lognormal(np.log(income * 0.3), 1.2)

            # Calculate churn probability based on features
            churn_prob = self._calculate_churn_probability(
                age, income, credit_score, tenure_years, n_products,
                has_credit_card, is_active, balance
            )

            # Determine if customer churned
            churned = np.random.random() < churn_prob

            # Time to churn (in days from start of observation)
            if churned:
                # Churn somewhere during observation period
                time_to_event = np.random.uniform(30, self.observation_period_days)
            else:
                # Censored at end of observation
                time_to_event = self.observation_period_days

            customers.append({
                'customer_id': customer_id,
                'age': int(age),
                'gender': gender,
                'geography': geography,
                'credit_score': int(credit_score),
                'tenure_years': round(tenure_years, 2),
                'account_open_date': account_open_date.strftime('%Y-%m-%d'),
                'balance': round(balance, 2),
                'annual_income': round(income, 2),
                'num_products': n_products,
                'has_credit_card': has_credit_card,
                'is_active_member': is_active,
                'churned': int(churned),
                'time_to_event_days': int(time_to_event),
                'churn_probability': round(churn_prob, 4)
            })

        return pd.DataFrame(customers)

    def _calculate_churn_probability(self, age, income, credit_score, tenure_years,
                                    n_products, has_credit_card, is_active, balance):
        """Calculate churn probability based on customer features"""

        # Base churn rate
        churn_prob = 0.15

        # Age effect (younger and older customers more likely to churn)
        if age < 25 or age > 65:
            churn_prob += 0.08
        elif 35 < age < 50:
            churn_prob -= 0.05

        # Income effect (very low income = higher churn)
        if income < 25000:
            churn_prob += 0.10
        elif income > 100000:
            churn_prob -= 0.05

        # Credit score effect
        if credit_score < 600:
            churn_prob += 0.12
        elif credit_score > 750:
            churn_prob -= 0.08

        # Tenure effect (longer tenure = lower churn)
        if tenure_years < 1:
            churn_prob += 0.15
        elif tenure_years > 5:
            churn_prob -= 0.10

        # Number of products (more products = lower churn)
        churn_prob -= (n_products - 1) * 0.05

        # Credit card
        if not has_credit_card:
            churn_prob += 0.07

        # Active member
        if not is_active:
            churn_prob += 0.20

        # Balance (very low or zero balance = higher churn)
        if balance < 1000:
            churn_prob += 0.12
        elif balance > 100000:
            churn_prob -= 0.08

        # Ensure probability is between 0 and 1
        return np.clip(churn_prob, 0.05, 0.85)

    def generate_transactions(self, demographics_df):
        """Generate transaction time series for each customer"""
        print("Generating transaction time series...")

        transactions = []

        for idx, customer in demographics_df.iterrows():
            if (idx + 1) % 1000 == 0:
                print(f"  Processing customer {idx + 1}/{len(demographics_df)}...")

            customer_id = customer['customer_id']
            churned = customer['churned']
            time_to_event = customer['time_to_event_days']
            is_active = customer['is_active_member']
            balance = customer['balance']
            income = customer['annual_income']

            # Determine transaction frequency based on activity
            if is_active:
                avg_transactions_per_month = np.random.uniform(8, 25)
            else:
                avg_transactions_per_month = np.random.uniform(2, 8)

            # If customer churned, they stop transacting before churn date
            active_days = int(time_to_event) if churned else self.observation_period_days

            # Generate transactions
            expected_transactions = int((active_days / 30) * avg_transactions_per_month)
            n_transactions = np.random.poisson(expected_transactions)

            if n_transactions == 0:
                n_transactions = 1  # At least one transaction

            # Transaction timestamps (uniform over active period)
            transaction_days = np.sort(np.random.uniform(0, active_days, n_transactions))

            # If churning, reduce transaction frequency in last 90 days
            if churned and active_days > 90:
                decline_start = active_days - 90
                transaction_days = transaction_days[transaction_days < decline_start]
                # Add fewer transactions in decline period
                decline_transactions = np.random.poisson(max(1, n_transactions * 0.2))
                decline_days = np.sort(np.random.uniform(decline_start, active_days, decline_transactions))
                transaction_days = np.concatenate([transaction_days, decline_days])

            # Transaction types
            transaction_types = ['purchase', 'withdrawal', 'deposit', 'transfer_out',
                               'transfer_in', 'bill_payment', 'salary_deposit']
            type_probabilities = [0.35, 0.15, 0.15, 0.10, 0.10, 0.10, 0.05]

            for day_offset in transaction_days:
                transaction_date = self.start_date + timedelta(days=int(day_offset))

                # Select transaction type
                trans_type = np.random.choice(transaction_types, p=type_probabilities)

                # Determine amount based on type
                if trans_type == 'purchase':
                    amount = np.random.lognormal(np.log(50), 1.5)
                    amount = -abs(amount)  # Negative for outflow
                elif trans_type == 'withdrawal':
                    amount = np.random.choice([20, 40, 60, 80, 100, 200, 300, 500])
                    amount = -abs(amount)
                elif trans_type == 'deposit':
                    amount = abs(np.random.lognormal(np.log(200), 1.2))
                elif trans_type == 'transfer_out':
                    amount = -abs(np.random.lognormal(np.log(150), 1.0))
                elif trans_type == 'transfer_in':
                    amount = abs(np.random.lognormal(np.log(150), 1.0))
                elif trans_type == 'bill_payment':
                    amount = -abs(np.random.uniform(30, 300))
                elif trans_type == 'salary_deposit':
                    amount = abs(income / 12 * np.random.uniform(0.9, 1.1))

                # Merchant category for purchases
                merchant_category = None
                if trans_type == 'purchase':
                    merchant_category = np.random.choice([
                        'groceries', 'restaurants', 'online_shopping', 'entertainment',
                        'gas_station', 'utilities', 'healthcare', 'travel'
                    ])

                transactions.append({
                    'customer_id': customer_id,
                    'transaction_date': transaction_date.strftime('%Y-%m-%d'),
                    'transaction_datetime': transaction_date.strftime('%Y-%m-%d %H:%M:%S'),
                    'transaction_type': trans_type,
                    'amount': round(amount, 2),
                    'merchant_category': merchant_category,
                    'day_of_week': transaction_date.strftime('%A'),
                    'hour': transaction_date.hour
                })

        return pd.DataFrame(transactions)

    def generate_dataset(self, save_path='./'):
        """Generate complete dataset and save to files"""
        print(f"\n{'='*60}")
        print("SYNTHETIC BANK CHURN DATASET GENERATOR")
        print(f"{'='*60}\n")
        print(f"Generating dataset for {self.n_customers} customers...")
        print(f"Observation period: {self.observation_period_days} days\n")

        # Generate demographics
        demographics_df = self.generate_demographics()

        # Generate transactions
        transactions_df = self.generate_transactions(demographics_df)

        # Save to CSV
        demo_file = f'{save_path}/customer_demographics.csv'
        trans_file = f'{save_path}/customer_transactions.csv'

        demographics_df.to_csv(demo_file, index=False)
        transactions_df.to_csv(trans_file, index=False)

        print(f"\n{'='*60}")
        print("DATASET GENERATION COMPLETE!")
        print(f"{'='*60}\n")
        print(f"Customer Demographics: {demo_file}")
        print(f"  - Shape: {demographics_df.shape}")
        print(f"  - Churn rate: {demographics_df['churned'].mean():.2%}")
        print(f"\nCustomer Transactions: {trans_file}")
        print(f"  - Shape: {transactions_df.shape}")
        print(f"  - Avg transactions per customer: {len(transactions_df)/len(demographics_df):.1f}")
        print(f"\n{'='*60}\n")

        return demographics_df, transactions_df


if __name__ == "__main__":
    # Generate dataset
    generator = BankDataGenerator(n_customers=5000, observation_period_days=730)
    demographics_df, transactions_df = generator.generate_dataset()

    # Display sample data
    print("Sample Customer Demographics:")
    print(demographics_df.head())
    print("\nSample Transactions:")
    print(transactions_df.head(10))
