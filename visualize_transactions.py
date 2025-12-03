import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
from datetime import datetime
import matplotlib.dates as mdates

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (15, 10)

print("Loading transaction data...")
# Load the data
df = pd.read_csv('customer_transactions.csv')
df_demographics = pd.read_csv('customer_demographics.csv')

# Convert date columns
df['transaction_date'] = pd.to_datetime(df['transaction_date'])
df['transaction_datetime'] = pd.to_datetime(df['transaction_datetime'])
df_demographics['account_open_date'] = pd.to_datetime(df_demographics['account_open_date'])

# Calculate churn date based on account_open_date and time_to_event_days
df_demographics['churn_date'] = df_demographics.apply(
    lambda row: row['account_open_date'] + pd.Timedelta(days=row['time_to_event_days']) if row['churned'] == 1 else pd.NaT,
    axis=1
)

# No hour analysis - data doesn't contain meaningful hourly information

# Print basic info
print(f"\nDataset Shape: {df.shape}")
print(f"Date Range: {df['transaction_date'].min()} to {df['transaction_date'].max()}")
print(f"Number of Customers: {df['customer_id'].nunique()}")
print(f"Total Transactions: {len(df):,}")
print("\nTransaction Types:")
print(df['transaction_type'].value_counts())
print("\nMerchant Categories:")
print(df['merchant_category'].value_counts())
print(f"\nChurn Information:")
print(f"Total Customers: {len(df_demographics)}")
print(f"Churned Customers: {df_demographics['churned'].sum()} ({df_demographics['churned'].mean()*100:.2f}%)")

# Create comprehensive time series visualizations
fig = plt.figure(figsize=(20, 22))

# 1. Daily Transaction Volume Over Time
ax1 = plt.subplot(5, 2, 1)
daily_volume = df.groupby('transaction_date').size()
ax1.plot(daily_volume.index, daily_volume.values, linewidth=1.5)
ax1.set_xlabel('Date')
ax1.set_ylabel('Number of Transactions')
ax1.set_title('Daily Transaction Volume Over Time')
ax1.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax1.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
plt.setp(ax1.xaxis.get_majorticklabels(), rotation=45, ha='right')
ax1.grid(True, alpha=0.3)

# 2. Daily Transaction Amount Over Time
ax2 = plt.subplot(5, 2, 2)
daily_amount = df.groupby('transaction_date')['amount'].sum()
ax2.plot(daily_amount.index, daily_amount.values, linewidth=1.5, color='green')
ax2.set_xlabel('Date')
ax2.set_ylabel('Total Amount ($)')
ax2.set_title('Daily Transaction Amount Over Time')
ax2.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax2.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
plt.setp(ax2.xaxis.get_majorticklabels(), rotation=45, ha='right')
ax2.axhline(y=0, color='red', linestyle='--', alpha=0.5)
ax2.grid(True, alpha=0.3)

# 3. Monthly Transaction Volume
plt.subplot(5, 2, 3)
df['year_month'] = df['transaction_date'].dt.to_period('M')
monthly_volume = df.groupby('year_month').size()
plt.bar(range(len(monthly_volume)), monthly_volume.values, color='steelblue')
plt.xlabel('Month')
plt.ylabel('Number of Transactions')
plt.title('Monthly Transaction Volume')
plt.xticks(range(len(monthly_volume)), [str(m) for m in monthly_volume.index], rotation=45)
plt.grid(True, alpha=0.3, axis='y')

# 4. Monthly Transaction Amount
plt.subplot(5, 2, 4)
monthly_amount = df.groupby('year_month')['amount'].sum()
colors = ['green' if x > 0 else 'red' for x in monthly_amount.values]
plt.bar(range(len(monthly_amount)), monthly_amount.values, color=colors, alpha=0.7)
plt.xlabel('Month')
plt.ylabel('Net Amount ($)')
plt.title('Monthly Net Transaction Amount')
plt.xticks(range(len(monthly_amount)), [str(m) for m in monthly_amount.index], rotation=45)
plt.axhline(y=0, color='black', linestyle='-', linewidth=0.8)
plt.grid(True, alpha=0.3, axis='y')

# 5. Transaction Types Over Time
ax5 = plt.subplot(5, 2, 5)
# Convert periods to timestamps for proper plotting
monthly_transactions = df.groupby([df['transaction_date'].dt.to_period('M'), 'transaction_type']).size().unstack(fill_value=0)
monthly_transactions.index = monthly_transactions.index.to_timestamp()
monthly_transactions.plot(kind='area', stacked=True, ax=ax5, alpha=0.7)
ax5.set_xlabel('Month')
ax5.set_ylabel('Number of Transactions')
ax5.set_title('Transaction Types Over Time (Stacked)')
ax5.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax5.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
plt.setp(ax5.xaxis.get_majorticklabels(), rotation=45, ha='right')
ax5.legend(bbox_to_anchor=(1.05, 1), loc='upper left', fontsize=8)
ax5.grid(True, alpha=0.3)

# 6. Transaction Volume by Day of Week
plt.subplot(5, 2, 6)
days_order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
day_volume = df['day_of_week'].value_counts().reindex(days_order)
plt.bar(day_volume.index, day_volume.values, color='coral')
plt.xlabel('Day of Week')
plt.ylabel('Number of Transactions')
plt.title('Transaction Volume by Day of Week')
plt.xticks(rotation=45)
plt.grid(True, alpha=0.3, axis='y')

# 7. Average Transaction Amount by Type
plt.subplot(5, 2, 7)
avg_by_type = df.groupby('transaction_type')['amount'].mean().sort_values()
colors_type = ['red' if x < 0 else 'green' for x in avg_by_type.values]
plt.barh(range(len(avg_by_type)), avg_by_type.values, color=colors_type, alpha=0.7)
plt.yticks(range(len(avg_by_type)), avg_by_type.index)
plt.xlabel('Average Amount ($)')
plt.ylabel('Transaction Type')
plt.title('Average Transaction Amount by Type')
plt.axvline(x=0, color='black', linestyle='-', linewidth=0.8)
plt.grid(True, alpha=0.3, axis='x')

# 8. Merchant Category Spending (only purchases)
plt.subplot(5, 2, 8)
purchases = df[df['transaction_type'] == 'purchase'].copy()
if len(purchases) > 0:
    merchant_spending = purchases.groupby('merchant_category')['amount'].sum().sort_values()
    plt.barh(range(len(merchant_spending)), merchant_spending.values, color='orangered', alpha=0.7)
    plt.yticks(range(len(merchant_spending)), merchant_spending.index)
    plt.xlabel('Total Amount ($)')
    plt.ylabel('Merchant Category')
    plt.title('Total Spending by Merchant Category')
    plt.grid(True, alpha=0.3, axis='x')

# 9. Churn Count by Month
ax9 = plt.subplot(5, 2, 9)
churned_customers = df_demographics[df_demographics['churned'] == 1].copy()
churned_customers['churn_month'] = churned_customers['churn_date'].dt.to_period('M')
monthly_churn = churned_customers.groupby('churn_month').size()

# Plot
ax9.bar(range(len(monthly_churn)), monthly_churn.values, color='crimson', alpha=0.8)
ax9.set_xlabel('Month')
ax9.set_ylabel('Number of Churned Customers')
ax9.set_title('Customer Churn by Month')
ax9.set_xticks(range(len(monthly_churn)))
ax9.set_xticklabels([str(m) for m in monthly_churn.index], rotation=45, ha='right')
ax9.grid(True, alpha=0.3, axis='y')

# 10. Cumulative Churn Over Time
ax10 = plt.subplot(5, 2, 10)
churned_sorted = churned_customers.sort_values('churn_date')
churned_sorted['cumulative_churn'] = range(1, len(churned_sorted) + 1)
ax10.plot(churned_sorted['churn_date'], churned_sorted['cumulative_churn'],
         linewidth=2, color='darkred')
ax10.set_xlabel('Date')
ax10.set_ylabel('Cumulative Churned Customers')
ax10.set_title('Cumulative Customer Churn Over Time')
ax10.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
ax10.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
plt.setp(ax10.xaxis.get_majorticklabels(), rotation=45, ha='right')
ax10.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('transaction_time_series_visualization.png', dpi=300, bbox_inches='tight')
print("\n✓ Time series visualization saved as 'transaction_time_series_visualization.png'")
plt.show()

# Create additional focused visualizations
fig2 = plt.figure(figsize=(20, 12))

# Sample a few customers for detailed time series
sample_customers = df['customer_id'].unique()[:5]

for idx, customer_id in enumerate(sample_customers):
    customer_data = df[df['customer_id'] == customer_id].sort_values('transaction_date')

    ax_cust = plt.subplot(3, 2, idx + 1)

    # Calculate cumulative balance
    customer_data['cumulative_balance'] = customer_data['amount'].cumsum()

    ax_cust.plot(customer_data['transaction_date'], customer_data['cumulative_balance'],
                 linewidth=2, marker='o', markersize=3)
    ax_cust.set_xlabel('Date')
    ax_cust.set_ylabel('Cumulative Balance ($)')
    ax_cust.set_title(f'Customer {customer_id} - Cumulative Balance Over Time')
    ax_cust.xaxis.set_major_formatter(mdates.DateFormatter('%Y-%m'))
    ax_cust.xaxis.set_major_locator(mdates.MonthLocator(interval=3))
    plt.setp(ax_cust.xaxis.get_majorticklabels(), rotation=45, ha='right')
    ax_cust.grid(True, alpha=0.3)
    ax_cust.axhline(y=0, color='red', linestyle='--', alpha=0.5)

# Add overall transaction distribution
plt.subplot(3, 2, 6)
plt.hist(df['amount'], bins=100, edgecolor='black', alpha=0.7)
plt.xlabel('Transaction Amount ($)')
plt.ylabel('Frequency (log scale)')
plt.yscale('log')
plt.title('Transaction Amount Distribution (Log Scale)')
plt.axvline(x=0, color='red', linestyle='--', linewidth=2, label='Zero')
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('customer_transaction_details.png', dpi=300, bbox_inches='tight')
print("✓ Customer details visualization saved as 'customer_transaction_details.png'")
plt.show()

# Create heatmap of transaction activity
fig3, ax = plt.subplots(1, 1, figsize=(12, 8))

# Heatmap: Transaction Type vs Day of Week
pivot_type_dow = df.groupby(['transaction_type', 'day_of_week']).size().unstack(fill_value=0)
pivot_type_dow = pivot_type_dow[days_order]
sns.heatmap(pivot_type_dow, cmap='viridis', annot=True, fmt='d', ax=ax, cbar_kws={'label': 'Transaction Count'})
ax.set_title('Transaction Type by Day of Week', fontsize=14)
ax.set_xlabel('Day of Week')
ax.set_ylabel('Transaction Type')

plt.tight_layout()
plt.savefig('transaction_heatmap.png', dpi=300, bbox_inches='tight')
print("✓ Heatmap visualization saved as 'transaction_heatmap.png'")
plt.show()

# Print summary statistics
print("\n" + "="*70)
print("TRANSACTION TIME SERIES SUMMARY")
print("="*70)
print(f"Total Transactions: {len(df):,}")
print(f"Unique Customers: {df['customer_id'].nunique():,}")
print(f"Date Range: {df['transaction_date'].min().strftime('%Y-%m-%d')} to {df['transaction_date'].max().strftime('%Y-%m-%d')}")
print(f"Duration: {(df['transaction_date'].max() - df['transaction_date'].min()).days} days")
print(f"\nTotal Inflow: ${df[df['amount'] > 0]['amount'].sum():,.2f}")
print(f"Total Outflow: ${df[df['amount'] < 0]['amount'].sum():,.2f}")
print(f"Net Flow: ${df['amount'].sum():,.2f}")
print(f"\nAverage Daily Transactions: {len(df) / (df['transaction_date'].max() - df['transaction_date'].min()).days:.1f}")
print(f"Average Transaction Amount: ${df['amount'].mean():,.2f}")
print(f"Median Transaction Amount: ${df['amount'].median():,.2f}")
print(f"\nMost Active Day: {day_volume.idxmax()} ({day_volume.max():,} transactions)")
print(f"Most Common Transaction Type: {df['transaction_type'].mode()[0]} ({df['transaction_type'].value_counts().iloc[0]:,} transactions)")
print("="*70)
