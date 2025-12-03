import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (15, 10)

# Load the data
df = pd.read_csv('customer_demographics.csv')

# Print basic info
print("Dataset Shape:", df.shape)
print("\nColumn Names and Types:")
print(df.dtypes)
print("\nFirst few rows:")
print(df.head())
print("\nBasic Statistics:")
print(df.describe())
print("\nMissing Values:")
print(df.isnull().sum())
print("\nChurn Rate:")
print(f"Churned: {df['churned'].sum()} ({df['churned'].mean()*100:.2f}%)")
print(f"Not Churned: {(1-df['churned']).sum()} ({(1-df['churned'].mean())*100:.2f}%)")

# Create comprehensive visualizations
fig = plt.figure(figsize=(20, 24))

# 1. Age Distribution
plt.subplot(5, 3, 1)
plt.hist(df['age'], bins=30, edgecolor='black', alpha=0.7)
plt.xlabel('Age')
plt.ylabel('Frequency')
plt.title('Age Distribution')

# 2. Gender Distribution
plt.subplot(5, 3, 2)
gender_counts = df['gender'].value_counts()
plt.bar(gender_counts.index, gender_counts.values, color=['#1f77b4', '#ff7f0e'])
plt.xlabel('Gender')
plt.ylabel('Count')
plt.title('Gender Distribution')

# 3. Geography Distribution
plt.subplot(5, 3, 3)
geo_counts = df['geography'].value_counts()
plt.bar(geo_counts.index, geo_counts.values, color=['#2ca02c', '#d62728', '#9467bd'])
plt.xlabel('Geography')
plt.ylabel('Count')
plt.title('Geography Distribution')
plt.xticks(rotation=45)

# 4. Credit Score Distribution
plt.subplot(5, 3, 4)
plt.hist(df['credit_score'], bins=30, edgecolor='black', alpha=0.7, color='green')
plt.xlabel('Credit Score')
plt.ylabel('Frequency')
plt.title('Credit Score Distribution')

# 5. Tenure Distribution
plt.subplot(5, 3, 5)
plt.hist(df['tenure_years'], bins=30, edgecolor='black', alpha=0.7, color='purple')
plt.xlabel('Tenure (Years)')
plt.ylabel('Frequency')
plt.title('Tenure Distribution')

# 6. Balance Distribution
plt.subplot(5, 3, 6)
plt.hist(df['balance'], bins=30, edgecolor='black', alpha=0.7, color='orange')
plt.xlabel('Balance')
plt.ylabel('Frequency')
plt.title('Balance Distribution')

# 7. Annual Income Distribution
plt.subplot(5, 3, 7)
plt.hist(df['annual_income'], bins=30, edgecolor='black', alpha=0.7, color='brown')
plt.xlabel('Annual Income')
plt.ylabel('Frequency')
plt.title('Annual Income Distribution')

# 8. Number of Products
plt.subplot(5, 3, 8)
products_counts = df['num_products'].value_counts().sort_index()
plt.bar(products_counts.index, products_counts.values, color='teal')
plt.xlabel('Number of Products')
plt.ylabel('Count')
plt.title('Number of Products Distribution')

# 9. Churn Distribution
plt.subplot(5, 3, 9)
churn_counts = df['churned'].value_counts()
colors = ['#2ca02c', '#d62728']
labels = ['Not Churned', 'Churned']
plt.pie(churn_counts.values, labels=labels, autopct='%1.1f%%', colors=colors, startangle=90)
plt.title('Churn Distribution')

# 10. Age vs Churn
plt.subplot(5, 3, 10)
df.boxplot(column='age', by='churned', ax=plt.gca())
plt.xlabel('Churned (0=No, 1=Yes)')
plt.ylabel('Age')
plt.title('Age Distribution by Churn Status')
plt.suptitle('')

# 11. Credit Score vs Churn
plt.subplot(5, 3, 11)
df.boxplot(column='credit_score', by='churned', ax=plt.gca())
plt.xlabel('Churned (0=No, 1=Yes)')
plt.ylabel('Credit Score')
plt.title('Credit Score by Churn Status')
plt.suptitle('')

# 12. Balance vs Churn
plt.subplot(5, 3, 12)
df.boxplot(column='balance', by='churned', ax=plt.gca())
plt.xlabel('Churned (0=No, 1=Yes)')
plt.ylabel('Balance')
plt.title('Balance by Churn Status')
plt.suptitle('')

# 13. Churn by Gender
plt.subplot(5, 3, 13)
churn_gender = df.groupby(['gender', 'churned']).size().unstack()
churn_gender.plot(kind='bar', ax=plt.gca(), color=['#2ca02c', '#d62728'])
plt.xlabel('Gender')
plt.ylabel('Count')
plt.title('Churn by Gender')
plt.legend(['Not Churned', 'Churned'])
plt.xticks(rotation=0)

# 14. Churn by Geography
plt.subplot(5, 3, 14)
churn_geo = df.groupby(['geography', 'churned']).size().unstack()
churn_geo.plot(kind='bar', ax=plt.gca(), color=['#2ca02c', '#d62728'])
plt.xlabel('Geography')
plt.ylabel('Count')
plt.title('Churn by Geography')
plt.legend(['Not Churned', 'Churned'])
plt.xticks(rotation=45)

# 15. Active Member vs Churn
plt.subplot(5, 3, 15)
churn_active = df.groupby(['is_active_member', 'churned']).size().unstack()
churn_active.plot(kind='bar', ax=plt.gca(), color=['#2ca02c', '#d62728'])
plt.xlabel('Is Active Member (0=No, 1=Yes)')
plt.ylabel('Count')
plt.title('Churn by Active Membership')
plt.legend(['Not Churned', 'Churned'])
plt.xticks(rotation=0)

plt.tight_layout()
plt.savefig('customer_demographics_visualization.png', dpi=300, bbox_inches='tight')
print("\n✓ Visualization saved as 'customer_demographics_visualization.png'")
plt.show()

# Create correlation heatmap
plt.figure(figsize=(12, 10))
# Select only numeric columns for correlation
numeric_cols = ['age', 'credit_score', 'tenure_years', 'balance', 'annual_income',
                'num_products', 'has_credit_card', 'is_active_member', 'churned',
                'time_to_event_days', 'churn_probability']
correlation_matrix = df[numeric_cols].corr()
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', center=0,
            fmt='.2f', square=True, linewidths=1)
plt.title('Correlation Matrix of Numeric Features', fontsize=16, pad=20)
plt.tight_layout()
plt.savefig('correlation_heatmap.png', dpi=300, bbox_inches='tight')
print("✓ Correlation heatmap saved as 'correlation_heatmap.png'")
plt.show()

print("\n" + "="*60)
print("DATASET SUMMARY")
print("="*60)
print(f"Total Records: {len(df):,}")
print(f"Features: {len(df.columns)}")
print(f"\nTarget Variable: churned")
print(f"  - Churned customers: {df['churned'].sum():,} ({df['churned'].mean()*100:.2f}%)")
print(f"  - Retained customers: {(~df['churned'].astype(bool)).sum():,} ({(1-df['churned'].mean())*100:.2f}%)")
print(f"\nKey Demographics:")
print(f"  - Age range: {df['age'].min():.0f} to {df['age'].max():.0f} years")
print(f"  - Credit score range: {df['credit_score'].min():.0f} to {df['credit_score'].max():.0f}")
print(f"  - Tenure range: {df['tenure_years'].min():.1f} to {df['tenure_years'].max():.1f} years")
print(f"  - Balance range: ${df['balance'].min():,.2f} to ${df['balance'].max():,.2f}")
print(f"  - Income range: ${df['annual_income'].min():,.2f} to ${df['annual_income'].max():,.2f}")
print("="*60)
