# Install if needed: !pip install pandas numpy matplotlib seaborn
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
sns.set_theme(style='whitegrid', palette='deep')

# Load and inspect dataset
tips = sns.load_dataset('tips')
display(tips.head())
print('Shape:', tips.shape)
tips.info()
display(tips.describe(include='all'))
print('Missing values:\n', tips.isna().sum())

# Clean data
tips = tips.drop_duplicates().copy()
for col in ['total_bill', 'tip', 'size']:
    tips[col] = tips[col].fillna(tips[col].median())
for col in ['sex', 'smoker', 'day', 'time']:
    tips[col] = tips[col].fillna(tips[col].mode()[0])
print('Missing after cleaning:\n', tips.isna().sum())
print('Duplicate rows:', tips.duplicated().sum())

# Histogram
plt.figure(figsize=(8,5))
sns.histplot(data=tips, x='total_bill', bins=20, kde=True, color='steelblue')
plt.title('Distribution of Total Bills')
plt.xlabel('Total Bill (USD)'); plt.ylabel('Number of Meals')
plt.tight_layout(); plt.savefig('Histogram.png', dpi=150); plt.show()
print('Takeaway: This chart shows the distribution of meal bills.')

# Box plot
plt.figure(figsize=(8,5))
sns.boxplot(data=tips, x='day', y='tip', palette='Set2')
plt.title('Tip Amounts Across Days'); plt.xlabel('Day'); plt.ylabel('Tip (USD)')
plt.tight_layout(); plt.savefig('Boxplot.png', dpi=150); plt.show()
print('Takeaway: This chart compares tip distributions across days.')

# Scatter plot
plt.figure(figsize=(8,5))
sns.scatterplot(data=tips, x='total_bill', y='tip', hue='time', palette='Set1', s=65)
plt.title('Relationship Between Total Bill and Tip')
plt.xlabel('Total Bill (USD)'); plt.ylabel('Tip (USD)')
plt.tight_layout(); plt.savefig('Scatterplot.png', dpi=150); plt.show()
print('Takeaway: This chart shows how tips vary with total bills.')

# Correlation heatmap
correlation = tips.select_dtypes(include='number').corr()
plt.figure(figsize=(8,6))
sns.heatmap(correlation, annot=True, cmap='Blues', fmt='.2f', linewidths=.5)
plt.title('Correlation Between Numerical Variables')
plt.tight_layout(); plt.savefig('Heatmap.png', dpi=150); plt.show()
upper = correlation.where(np.triu(np.ones(correlation.shape), k=1).astype(bool))
pair = upper.abs().stack().idxmax()
print(f'Strongest pairwise correlation: {pair[0]} and {pair[1]} = {correlation.loc[pair[0], pair[1]]:.2f}')

# Bar chart
plt.figure(figsize=(8,5))
sns.barplot(data=tips, x='day', y='total_bill', hue='sex', errorbar=None, palette='Set2')
plt.title('Average Bill by Day and Gender')
plt.xlabel('Day'); plt.ylabel('Average Total Bill (USD)')
plt.tight_layout(); plt.savefig('BarChart.png', dpi=150); plt.show()

# 2x2 dashboard
fig, axes = plt.subplots(2, 2, figsize=(12,9))
sns.histplot(data=tips, x='total_bill', bins=20, kde=True, ax=axes[0,0])
axes[0,0].set(title='Distribution of Total Bills', xlabel='Total Bill (USD)', ylabel='Meals')
sns.boxplot(data=tips, x='day', y='tip', ax=axes[0,1])
axes[0,1].set(title='Tips Across Days', xlabel='Day', ylabel='Tip (USD)')
sns.scatterplot(data=tips, x='total_bill', y='tip', hue='time', ax=axes[1,0])
axes[1,0].set(title='Total Bill vs Tip', xlabel='Total Bill (USD)', ylabel='Tip (USD)')
sns.heatmap(correlation, annot=True, cmap='Blues', fmt='.2f', ax=axes[1,1])
axes[1,1].set_title('Correlation Heatmap')
plt.tight_layout(); plt.savefig('Tips_Overview_Dashboard.png', dpi=150, bbox_inches='tight'); plt.show()

# Summary, takeaways, and export
print('Total records:', len(tips))
print('Average bill:', round(tips.total_bill.mean(), 2))
print('Average tip:', round(tips.tip.mean(), 2))
print('Average bill by day:\n', tips.groupby('day', observed=True).total_bill.mean().round(2))
print('Average tip by day:\n', tips.groupby('day', observed=True).tip.mean().round(2))
tips.to_csv('Tips_Cleaned_Dataset.csv', index=False)
with open('Project_Takeaways.txt', 'w', encoding='utf-8') as f:
    f.write('1. Histogram: distribution of total bills.\\n')
    f.write('2. Box plot: tip distributions across days.\\n')
    f.write('3. Scatter plot: relationship between total bill and tip.\\n')
    f.write(f'4. Heatmap: strongest pairwise correlation is {pair[0]} and {pair[1]} ({correlation.loc[pair[0], pair[1]]:.2f}).\\n')
print('Project completed. Dashboard and output files saved.')