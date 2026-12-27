import pandas as pd
import numpy as np

# Program 1: Attribute Selection
data = {
    'Name': ['Alice', 'Bob', 'Charlie', 'David', 'Eve'],
    'Age': [25, 30, None, 35, 1000],
    'Salary': [50000, 54000, 58000, None, 59000],
    'City': ['NY', 'LA', 'NY', 'SF', 'LA']
}

df = pd.DataFrame(data)

print("Original Dataset:")
print(df)

df_numerical = df[['Age', 'Salary']]

print("\nSelected Attributes (Numerical Columns):")
print(df_numerical)


# Program 2: Handling Missing Values
df['Age'] = df['Age'].fillna(df['Age'].mean())
df['Salary'] = df['Salary'].fillna(df['Salary'].mean())

print("\nDataset after Handling Missing Values:")
print(df)


# Program 3: Discretization
age_bins = [0, 18, 35, 60, 120]
age_labels = ['Teen', 'Young Adult', 'Adult', 'Senior']

df['Age_Group'] = pd.cut(
    df['Age'],
    bins=age_bins,
    labels=age_labels
)

print("\nDataset after Discretization (Age Groups):")
print(df['Age_Group'])


# Program 4: Elimination of Outliers
mean_age = df['Age'].mean()
std_age = df['Age'].std()

df['Z_score_Age'] = (df['Age'] - mean_age) / std_age

df_no_outliers = df[np.abs(df['Z_score_Age']) &lt;= 3]

print("\nDataset after Eliminating Outliers (Z-Score Method for Age):")
print(df_no_outliers)


# Program 5: Final Dataset
print(df)  # Final dataset after preprocessing
