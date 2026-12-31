import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer

df = pd.read_csv("loan_approval_data.csv")


# print(df.head())
# print(df.isnull().count())
# print(df.describe)


## handle missing values in data

categorical_cols = df.select_dtypes(include=["object"]).columns
numerical_cols = df.select_dtypes(include=["float64"]).columns

# print("____________________________________________________________________________________________________________________")
# print(categorical_cols)
# print("____________________________________________________________________________________________________________________")
# print(numerical_cols)
# print("____________________________________________________________________________________________________________________")
# print("____________________________________________________________________________________________________________________")
# print("____________________________________________________________________________________________________________________")
# print()
# print()
# print()

num_imputer = SimpleImputer(strategy="mean")
df[numerical_cols] = num_imputer.fit_transform(df[numerical_cols])

cat_imputer = SimpleImputer(strategy="most_frequent")
df[categorical_cols] = cat_imputer.fit_transform(df[categorical_cols])

# print(df.isnull().sum())




### EDA - exploratory data analysis

# how balanced our classes are: 

classes_count = df["Loan_Approved"].value_counts()
plt.pie(classes_count, labels=["No", "Yes"], autopct="%1.1f%%")
plt.title("is loan approved or not")

#analyze categories
# gender_cnt = df["Gender"].value_counts()
# ax = sns.barplot(gender_cnt)
# print(ax.bar_label(ax.containers[0]))

education_cnt = df["Education_Level"].value_counts()
ax = sns.barplot(education_cnt)
print(ax.bar_label(ax.containers[0]))


## analyze salary
# sns.histplot(
#     data=df,
#     x='Applicant_Income',
#     bins=20
# )
# sns.histplot(
#     data=df,
#     x='Coapplicant_Income',
#     bins=20
# )
 

# outliers - box plots
sns.boxplot(
    data=df,
    x="Loan_Approved",
    y="Applicant_Income"
)


