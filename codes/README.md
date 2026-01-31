# 🩺 Diabetes Health Indicators Dataset

## 📘 Introduction

This project uses the **Diabetes Health Indicators Dataset**, which contains **100,000 synthetic patient records** designed for **predictive modeling, statistical analysis, and data visualization** related to diabetes.  
The dataset represents realistic health profiles inspired by medical research but ensures **full privacy preservation**, making it safe for educational, analytical, and machine learning purposes.

**Dataset**: https://www.kaggle.com/datasets/mohankrishnathalla/diabetes-health-indicators-dataset/data

Each record describes an individual through **demographic**, **lifestyle**, and **clinical** attributes that influence diabetes risk.  
The dataset is suitable for:

- 🧠 **Machine learning tasks** – classification, regression, clustering
- 📊 **Exploratory Data Analysis (EDA)** – identifying trends and correlations
- 📈 **Feature engineering** – building and evaluating predictive indicators
- 💡 **Statistical and health analytics** – understanding risk distributions and comorbidities

---


## 📄 Dataset Overview

| Property                 | Description                                           |
| ------------------------ | ----------------------------------------------------- |
| **Original Source File** | `diabetes_dataset.csv`                                |
| **Current Storage**      | PostgreSQL database (`public.diabetes_dataset` table) |
| **Rows**                 | 100,000                                               |
| **Columns**              | 35+                                                   |
| **Type**                 | Imported, structured, and normalized dataset          |
| **Target variable**      | `diagnosed_diabetes` (0 = No, 1 = Yes)                |

> **Note:**  
> The original dataset was provided as a CSV file but has since been imported into a local **PostgreSQL** database.  
> Data types were adjusted during schema creation to ensure compatibility (e.g., `FLOAT` → `DOUBLE PRECISION`, `VARCHAR(10)` → `VARCHAR(20)`) (Read more about it in section : **Explanations and Errors**)

(!!!)Critical Note:
  Data source:
  - Original source: PostgreSQL (diabetes_dataset)
  - Current pipeline uses CSV snapshot for reproducibility
All code has been saved on github before changes in January, however due to technical issues database and storage has been deleted during reinstalling OS. Temproraly I will be using CSV files in file 3_Model_w_Sklearn.ipynb

---

## 🧬 Feature Description

The dataset includes multiple feature groups:

- **Demographics:** `age`, `gender`, `ethnicity`, `education_level`, `income_level`
- **Lifestyle factors:** `smoking_status`, `alcohol_consumption_per_week`, `physical_activity_minutes_per_week`, `diet_score`, `sleep_hours_per_day`, `screen_time_hours_per_day`
- **Medical history:** `family_history_diabetes`, `hypertension_history`, `cardiovascular_history`
- **Clinical indicators:** `bmi`, `waist_to_hip_ratio`, `blood_pressure`, `cholesterol`, `triglycerides`, `glucose_fasting`, `hba1c`, `insulin_level`
- **Outcome variables:** `diabetes_risk_score`, `diabetes_stage`, `diagnosed_diabetes`

---

## 🧠 Example Use Cases

- Predicting diabetes onset based on lifestyle and medical factors
- Visualizing BMI, glucose, and age correlations
- Building dashboards for risk stratification
- Learning and working with real world data in medicine

## ⚠️ Explanations and Errors

For additional explanations about dataset and errors that have occured, please proceed by this link: [Explanation file](sql_load/Explanation.md)

P.S : for now it is only problem with data types and creation of tables.

## 🛠️ Tools Used

### **Python libraries**

- Pandas
- NumPy
- Matplotlib
- Seaborn
- SciPy
- Scikit-learn

### **Database**

- PostgreSQL
- pgAdmin 4

### **Environment**

- Jupyter Notebook
- Visual Studio Code

## 🧹 Data Preparation and Cleanup

The dataset is already clean and contains:

- No missing values
- No malformed rows

We will make future fixes we need in other sections.

## Import Data

```python
# Imports
from scipy.stats import chi2_contingency, ttest_ind, mannwhitneyu
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# read and save into DF
diabetes_table_df = pd.read_sql(
  'diabetes_dataset',
  'postgresql+pg8000://postgres:S10921234sa@localhost:5432/tul_project'
)
```

## First Impression of Dataset

In this section we will make some common analysis to take a closer look and understand basics in the dataset, to check and compare it with documentation on Kaggle.

```python
print(diabetes_table_df.shape) # rows * columans
print(diabetes_table_df.sample(5)) # example of data

diabetes_table_df.info() # datatpes we will work with + count
diabetes_table_df.describe() # count, min, max, median...

diabetes_table_df['diagnosed_diabetes'].replace({1.0: 'Diabetes Diagnosed', 0.0: 'Not Diagnosed'}).value_counts()

# finding any NaN / null values
diabetes_table_df.isna().any() # as said in documentation, there are no NaN values.
```

## General Analysis and Visualization

Here will be once again a general analysis to check on possible problems and visualize data distributions.

```python
report = pd.DataFrame({
  "Data Type": diabetes_table_df.dtypes,
  "Missing Values": diabetes_table_df.isnull().sum(),
  "Missing %": round(diabetes_table_df.isnull().sum() / len(diabetes_table_df) * 100, 2),
  "Unique Values": diabetes_table_df.nunique()
})

report["Column Type"] = report["Data Type"].apply(
  lambda x: "Numeric" if pd.api.types.is_numeric_dtype(x)
  else "Categorical" if pd.api.types.is_string_dtype(x)
  else "Other"
)

duplicates = diabetes_table_df.duplicated().sum()
summary_row = pd.DataFrame({
  "Data Type": ["-"],
  "Missing Values": ["-"],
  "Missing %": ["-"],
  "Unique Values": ["-"],
  "Column Type": ["-"]
}, index=["Duplicated Rows = " + str(duplicates)])

report = pd.concat([report, summary_row])

report
```

### Visualization:

```python
def eda_visuals(diabetes_table_df, corr_method = 'spearman'):
  """
  Generate visualization plots for EDA:
  - Distributions (histograms with KDE) for numerical columns
  - Pie charts for categorical columns
  """
  numerical_cols = diabetes_table_df.select_dtypes(include=['int64', 'float64']).columns.tolist()
  categorical_cols = diabetes_table_df.select_dtypes(include=['object', 'category']).columns

  id_cols = 'patient_id'
  numerical_cols = [col for col in numerical_cols if col not in id_cols]


  palette = sns.color_palette("husl", len(numerical_cols))
  # Distributions
  plt.figure(figsize=(25, 15))
  for i, col in enumerate(numerical_cols, 1):
    plt.subplot(6, 6, i)
    sns.histplot(diabetes_table_df[col], kde=True, color=palette[i-1], bins=30)
    plt.title(f'Distribution of {col}')
  plt.tight_layout()
  plt.show()
  # Pie Charts
  if len(categorical_cols) > 0:
    plt.figure(figsize=(20, 14))
    for i, col in enumerate(categorical_cols, 1):
      plt.subplot(3, 3, i)

      # Calculate category proportions
      value_counts = diabetes_table_df[col].value_counts(normalize=True) * 100

      # small segments (<1%) into 'others'
      small_segments = value_counts[value_counts < 1].sum()
      value_counts = value_counts[value_counts >= 1]
      if small_segments > 0:
        value_counts.loc['Others'] = small_segments

      # Plot pie chart
      value_counts.plot.pie(
        autopct='%1.1f%%',
        startangle=90,
        cmap='tab20',
        wedgeprops={'edgecolor': 'white'},
        textprops={'fontsize': 10}
      )

      plt.title(f'{col.replace("_", " ").title()}', fontsize=12, fontweight='bold')
      plt.ylabel('')

    plt.tight_layout()
    plt.show()

# Call function
eda_visuals(diabetes_table_df)
```

### Results

![General Distributions of Numeric Columns](../codes/images/distributions_general.png)
![Piechart Visualization of Categorical Columuns](..\codes\images\piecharts_general.png)

## Correlation

We would wish to also know how important each column is. How dependent it is to another one, for one of our future goals.

```python
# excluded cols

exclude_cols = ['patient_id']

# calcutation of corr for numeric cols
numeric_cols = [col for col in diabetes_table_df.select_dtypes(include=['int64', 'float64']).columns if col not in exclude_cols]
corr = diabetes_table_df[numeric_cols].corr(method='spearman')
# create a mask using numpy's triu function
# mask = np.triu(np.ones_like(corr, dtype=bool))

# heatmap
plt.figure(figsize=(20, 16))
sns.heatmap(
    corr,
    annot=True,
    fmt=".2f",
    cmap="mako",
    center=0,
    linewidths=0.5
   # mask = mask
)
plt.title("Spearman Correlation Heatmap (Numeric Features, Excluding ID & Target)", fontsize=14)
plt.tight_layout()
plt.show()

```

![Correlation Heatmap](..\codes\images\corr_heatmap_1.png)

## Statistical Tests

Features:

- Chi-square test for categorical vs target
- T-test / Mann-Whitney U test for numerical vs target
- Returns a DataFrame with p-values
- Generates barplot showing p-values for all features

Inspired by: https://www.kaggle.com/code/mohankrishnathalla/diabetes-dataset-analysis-eda-ml-and-deep-learn?scriptVersionId=263211549&cellId=11

```python
def feature_significance_tests(df, target_col="diagnosed_diabetes", use_mannwhitney=True):
    """
    Perform statistical tests to evaluate feature importance vs target.
    - Chi-square for categorical features
    - T-test or Mann-Whitney U for numeric features
    Returns: DataFrame with p-values for each feature
    """
    exclude_cols = ['patient_id']
    results = []

    # Separate column types
    categorical_cols = df.select_dtypes(include=["object", "category"]).columns.drop(target_col, errors="ignore")
    numeric_cols = [col for col in df.select_dtypes(include=["int64", "float64"]).columns if col not in exclude_cols + [target_col]]


    # Chi-square for categorical features
    for col in categorical_cols:
        try:
            contingency = pd.crosstab(df[col], df[target_col])
            if contingency.shape[0] > 1 and contingency.shape[1] > 1:
                chi2, p, dof, expected = chi2_contingency(contingency)
                results.append({
                    "Feature": col,
                    "Test": "Chi-square",
                    "p-value": p,
                    "Significant": "Yes ✅" if p < 0.05 else "No ❌"
                })
        except Exception as e:
            print(f"⚠️ Skipping {col} due to error: {e}")

    # T-test or Mann–Whitney U for numeric features
    for col in numeric_cols:
        group1 = df[df[target_col] == 0][col].dropna()
        group2 = df[df[target_col] == 1][col].dropna()
        if len(group1) > 1 and len(group2) > 1:
            if use_mannwhitney:
                stat, p = mannwhitneyu(group1, group2, alternative="two-sided")
                test_name = "Mann-Whitney U"
            else:
                stat, p = ttest_ind(group1, group2, equal_var=False)
                test_name = "T-test"

            results.append({
                "Feature": col,
                "Test": test_name,
                "p-value": p,
                "Significant": "Yes ✅" if p < 0.05 else "No ❌"
            })

    # Convert to DataFrame
    results_df = pd.DataFrame(results, columns=["Feature", "Test", "p-value", "Significant"]).sort_values("p-value")

    # Visualization
    plt.figure(figsize=(10, 6))
    sns.barplot(
        data=results_df,
        x="p-value",
        y="Feature",
        hue="Test",
        dodge=True,
        palette="viridis"
    )
    plt.axvline(0.05, color="red", linestyle="--", label="Significance Level (0.05)")
    plt.title("Feature Significance (p-values)", fontsize=14)
    plt.legend()
    plt.tight_layout()
    plt.show()

    return results_df
```

```python
results_df = feature_significance_tests(diabetes_table_df, target_col="diagnosed_diabetes")
results_df
```

### Result:

![Horizontal bar chart of feature p-values (Mann‑Whitney U and Chi‑square) with a red dashed line at p = 0.05; bars left of the line indicate features significantly associated with diagnosed diabetes.](..\codes\images\stat_tests.png)

| Feature                            | Test           |       p-value | Significant |
| ---------------------------------- | -------------- | ------------: | ----------- |
| diabetes_risk_score                | Mann-Whitney U |  0.000000e+00 | Yes ✅      |
| glucose_postprandial               | Mann-Whitney U |  0.000000e+00 | Yes ✅      |
| glucose_fasting                    | Mann-Whitney U |  0.000000e+00 | Yes ✅      |
| hba1c                              | Mann-Whitney U |  0.000000e+00 | Yes ✅      |
| family_history_diabetes            | Mann-Whitney U |  0.000000e+00 | Yes ✅      |
| diabetes_stage                     | Chi-square     |  0.000000e+00 | Yes ✅      |
| age                                | Mann-Whitney U |  0.000000e+00 | Yes ✅      |
| bmi                                | Mann-Whitney U | 5.163790e-200 | Yes ✅      |
| physical_activity_minutes_per_week | Mann-Whitney U | 1.235444e-198 | Yes ✅      |
| systolic_bp                        | Mann-Whitney U | 1.242549e-194 | Yes ✅      |
| waist_to_hip_ratio                 | Mann-Whitney U | 5.977050e-133 | Yes ✅      |
| ldl_cholesterol                    | Mann-Whitney U |  6.875567e-97 | Yes ✅      |
| insulin_level                      | Mann-Whitney U |  1.471969e-72 | Yes ✅      |
| cholesterol_total                  | Mann-Whitney U |  1.638759e-72 | Yes ✅      |
| triglycerides                      | Mann-Whitney U |  4.095149e-69 | Yes ✅      |
| hdl_cholesterol                    | Mann-Whitney U |  4.034691e-60 | Yes ✅      |
| diet_score                         | Mann-Whitney U |  8.810887e-45 | Yes ✅      |
| diastolic_bp                       | Mann-Whitney U |  6.425045e-28 | Yes ✅      |
| cardiovascular_history             | Mann-Whitney U |  4.452348e-21 | Yes ✅      |
| hypertension_history               | Mann-Whitney U |  3.207975e-18 | Yes ✅      |
| heart_rate                         | Mann-Whitney U |  3.350363e-12 | Yes ✅      |
| screen_time_hours_per_day          | Mann-Whitney U |  5.706269e-09 | Yes ✅      |
| gender                             | Chi-square     |  9.880537e-02 | No ❌       |
| ethnicity                          | Chi-square     |  3.211829e-01 | No ❌       |
| education_level                    | Chi-square     |  3.400828e-01 | No ❌       |
| income_level                       | Chi-square     |  3.554184e-01 | No ❌       |
| employment_status                  | Chi-square     |  3.892287e-01 | No ❌       |
| alcohol_consumption_per_week       | Mann-Whitney U |  5.542890e-01 | No ❌       |
| sleep_hours_per_day                | Mann-Whitney U |  8.909252e-01 | No ❌       |
| smoking_status                     | Chi-square     |  9.272422e-01 | No ❌       |

## Solving Questions:

1. Habits and Lifestyle
2. Medical History
3. Analytic Cut
4. Gestational diabetes
5. Cholesterol Trend
6. Diabetes Risk by Age Groups
7. Combinations(gender + smoke + history + age) \* rename and unite with number 6 i quess???
8. Unique Cases

View this for more details and steps:
[2_Analysis.ipynb](..\codes\analysis\2_Analysis.ipynb)

## Habits and Lifestyle

Here we will be looking first into patients' physical activity and diet score to identify if those had an affect on BMI. This is not the least thing to look into, since there is a chance overweight, does affect diabetes risk.

```python
q25_pa = diabetes_table_df['physical_activity_minutes_per_week'].quantile(0.25)
q75_pa = diabetes_table_df['physical_activity_minutes_per_week'].quantile(0.75)

def activity_level(minutes):
  if minutes < q25_pa:
    return 'Low'
  elif minutes > q75_pa:
    return 'High'
  else:
    return 'Medium'

diabetes_table_df['activity_level'] = diabetes_table_df['physical_activity_minutes_per_week'].apply(activity_level)

q25_diet = diabetes_table_df['diet_score'].quantile(0.25)
q75_diet = diabetes_table_df['diet_score'].quantile(0.75)

def diet_level(score):
  if score < q25_diet:
    return 'Low'
  elif score > q75_diet:
    return 'High'
  else:
    return 'Medium'

diabetes_table_df['diet_level'] = diabetes_table_df['diet_score'].apply(diet_level)

# ------------------------------
# BMI vs Physical Activity + Diet Level
# ------------------------------

# group by 2 factors
combo_bmi = (
  diabetes_table_df.groupby(['activity_level', 'diet_level'])['bmi']
  .mean()
  .reset_index()
)

# add for each group
combo_counts = (
  diabetes_table_df.groupby(['activity_level', 'diet_level'])['bmi']
  .count()
  .reset_index()
  .rename(columns={'bmi': 'count'})
)

combo_bmi = combo_bmi.merge(combo_counts, on=['activity_level', 'diet_level'])

# sort
order_pa = ['Low', 'Medium', 'High']
order_diet = ['Low', 'Medium', 'High']

# plot
plt.figure(figsize=(10, 6))
plot = sns.barplot(
  data=combo_bmi,
  x='activity_level',
  y='bmi',
  hue='diet_level',
  hue_order=order_diet,
  order=order_pa,
  palette='viridis'
)


plt.title('Average BMI by Combined Physical Activity and Diet Level')
plt.xlabel('Physical Activity Level')
plt.ylabel('Average BMI')
plt.legend(title='Diet Level')
plt.tight_layout()
plt.show()
```

![](../codes/images/2_Analysis/bmi.png)

## Medical History

Among many problems, there is history of diabetes, hypertension and cardiovascular in family of the patient.

```python
# new df with all numbers and name it to access in plot.
percentages_df_illness = (
  diabetes_table_df[['family_history_diabetes', 'hypertension_history', 'cardiovascular_history']]
  .value_counts(normalize=True)
  .to_frame(name='percentage')
  .reset_index()
)

percentages_df_illness['percentage'] = percentages_df_illness['percentage'] * 100

# create combinqations.
percentages_df_illness['combination'] = (
  'FH=' + percentages_df_illness['family_history_diabetes'].astype(str) +
  ' | HTN=' + percentages_df_illness['hypertension_history'].astype(str) +
  ' | CV=' + percentages_df_illness['cardiovascular_history'].astype(str)
)

# plot
plt.figure(figsize=(10, 5))
sns.barplot(data=percentages_df_illness, x='combination', y='percentage', palette='viridis', hue='combination', legend=False)
plt.xticks(rotation=45, ha='right')
plt.ylabel('Percentage (%)')
plt.title('Distribution of Family / Hypertension / Cardiovascular Combinations')
plt.tight_layout()
plt.show()
```

- FH - diabetes
- HTN - hypertension
- CV - cardiovascular

![](..\codes\images\2_Analysis\family_history.png)

## Analytic Cut

In here we would set a specific rule and find out 2 things:

- Diabetes cases based of age groups. Count and percentage of ill patients in each group.
- Dependencies between diabetes, bmi and fasting glucose level.

```python
age_groups = [0, 19, 29, 39, 49, 59, 69, 79, 89, diabetes_table_df['age'].max()]
labels = ['<20', '20-29', '30–39', '40–49', '50–59', '60–69', '70–79', '80-89', '90+']
diabetes_table_df['age_group'] = pd.cut(diabetes_table_df['age'], bins=age_groups, labels=labels)

age_diabetes = (
  diabetes_table_df.groupby('age_group')['diagnosed_diabetes']
  .agg(['mean', 'count', 'sum'])
  .reset_index()
)

age_diabetes['percentage_diagnosed'] = age_diabetes['mean'] * 100

plt.figure(figsize=(12, 8))
sns.barplot(
  data=age_diabetes,
  x='age_group',
  y='percentage_diagnosed',
  palette='flare'
)

for i, row in age_diabetes.iterrows():
  plt.text(
    i, row['percentage_diagnosed'] + 0.5,
    f"{row['percentage_diagnosed']:.1f}%\n({int(row['sum'])})",
    ha='center', fontweight='bold'
  )

plt.title('Diabetes Diagnosis Rate by Age Group')
plt.xlabel('Age Group')
plt.ylabel('Diagnosed Diabetes (%)')
plt.tight_layout()
plt.show()


# BMI x Glucose

plt.figure(figsize=(10, 6))
sns.scatterplot(
  data=diabetes_table_df,
  x='bmi',
  y='glucose_fasting',
  hue='diagnosed_diabetes',
  palette={0.0: 'steelblue', 1.0: 'salmon'}
)

plt.axhline(126, color='red', linestyle='--', linewidth=2)
plt.text(diabetes_table_df['bmi'].max() * 0.7, 128, 'Diabetes threshold (126 mg/dL)',
         color='black', fontweight='bold')

plt.title('BMI vs Fasting Glucose Level')
plt.xlabel('BMI')
plt.ylabel('Fasting Glucose (mg/dL)')
plt.legend(title='Diabetes Diagnosis', labels=['Diagnosed', 'Not Diagnosed'])
plt.tight_layout()
plt.show()
```

### Age Groups:

![](..\codes\images\2_Analysis\analytical_cut_age.png)

### BMI, Fasting Glucose, Diabetes dependencies:

![](..\codes\images\2_Analysis\analytical_cut_bmi-glucose.png)

## Risk score in Different Groups

Here in this section we would try to find trends and how much it depends. How much affect it does have on diabetes risk chance?

View code in [2_Analysis](../codes/analysis/2_Analysis.ipynb) section 'The Most Frequent Groups'

![](../codes/images/2_Analysis/heatmap_groups.png)
![](../codes/images/2_Analysis/trends_groups.png)

## Unique Cases

- High risk scores
- Gestational diabetes
- Diabetes Type 1

In this section we will dive a little deeper and solve a few of unique cases. In future, while creating a model, we would run into interesting results, so lets solve them here, since they are worth mentioning in the project.

### High risk score without diagnosed diabetes.

```python
high_risk_undiagnosed = diabetes_table_df[
  (diabetes_table_df['diabetes_risk_score'] > diabetes_table_df['diabetes_risk_score'].quantile(0.75)) &
  (diabetes_table_df['diagnosed_diabetes'] == 0) &
  (diabetes_table_df['diabetes_stage'] == 'No Diabetes')
].copy()

# --- test ---
print(f"Number of high-risk undiagnosed patients: {len(high_risk_undiagnosed)}")
display(high_risk_undiagnosed.head(20))
```

Number of high-risk undiagnosed patients: 402

### Gestational diabetes

```python
# filter for gestational diabetes
gestational_df = diabetes_table_df[
    (diabetes_table_df["diagnosed_diabetes"] == 1) &
    (diabetes_table_df["diabetes_stage"].str.lower() == "gestational")
]

print(f"Number of patients with gestational diabetes: {len(gestational_df)}")

# categories
categorical_cols = [
    col for col in gestational_df.select_dtypes(include=["object", "category"]).columns
    if col not in ["diabetes_stage", "patient_id"]
]

# for each category find the most common feature.
common_categories = []
for col in categorical_cols:
    most_common = gestational_df[col].mode().iloc[0]
    count = gestational_df[col].value_counts().iloc[0]
    common_categories.append({
        "Feature": col,
        "Most Common Category": most_common,
        "Count": count
    })

# list -> df
common_categories_df = pd.DataFrame(common_categories).sort_values("Count", ascending=False)

# results
print("\nThe most common categories among patients with gestational diabetes:\n")
display(common_categories_df)

# plot
plt.figure(figsize=(10, 6))
sns.barplot(
    data=common_categories_df.head(10),
    x="Count",
    y="Feature",
    hue="Most Common Category",
    dodge=False
)
plt.title("The most common categories among patients with gestational diabetes")
plt.xlabel("Num of Patients")
plt.ylabel("Categorical feature")
plt.tight_layout()
plt.show()

```

Number of patients with gestational diabetes: 158

Number of patients with gestational diabetes:
![](../codes/images/2_Analysis/gest_diabetes.png)

### Diabetes Type 1

```python
type1 = diabetes_table_df[
  (diabetes_table_df['diabetes_stage'] == 'Type 1')
].copy()

# --- test ---
print(f"Number of patients with Type 1: {len(type1)}")
display(type1.head(20))
```

```
Number of patients with Type 1: 122
```

## Building a Prediction Model

In the last section, we will try to build a prediction model based on our data and analysis we have made so far. Our goals are:

- Build a prediction model.
- Expand it if needed.
- Find the most important columns, that have the greatest value in prediction.
- Explore risk score, calculate and predict.

### First Model
In this section, we are going to build our first prediction model using the processed dataset that we have prepared in the previous step. The objective is to develop a baseline classifier that predicts whether an individual has been diagnosed with diabetes, test its performance and preprocess the data for subsequent model iterations.

Our goals for this section are:

- Prepare the data for a machine learning algorithm.

- Encode categorical features.

- Split the data into training, validation and test sets.

- Fine tune hyper-parameters for Decision Tree classifier.

- Apply pruning to avoid overfitting.

- Apply the final model and examine its predictions.

```python
# This version will include hba1c - one of the most crucial blood tests(lycated hemoglobin) meassuring average blood sugar over a few last months
# 

# remove leakage cols
drop_cols = [
    "diabetes_stage",          # leakage
    "diagnosed_diabetes",      # target
    "diabetes_risk_score"      # leakage
]

X = diabetes_table_df.drop(columns=drop_cols).copy()
y = diabetes_table_df["diagnosed_diabetes"].copy()

# label categorical
categorical_cols = X.select_dtypes(include=["object"]).columns
encoders = {}

for col in categorical_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    encoders[col] = le

print("Encoded columns:", list(categorical_cols))
```
```
Encoded columns: ['gender', 'ethnicity', 'education_level', 'income_level', 'employment_status', 'smoking_status']
```

In next steps we split data into 3 different csv files: training, test and validation files. We will skip that trivial step and get right into hyperparametrs tunning: 

```python
# hyperparams tuning
param_grid = {
    "criterion": ["gini", "entropy"],
    "max_depth": [1, 2, 4, 5, 6, 8, 10, None],
    "min_samples_split": [2, 5, 10, 20],
    "min_samples_leaf": [1, 2, 4, 8],
}

grid_search = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    param_grid,
    cv=3,
    scoring="accuracy",
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

print("\n=== Best Hyperparms ===")
print(grid_search.best_params_)

best_tree = grid_search.best_estimator_

# COST-COMPLEXITY PRUNING
path = best_tree.cost_complexity_pruning_path(X_train, y_train)
ccp_alphas = path.ccp_alphas

pruned_models = []
for ccp in ccp_alphas:
    model = DecisionTreeClassifier(
        random_state=42,
        ccp_alpha=ccp
    )
    model.fit(X_train, y_train)
    pruned_models.append(model)

train_scores = [m.score(X_train, y_train) for m in pruned_models]
test_scores = [m.score(X_test, y_test) for m in pruned_models]

best_idx = np.argmax(test_scores)
best_alpha = ccp_alphas[best_idx]
best_pruned_tree = pruned_models[best_idx]

print(f"\n ccp_alpha = {best_alpha:.6f}")
print(f"Train Accuracy = {train_scores[best_idx]:.4f}")
print(f"Test  Accuracy = {test_scores[best_idx]:.4f}")

# model
final_tree = best_pruned_tree

print("\n>>> FINAL MODEL TRAINED SUCCESSFULLY!")
print("Model is ready for validation evaluation.")
```

```
=== Best Hyperparms ===
{'criterion': 'gini', 'max_depth': 2, 'min_samples_leaf': 1, 'min_samples_split': 2}

 ccp_alpha = 0.013557
Train Accuracy = 0.9110
Test  Accuracy = 0.9109

>>> FINAL MODEL TRAINED SUCCESSFULLY!
Model is ready for validation evaluation.
```

For the next step I have written a block of code that will plot our model, confusion matrix and a sample of a few records, to compared values that we predict and that are in reality, taken from test file, model trained on train file.

![](../codes/images/3_Model/model1_plot.png)
![](../codes/images/3_Model/confusion_matrix1.png)

```
=== Sample Prediction (20 rows) ===
    expected(predicted)  real
0                     1     1
1                     0     0
2                     0     0
3                     0     0
4                     0     1
5                     0     0
6                     0     0
7                     0     0
8                     0     1
9                     1     1
10                    0     0
11                    1     1
12                    1     1
13                    0     0
14                    1     1
15                    0     0
16                    1     1
17                    0     1
18                    1     1
19                    1     1
```

Now out model is ready, however there are a few questions, for example such as, how we have got such high percentage of right predictions? Isn't this model too shallow? What is use of this model when we use hba1c(measure of average blood sugar over a few month)?

### Improves and Second Model
Okay, based on previous problem let's try to improve our model by removing additional leakage columns such as hba1c test and glucose levels(this may be a little of an overkill, but may be insigntful for another discussion.) 

```python
# second model, remove all "obvious" cols like sugar level etc.
DROP_COLS_B = [
    "diabetes_stage",
    "diabetes_risk_score",
    "diagnosed_diabetes",
    "hba1c",
    "glucose_fasting",
    "glucose_postprandial"
]

X = diabetes_table_df.drop(columns=DROP_COLS_B).copy()
y = diabetes_table_df["diagnosed_diabetes"].copy()

categorical_cols = X.select_dtypes(include=["object"]).columns
encoders_b = {}

# label encoder
for col in categorical_cols:
    le = LabelEncoder()
    X[col] = le.fit_transform(X[col])
    encoders_b[col] = le

#splits
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    random_state=42,
    shuffle=True
)

# hyperparams tuning
param_grid = {
    "criterion": ["gini", "entropy"],
    "max_depth": [2, 4, 6, 8, 10, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4],
}

grid_search = GridSearchCV(
    DecisionTreeClassifier(random_state=42),
    param_grid,
    cv=3,
    scoring="accuracy",
    n_jobs=-1
)

grid_search.fit(X_train, y_train)

best_tree_b = grid_search.best_estimator_


y_pred = best_tree_b.predict(X_test)

print("=== Model B(No Biomarkers) ===")
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

```

```
=== Model B(No Biomarkers) ===
Accuracy: 0.62276
              precision    recall  f1-score   support

           0       0.56      0.30      0.39     10084
           1       0.64      0.84      0.73     14916

    accuracy                           0.62     25000
   macro avg       0.60      0.57      0.56     25000
weighted avg       0.61      0.62      0.59     25000
```

![](../codes/images/3_Model/model2_plot.png)

As we can see our model has grown and split predictions into much more possible outcomes, comparing and choosing on a few parameters. Now the question also is, how important was each column? For such let's use `.feature_importances_`

```
=== Feature Importance - Model B ===

feature                               importance
--------------------------------------------------------
12  family_history_diabetes            0.502246
0   age                                0.239272
8   physical_activity_minutes_per_week 0.116283
15  bmi                                0.085481
24  insulin_level                      0.015454
20  cholesterol_total                  0.009227
21  hdl_cholesterol                    0.008875
10  sleep_hours_per_day                0.004764
22  ldl_cholesterol                    0.003028
9   diet_score                         0.002945
23  triglycerides                      0.002643
18  diastolic_bp                       0.002439
17  systolic_bp                        0.002115
11  screen_time_hours_per_day          0.001847
3   education_level                    0.001706
19  heart_rate                         0.001675
2   ethnicity                          0.000000
7   alcohol_consumption_per_week       0.000000
6   smoking_status                     0.000000
5   employment_status                  0.000000
4   income_level                       0.000000
1   gender                             0.000000
16  waist_to_hip_ratio                 0.000000
13  hypertension_history               0.000000
14  cardiovascular_history             0.000000
```

