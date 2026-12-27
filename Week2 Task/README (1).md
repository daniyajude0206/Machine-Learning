# Machine-Learning
# Customer Churn Prediction Using Machine Learning

## 1. Project Overview

This project focuses on predicting customer churn using Machine Learning.

Customer churn means when a customer stops using the services of a company. In this project, we use the Telco Customer Churn dataset to predict whether a customer will leave the company or continue using its services.

The project uses Logistic Regression, a supervised machine learning algorithm, to perform customer churn classification.

## 2. Dataset Description

- **Dataset Name:** Telco Customer Churn
- **Total Records:** 7,043
- **Total Columns:** 21
- **Target Variable:** Churn
- **Input Features:** Tenure, MonthlyCharges, TotalCharges, Contract, InternetService, PaymentMethod.

The dataset contains customer information, service details, payment methods, and churn status.

## 3. Technologies and Libraries Used

- Python
- Pandas
- Scikit-learn
- Google Colab

### Libraries

| Library | Purpose |
|---|---|
| Pandas | Data loading and manipulation |
| Train Test Split | Splitting training and testing data |
| StandardScaler | Feature standardization |
| Logistic Regression | Building the classification model |
| Accuracy Score | Evaluating model accuracy |
| Confusion Matrix | Evaluating prediction results |

---

## 4. Project Implementation with Code Explanation

### Step 1: Import Libraries

**Code:**

```python
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
```

**Explanation:**

- `pandas`: Used to load and manipulate the dataset.
- `train_test_split`: Divides the dataset into training and testing data.
- `StandardScaler`: Standardizes numerical features.
- `LogisticRegression`: Creates the machine learning classification model.
- `accuracy_score`: Calculates the accuracy of the model.
- `confusion_matrix`: Shows the correct and incorrect predictions.

### Step 2: Load the Dataset

**Code:**

```python
df = pd.read_csv("WA_Fn-UseC_-Telco-Customer-Churn.csv")

print(df.head())
```

**Explanation:**

- `pd.read_csv()` loads the CSV dataset into a Pandas DataFrame.
- `df` stores the dataset.
- `df.head()` displays the first five rows of the dataset.

### Step 3: Select Input Features

**Code:**

```python
X = df[['tenure', 'MonthlyCharges', 'TotalCharges',
        'Contract', 'InternetService', 'PaymentMethod']]
```

**Explanation:**

- `X` represents the input features.
- These features contain customer information used to predict churn.
- We select six important columns from the dataset.

### Step 4: Select Target Variable

**Code:**

```python
y = df['Churn'].map({'Yes': 1, 'No': 0})
```

**Explanation:**

- `y` represents the target variable.
- The target variable is `Churn`.
- Yes is converted into 1.
- No is converted into 0.

This conversion changes categorical values into numerical values for machine learning.

### Step 5: Convert TotalCharges into Numeric Values

**Code:**

```python
X = X.copy()

X['TotalCharges'] = pd.to_numeric(
    X['TotalCharges'], errors='coerce'
)
```

**Explanation:**

- `X.copy()` creates a copy of the selected input features.
- `pd.to_numeric()` converts TotalCharges into numeric values.
- `errors='coerce'` converts invalid values into missing values (NaN).

This step helps prepare the data for machine learning.

### Step 6: Fill Missing Values

**Code:**

```python
X = X.fillna(X.median(numeric_only=True))
```

**Explanation:**

- `fillna()` is used to handle missing values.
- `median()` calculates the middle value of numerical columns.
- Missing numerical values are replaced with their respective median values.

This helps prevent missing data from causing problems during model training.

### Step 7: Convert Categorical Data into Numerical Data

**Code:**

```python
X = pd.get_dummies(X, drop_first=True, dtype=int)
```

**Explanation:**

- `pd.get_dummies()` converts categorical data into numerical columns.
- `drop_first=True` removes the first category to avoid redundant columns.
- `dtype=int` stores the encoded values as integers.

This process is called One-Hot Encoding.

### Step 8: Split the Dataset

**Code:**

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
```

**Explanation:**

- `train_test_split()` divides the dataset into training and testing data.
- `X_train` contains input features for training.
- `X_test` contains input features for testing.
- `y_train` contains target values for training.
- `y_test` contains target values for testing.
- `test_size=0.2` assigns 20% of the data for testing and 80% for training.
- `random_state=42` ensures reproducible splitting.

### Step 9: Standardize the Data

**Code:**

```python
scaler = StandardScaler()

X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
```

**Explanation:**

- `StandardScaler()` creates a standardization object.
- `fit_transform()` calculates the training data's mean and standard deviation and standardizes it.
- `transform()` applies the same scaling to the testing data.

Standardization helps bring numerical features to a comparable scale.

### Step 10: Create Logistic Regression Model

**Code:**

```python
model = LogisticRegression(max_iter=1000)
```

**Explanation:**

- `LogisticRegression()` creates a classification model.
- `max_iter=1000` allows the algorithm up to 1,000 iterations to find a solution.
- The model is stored in the variable `model`.

### Step 11: Train the Model

**Code:**

```python
model.fit(X_train, y_train)
```

**Explanation:**

- `fit()` trains the machine learning model.
- `X_train` provides the input features.
- `y_train` provides the correct target values.

The model learns patterns from the training data.

### Step 12: Predict Customer Churn

**Code:**

```python
y_pred = model.predict(X_test)

print("Predicted values:")
print(y_pred[:10])
```

**Explanation:**

- `predict()` predicts the churn status using testing data.
- `X_test` provides the input data for prediction.
- `y_pred` stores the predicted results.
- `y_pred[:10]` displays the first ten predicted values.

The output contains 1 or 0, representing Yes or No.

### Step 13: Calculate Accuracy

**Code:**

```python
accuracy = accuracy_score(y_test, y_pred)

print("Accuracy:", accuracy * 100, "%")
```

**Explanation:**

- `accuracy_score()` compares actual values with predicted values.
- `y_test` contains actual results.
- `y_pred` contains predicted results.
- Multiplying by 100 converts the accuracy into a percentage.

Accuracy measures the proportion of correct predictions.

### Step 14: Display Confusion Matrix

**Code:**

```python
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))
```

**Explanation:**

- `confusion_matrix()` compares actual and predicted classifications.
- It displays correct and incorrect predictions for both classes.

The confusion matrix contains:

- True Positive (TP)
- True Negative (TN)
- False Positive (FP)
- False Negative (FN)

It helps understand the classification performance of the model.

---

## 5. Machine Learning Algorithm

**Logistic Regression**

Logistic Regression is a supervised machine learning algorithm used for classification problems.

In this project, it is used to classify customers into two categories:

- 1 – Customer will leave (Churn).
- 0 – Customer will continue using the service (No Churn).

## 6. Project Workflow

1. Import Libraries
2. Load Dataset
3. Select Input Features
4. Select Target Variable
5. Convert Data into Numeric Format
6. Handle Missing Values
7. Encode Categorical Data
8. Split Dataset
9. Standardize Data
10. Create Model
11. Train Model
12. Predict Results
13. Evaluate Model

## 7. Model Evaluation

The model is evaluated using two methods:

- **Accuracy Score:** Measures the percentage of correct predictions.
- **Confusion Matrix:** Shows the correct and incorrect classifications.

## 8. Project Files

| File Name | Description |
|---|---|
| `Week2_ML.ipynb` | Google Colab notebook containing the complete ML implementation |
| `WA_Fn-UseC_-Telco-Customer-Churn.csv` | Dataset used for the project |
| `README.md` | Project documentation and code explanations |

## 9. Conclusion

This project demonstrates the implementation of Customer Churn Prediction using Machine Learning.

By using Python, Pandas, and Scikit-learn, the project performs data preprocessing, feature selection, model training, prediction, and evaluation.

Logistic Regression is used to predict whether customers will leave or continue using the company's services.

This project helped in understanding the basic concepts of Machine Learning and practical implementation of a classification algorithm.
