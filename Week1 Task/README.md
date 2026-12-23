# Sales Prediction Using Machine Learning

## 1. Project Overview

This project uses **Machine Learning (Linear Regression)** to predict product sales using the **Sample - Superstore** dataset.

The notebook uses two numerical input features:

- `Quantity` – the number of items ordered.
- `Discount` – the discount applied to the product.

The target variable is:

- `Sales` – the sales amount to be predicted.

The project follows a basic machine learning workflow: load the dataset, select features and target, split the data, train a model, make predictions, and evaluate the model.

## 2. Project Objectives

- Load and understand a real-world sales dataset.
- Select input features and a target variable.
- Divide the data into training and testing sets.
- Train a Linear Regression model.
- Predict sales using the test data.
- Evaluate the predictions using Mean Absolute Error (MAE) and R² Score.
- Compare actual sales with predicted sales.

## 3. Dataset Information

**Dataset name:** `Sample - Superstore.csv`

The dataset contains **9,994 rows and 21 columns**. It contains order, customer, product, sales, discount, quantity, and profit information.

Some important columns are:

| Column | Description |
|---|---|
| Row ID | Unique row number |
| Order ID | Order identification number |
| Order Date | Date when the order was placed |
| Ship Date | Date when the order was shipped |
| Ship Mode | Shipping method |
| Customer ID | Customer identification number |
| Customer Name | Name of the customer |
| Segment | Customer segment |
| Country | Country of the order |
| City | City of the order |
| State | State of the order |
| Region | Sales region |
| Category | Product category |
| Sub-Category | Product sub-category |
| Product Name | Name of the product |
| Sales | Sales amount |
| Quantity | Number of items ordered |
| Discount | Discount applied |
| Profit | Profit earned |

The dataset has no missing values in the initial inspection.

### Features and Target

| Type | Column | Purpose |
|---|---|---|
| Input feature (X) | Quantity | Used to predict sales |
| Input feature (X) | Discount | Used to predict sales |
| Target (y) | Sales | Value the model predicts |

## 4. Technologies and Libraries Used

- **Python** – programming language.
- **Pandas** – reads and works with tabular data.
- **Scikit-learn** – provides machine learning tools.
- **Linear Regression** – predicts a numerical value.
- **Jupyter Notebook** – environment used to write and run the code.

## 5. Project Folder Structure

Keep the files in the following structure:

```text
Sales-Prediction-ML/
│
├── Sample - Superstore.csv
├── week1_ML.ipynb
├── README.md
└── requirements.txt
```

- `Sample - Superstore.csv` – dataset used by the project.
- `week1_ML.ipynb` – notebook containing the machine learning code.
- `README.md` – documentation explaining the project.
- `requirements.txt` – list of Python libraries required.

## 6. Installation and Setup

### Step 1: Install Python

Install Python 3 from the official website:

https://www.python.org/downloads/

During installation on Windows, select **Add Python to PATH** if that option is shown.

### Step 2: Open the project folder in the terminal

Open Command Prompt or the VS Code terminal and move into your project folder.

```bash
cd path/to/Sales-Prediction-ML
```

**Explanation:**
- `cd` means Change Directory.
- It moves the terminal into the project folder.
- Replace `path/to/Sales-Prediction-ML` with the actual location of your folder.

### Step 3: Create a virtual environment

```bash
python -m venv venv
```

**Explanation:**
- `python` runs the Python interpreter.
- `-m` tells Python to run a module.
- `venv` is Python's built-in virtual environment module.
- The final `venv` is the name of the environment folder.

A virtual environment keeps this project's installed packages separate from other Python projects.

### Step 4: Activate the virtual environment

**Windows Command Prompt:**

```bash
venv\Scripts\activate
```

**Windows PowerShell:**

```powershell
.\venv\Scripts\Activate.ps1
```

**macOS / Linux:**

```bash
source venv/bin/activate
```

**Explanation:**
- These commands activate the virtual environment.
- After activation, packages installed with `pip` are installed in this environment.
- You can usually see `(venv)` at the beginning of the terminal prompt.

### Step 5: Install the required libraries

```bash
pip install pandas scikit-learn jupyter
```

**Explanation:**
- `pip` is Python's package installer.
- `install` tells pip to install packages.
- `pandas` is used to load and process the dataset.
- `scikit-learn` provides train/test splitting, Linear Regression, and evaluation metrics.
- `jupyter` is used to open and run the notebook.

### Step 6: Start Jupyter Notebook

```bash
jupyter notebook
```

**Explanation:**
- This command starts the Jupyter Notebook server.
- It normally opens Jupyter in your web browser.
- Open `week1_ML.ipynb` and run the cells from top to bottom.

## 7. Required Libraries

The notebook imports the following libraries:

```python
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
```

**Explanation:**

- `import pandas as pd` – imports Pandas and gives it the short name `pd`.
- `train_test_split` – divides the dataset into training and testing portions.
- `LinearRegression` – creates the Linear Regression model.
- `mean_absolute_error` – calculates the average absolute difference between actual and predicted values.
- `r2_score` – measures how well the model explains variation in the target values.

## 8. Implementation: Code Explanation

### Step 1: Load the dataset

```python
df = pd.read_csv("Sample - Superstore.csv", encoding="windows-1252")
```

**Explanation:**
- `pd.read_csv()` reads a CSV file.
- `"Sample - Superstore.csv"` is the dataset filename.
- `encoding="windows-1252"` specifies the character encoding used to read this dataset.
- `df` stores the dataset as a Pandas DataFrame.

**Important:** Keep the CSV file in the same folder as the notebook when using this relative path. In the uploaded notebook, the path is `/content/Sample - Superstore.csv`, which is suitable for a Google Colab environment. When running locally, use the relative path shown above, or provide the correct full file path.

### Step 2: Display the first five rows

```python
print("First Five Rows:")
print(df.head())
```

**Explanation:**
- `print()` displays information in the output.
- `df.head()` displays the first five rows by default.
- This helps us check whether the dataset has loaded correctly.

### Step 3: Select the input features

```python
X = df[['Quantity', 'Discount']]
```

**Explanation:**
- `X` represents the input features.
- `df[['Quantity', 'Discount']]` selects the Quantity and Discount columns.
- These two columns are used by the model to predict sales.

### Step 4: Select the target variable

```python
y = df['Sales']
```

**Explanation:**
- `y` represents the target variable.
- `df['Sales']` selects the Sales column.
- The model learns to predict this value using the input features in `X`.

### Step 5: Split the dataset into training and testing sets

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=42
)

print("Training data:", X_train.shape)
print("Testing data:", X_test.shape)
```

**Explanation:**
- `train_test_split()` divides the dataset into training and testing data.
- `X` contains the input features.
- `y` contains the target values.
- `test_size=0.25` reserves 25% of the rows for testing and uses 75% for training.
- `random_state=42` makes the split reproducible, so the same split is produced when the code is run again with the same data and settings.
- `X_train` contains training input features.
- `X_test` contains testing input features.
- `y_train` contains the actual target values for training.
- `y_test` contains the actual target values for testing.
- `.shape` displays the number of rows and columns in each input dataset.

### Step 6: Create and train the Linear Regression model

```python
model = LinearRegression()
model.fit(X_train, y_train)

print("Model trained successfully!")
```

**Explanation:**
- `LinearRegression()` creates a Linear Regression model.
- `model` stores the model.
- `model.fit(X_train, y_train)` trains the model using the training features and their corresponding sales values.
- During training, the model learns a linear relationship between Quantity, Discount, and Sales.
- `print()` displays a message after training.

### Step 7: Predict sales

```python
y_pred = model.predict(X_test)
```

**Explanation:**
- `model.predict()` uses the trained model to make predictions.
- `X_test` contains the input features from the testing data.
- `y_pred` stores the predicted sales values.

### Step 8: Evaluate the model

```python
mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("\nModel Evaluation:")
print("Mean Absolute Error:", mae)
print("R2 Score:", r2)
```

**Explanation:**
- `mean_absolute_error(y_test, y_pred)` calculates the average absolute difference between actual sales and predicted sales.
- `mae` stores the MAE result. A lower MAE generally means smaller prediction errors.
- `r2_score(y_test, y_pred)` calculates the R² score.
- `r2` stores the R² result.
- R² describes how much of the variation in the target values is explained by the model on the evaluated data. A value closer to 1 generally indicates a better fit; a negative value means the model performs worse than a simple baseline that predicts the test-set mean.
- The print statements display the evaluation results.

### Step 9: Compare actual and predicted sales

```python
results = pd.DataFrame({
    'Actual Sales': y_test.values,
    'Predicted Sales': y_pred
})

print("\nActual vs Predicted Sales:")
print(results.head(10))
```

**Explanation:**
- `pd.DataFrame()` creates a new table.
- `'Actual Sales'` stores the real sales values from the test data.
- `y_test.values` gets the actual values as an array.
- `'Predicted Sales'` stores the values predicted by the model.
- `results` stores the comparison table.
- `results.head(10)` displays the first ten comparisons.

## 9. Machine Learning Workflow

```text
Load Dataset
     |
     v
Select Input Features (Quantity, Discount)
     |
     v
Select Target (Sales)
     |
     v
Split into Training and Testing Data
     |
     v
Train Linear Regression Model
     |
     v
Predict Sales
     |
     v
Evaluate Model (MAE and R²)
     |
     v
Compare Actual and Predicted Sales
```

## 10. How to Run the Project

1. Download or clone this GitHub repository.
2. Make sure the CSV dataset and notebook are in the same folder.
3. Create and activate a virtual environment.
4. Install the required libraries.
5. Open Jupyter Notebook.
6. Open `week1_ML.ipynb`.
7. Run all notebook cells from top to bottom.
8. Check the model evaluation and actual-versus-predicted output.

### Alternative: Clone the GitHub repository

After creating the repository on GitHub, copy its repository URL and run:

```bash
git clone https://github.com/your-username/your-repository-name.git
cd your-repository-name
```

**Explanation:**
- `git clone` downloads a copy of the remote repository to your computer.
- The URL should be replaced with your actual GitHub repository URL.
- `cd your-repository-name` moves the terminal into the downloaded project folder.

## 11. Git Commands to Upload the Project to GitHub

Run these commands inside the project folder after creating an empty repository on GitHub:

```bash
git init
git add .
git commit -m "Add sales prediction machine learning project"
git branch -M main
git remote add origin https://github.com/your-username/your-repository-name.git
git push -u origin main
```

**Explanation of every command:**

| Command | Explanation |
|---|---|
| `git init` | Creates a new local Git repository in the current folder. |
| `git add .` | Stages all files in the current folder for the next commit. |
| `git commit -m "..."` | Saves the staged changes as a commit with a message. |
| `git branch -M main` | Renames the current branch to `main`. |
| `git remote add origin URL` | Connects the local repository to the GitHub repository using the given URL. |
| `git push -u origin main` | Uploads the local `main` branch to GitHub and sets its upstream branch. |

Replace the example GitHub URL with your own repository URL. GitHub may ask you to authenticate before pushing.

## 12. Results

The notebook calculates and displays:

- **Mean Absolute Error (MAE):** the average absolute difference between actual and predicted sales.
- **R² Score:** a measure of how well the model explains the variation in sales.
- **Actual vs Predicted Sales:** a table showing the first ten actual and predicted sales values.

The exact numerical results are generated when the notebook is run. They are not included here because the uploaded notebook does not contain saved output values.

## 13. Conclusion

This project demonstrates a basic Machine Learning workflow using the Superstore sales dataset. A Linear Regression model is trained using Quantity and Discount to predict Sales. The model's predictions are evaluated using MAE and R² Score, and actual sales are compared with predicted sales.

This project provides practical experience with Pandas, Scikit-learn, data splitting, model training, prediction, and evaluation.

## 14. Future Improvements

- Explore additional input features that may help predict sales.
- Compare Linear Regression with other regression algorithms.
- Visualize actual sales against predicted sales.
- Perform further data analysis and feature selection.
- Tune and validate the model to improve its predictive performance.

## 15. Author

**Project:** Sales Prediction Using Machine Learning  
**Algorithm:** Linear Regression  
**Dataset:** Sample - Superstore
