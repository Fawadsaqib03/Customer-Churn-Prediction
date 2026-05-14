# Customer Churn Prediction using Machine Learning

Predicted bank customer churn using five classification models including Logistic Regression, KNN, SVM, Decision Tree, and Neural Network with manual hyperparameter tuning in Python.

---

## About the Project

Customer churn is a major problem for businesses as losing customers reduces revenue and growth. This project builds a machine learning model to predict whether a bank customer will leave or stay based on their personal and account information. By identifying customers who are likely to churn, companies can take early actions to retain them and improve customer satisfaction.

```
Dataset     :  Churn_Modelling.csv
Target      :  Exited (0 = Stayed, 1 = Churned)
Features    :  CreditScore, Geography, Gender, Age, Tenure,
               Balance, NumOfProducts, HasCrCard,
               IsActiveMember, EstimatedSalary
```

---

## Submitted By

- Awais Manzoor (SP24-BBD-026)
- Fawad Saqib (SP24-BBD-047)
- M. Haisam (SP24-BBD-096)

---

## Project Structure

```
Customer-Churn-Prediction/
│
├── Mid_Lab.ipynb                 # Main Jupyter Notebook
│
├── Step 1  →  Import Libraries and Load Dataset
├── Step 2  →  Data Cleaning
├── Step 3  →  Exploratory Data Analysis
├── Step 4  →  Data Preprocessing
├── Step 5  →  Model Training (Before Tuning)
├── Step 6  →  Manual Hyperparameter Tuning
├── Step 7  →  Performance Comparison
└── Step 8  →  Best Model and Confusion Matrix
```

---

## Step by Step Breakdown

**Step 1: Data Cleaning**
Irrelevant columns like RowNumber, CustomerId, and Surname were dropped as they do not help with prediction. Missing values were checked and no null values were found.

**Step 2: Exploratory Data Analysis**
A pie chart showed the target variable is imbalanced with more customers staying than leaving. Box plots revealed that the Age feature had outliers which were treated using the IQR clipping method. Count plots showed more customers from France, a balanced gender split, most customers having credit cards, and slightly more active members. Churn patterns were analyzed through box plots for each numerical feature against the Exited column.

Key findings from EDA:
- Older customers are more likely to churn
- Customers with higher account balance tend to churn more
- Credit score and estimated salary do not strongly predict churn
- Active members are less likely to churn
- A correlation heatmap confirmed Age has the strongest positive correlation with churn

**Step 3: Data Preprocessing**
Geography and Gender were converted to numerical values using one-hot encoding with drop_first to avoid the dummy variable trap. Data was split into 80% training and 20% testing. All features were scaled using StandardScaler so no single feature dominates the model.

**Step 4: Model Training (Before Tuning)**
Five classification models were trained with default settings to establish a baseline performance.

- Logistic Regression
- K-Nearest Neighbors (K=3)
- Support Vector Machine (RBF kernel)
- Decision Tree (max_depth=3)
- Neural Network (1 hidden layer, 50 neurons)

**Step 5: Manual Hyperparameter Tuning**
Each model was manually tuned to improve performance.

- Logistic Regression: C changed to 0.5, max_iter increased to 200
- KNN: K increased from 3 to 7 for better generalization
- SVM: C set to 10 and gamma set to 0.01 for better accuracy
- Decision Tree: max_depth increased from 3 to 6 for better learning
- Neural Network: neurons increased to 100, iterations to 500, and a custom threshold of 0.35 was applied to improve recall

**Step 6: Performance Comparison**
All models were evaluated and compared using Accuracy, Precision, Recall, and F1-score.

**Step 7: Best Model**
The Tuned Neural Network ranked first after sorting all models by F1-score.

```
Best Model   :  Neural Network (Tuned)
Accuracy     :  86.10%
F1-Score     :  0.8531
```

**Step 8: Confusion Matrix Interpretation**

```
True Negatives  (1447)  →  Correctly predicted customers who stayed
True Positives   (246)  →  Correctly predicted customers who churned
False Positives  (160)  →  Predicted churn but customer actually stayed
False Negatives  (147)  →  Predicted stay but customer actually churned
```

The model performs well at identifying customers who stay but misses some actual churn cases which is the most important error to minimize in a business context.

---

## Technologies Used

- Python 3
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn

---

## Model Comparison Summary

| Model | Tuned | Accuracy | F1-Score |
|---|---|---|---|
| Logistic Regression | No / Yes | Baseline | Lower |
| KNN | No / Yes | Moderate | Moderate |
| SVM | No / Yes | Good | Good |
| Decision Tree | No / Yes | Moderate | Moderate |
| Neural Network | No / Yes | **86.10%** | **0.8531** |

---

## 🚀 How to Run

1. Clone the repository:
   ```bash
   git clone https://github.com/your-username/Customer-Churn-Prediction.git
   ```

2. Install required libraries:
   ```bash
   pip install pandas numpy matplotlib seaborn scikit-learn
   ```

3. Open the notebook:
   ```bash
   jupyter notebookCustomer Churn Prediction using Machine Learning.ipynb
   ```

4. Run all cells from top to bottom.

---

## 📝 License

This project is intended for **academic and non-commercial use only**.

---

## 📧 Author

**Fawad Saqib**
💬 Reach out via GitHub for feedback or collaboration!
