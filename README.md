# Telecommunication
## Telecom Churn Prediction Project

This project predicts whether a customer is likely to **churn** (leave the telecom service) or not, based on customer data and usage patterns. The main goal is to help the company identify high-risk customers and take proactive measures.

### Workflow

1. **Data Preprocessing**
   - Checked for **null/missing values** and handled them appropriately.
   - Encoded categorical variables (e.g., `gender`, `contract type`) using **Label Encoding / One-Hot Encoding**.
   - Dropped irrelevant columns such as `customerID` that do not contribute to the prediction.
   - Scaled numerical features using **StandardScaler** to ensure all values are on a similar scale.

2. **Data Splitting**
   - Split the dataset into **training** and **testing sets** using **train_test_split**.

3. **Model Selection**
   - Applied **Logistic Regression** for classification:
     - Logistic Regression is suitable because churn prediction is a **binary classification problem**.
     - It predicts the probability of a customer churning (`Yes` or `No`).

4. **Model Evaluation**
   - Evaluated the model using metrics like:
     - **Accuracy**
     - **Precision**
     - **Recall**
     - **F1-Score**
     - **Confusion Matrix**
   - These metrics help understand the performance of the model in predicting churn correctly.

5. **Prediction on New Data**
   - The trained model can predict whether a new customer is likely to churn:
```python
import joblib

# Load trained model
model = joblib.load('logistic_regression_churn_model.pkl')

# Predict churn for new customer data
new_customer = [[age, tenure, monthly_charges, contract_type, ...]]  # replace with actual feature values
prediction = model.predict(new_customer)
print(f"Churn Prediction: {prediction[0]}")
