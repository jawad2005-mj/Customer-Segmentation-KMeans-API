from fastapi import FastAPI
from pydantic import BaseModel
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.tree import DecisionTreeClassifier
import kagglehub
import os

# 1. API APP CREATE KARNA
app = FastAPI(
    title="Customer Segmentation API",
    description="Send Age and Income, get Customer Profile",
    version="1.0"
)

# ==========================================
# MODEL TRAINING (Startup par chalega)
# ==========================================
print("⏳ Model Training Started... Please Wait")

# A. Data Load
path = kagglehub.dataset_download("vjchoudhary7/customer-segmentation-tutorial-in-python")
csv_path = os.path.join(path, "Mall_Customers.csv")
Customer = pd.read_csv(csv_path)

# B. Clustering (K-Means) - Labels create karne ke liye
X_features = Customer.iloc[:, [2, 3, 4]].values 
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_features)

kmeans = KMeans(n_clusters=5, init='k-means++', random_state=42)
Customer['Cluster'] = kmeans.fit_predict(X_scaled)

# C. Prediction Model (Decision Tree)
# Hum chahte hain API sirf Age aur Income maange (Score nahi)
X_train = Customer[['Age', 'Annual Income (k$)']]
y_train = Customer['Cluster']

dt_model = DecisionTreeClassifier(max_depth=5, random_state=42)
dt_model.fit(X_train, y_train)

# D. Business Logic (Profile Names)
cluster_summ = Customer.groupby('Cluster')[['Annual Income (k$)', 'Spending Score (1-100)']].mean()

def get_profile_name(cluster_id):
    income = cluster_summ.loc[cluster_id, 'Annual Income (k$)']
    score = cluster_summ.loc[cluster_id, 'Spending Score (1-100)']
    
    if income > 70 and score > 60: return "Big Spenders (Target Audience)"
    if income > 70 and score < 40: return "Savers (Careful with Money)"
    if income < 40 and score > 60: return "Impulsive (Spends easily)"
    if income < 40 and score < 40: return "Sensible (Frugal)"
    return "Standard (Middle Class)"

print("✅ API is Ready!")

# ==========================================
# INPUT SCHEMA (Data Validation)
# ==========================================
# Hum bata rahe hain ke API ko kaisa data milega
class CustomerInput(BaseModel):
    age: int
    income: float

# ==========================================
# API ENDPOINTS (Routes)
# ==========================================

@app.get("/")
def home():
    return {"message": "Welcome to Customer Segmentation API. Go to /docs to test it."}

@app.post("/predict")
def predict_segment(data: CustomerInput):
    # 1. User ka data receive karna
    user_data = pd.DataFrame([[data.age, data.income]], columns=['Age', 'Annual Income (k$)'])
    
    # 2. Prediction
    cluster_id = dt_model.predict(user_data)[0]
    
    # 3. Profile Name
    profile = get_profile_name(cluster_id)
    
    # 4. JSON Response return karna
    return {
        "status": "success",
        "customer_age": data.age,
        "customer_income": data.income,
        "cluster_group": int(cluster_id),
        "profile_type": profile,
        "marketing_advice": "Send premium offers" if "Target" in profile else "Send discount coupons"
    }
if __name__ == "__main__":
    import uvicorn
    # Yeh line khud server start kar degi
    uvicorn.run(app, host="127.0.0.1", port=8000)