import tkinter as tk
from tkinter import ttk, messagebox
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
import seaborn as sns

# ==========================================
# BACKEND LOGIC (Aapka Training Code)
# ==========================================
# Hum wahi logic use kar rahe hain jo aapne likha tha, taake GUI ke paas model ho.

# 1. Data Setup (Simulation)
# Kyunki hum GUI file alag se chala rahe hain, hum data wapis load kar rahe hain
import kagglehub
import os
path = kagglehub.dataset_download("vjchoudhary7/customer-segmentation-tutorial-in-python")
csv_path = os.path.join(path, "Mall_Customers.csv")
Customer = pd.read_csv(csv_path)

# 2. Preprocessing
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.tree import DecisionTreeClassifier

# Features for Clustering
X_features = Customer.iloc[:, [2, 3, 4]].values  # Age, Income, Score
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X_features)

# 3. K-Means Training
kmeans = KMeans(n_clusters=5, init='k-means++', random_state=42)
y_clusters = kmeans.fit_predict(X_scaled)
Customer['Cluster'] = y_clusters

# 4. Supervised Model Training (Prediction Logic)
# Hum chahte hain sirf 'Age' aur 'Income' se predict karein (Score ki zaroorat na pade)
X_train = Customer[['Age', 'Annual Income (k$)']]
y_train = Customer['Cluster']

dt_model = DecisionTreeClassifier(max_depth=5, random_state=42)
dt_model.fit(X_train, y_train)

# 5. Business Logic (Naming Clusters)
# Hum clusters ka average nikal kar unhein naam denge
cluster_summ = Customer.groupby('Cluster')[['Annual Income (k$)', 'Spending Score (1-100)']].mean()

def get_profile_name(cluster_id):
    income = cluster_summ.loc[cluster_id, 'Annual Income (k$)']
    score = cluster_summ.loc[cluster_id, 'Spending Score (1-100)']
    
    if income > 70 and score > 60: return "Big Spenders (Target)"
    if income > 70 and score < 40: return "Savers (Careful)"
    if income < 40 and score > 60: return "Impulsive (Careless)"
    if income < 40 and score < 40: return "Sensible (Frugal)"
    return "Standard (Middle Class)"

# ==========================================
# FRONTEND GUI (Tkinter App)
# ==========================================

class CustomerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Customer Intelligence Dashboard")
        self.root.geometry("1000x600")
        self.root.configure(bg="#2C3E50") # Professional Dark Blue Grey

        # --- Header ---
        header = tk.Frame(root, bg="#1ABC9C", height=80)
        header.pack(fill="x")
        title = tk.Label(header, text="Customer Segmentation System", font=("Helvetica", 24, "bold"), bg="#1ABC9C", fg="white")
        title.pack(pady=20)

        # --- Main Layout (Left: Inputs, Right: Graph) ---
        main_frame = tk.Frame(root, bg="#2C3E50")
        main_frame.pack(fill="both", expand=True, padx=20, pady=20)

        # LEFT SIDE: INPUTS
        left_frame = tk.Frame(main_frame, bg="#34495E", width=300, relief="ridge", bd=2)
        left_frame.pack(side="left", fill="y", padx=10)

        tk.Label(left_frame, text="New Customer Data", font=("Arial", 14, "bold"), bg="#34495E", fg="#ECF0F1").pack(pady=20)

        # Input: Age
        tk.Label(left_frame, text="Age (Years):", font=("Arial", 10), bg="#34495E", fg="white").pack(anchor="w", padx=20)
        self.entry_age = tk.Entry(left_frame, font=("Arial", 12))
        self.entry_age.pack(fill="x", padx=20, pady=5)

        # Input: Income
        tk.Label(left_frame, text="Annual Income (k$):", font=("Arial", 10), bg="#34495E", fg="white").pack(anchor="w", padx=20, pady=(15,0))
        self.entry_income = tk.Entry(left_frame, font=("Arial", 12))
        self.entry_income.pack(fill="x", padx=20, pady=5)

        # Predict Button
        btn_predict = tk.Button(left_frame, text="Analyze Customer", font=("Arial", 12, "bold"), bg="#E74C3C", fg="white", 
                                command=self.predict_segment, cursor="hand2")
        btn_predict.pack(fill="x", padx=20, pady=30)

        # Result Display Area
        self.lbl_result = tk.Label(left_frame, text="Result: Waiting...", font=("Arial", 12), bg="#34495E", fg="#F1C40F", wraplength=250)
        self.lbl_result.pack(pady=10)

        # RIGHT SIDE: GRAPH
        right_frame = tk.Frame(main_frame, bg="white", relief="sunken", bd=2)
        right_frame.pack(side="right", fill="both", expand=True, padx=10)

        self.plot_initial_graph(right_frame)

    def plot_initial_graph(self, parent_frame):
        # Create Matplotlib Figure
        self.fig, self.ax = plt.subplots(figsize=(6, 5), dpi=100)
        
        # Plot Scatter (Income vs Score - Visualization ke liye best view)
        # Note: Hum X_features use kar rahe hain (Index 1=Income, Index 2=Score)
        scatter = self.ax.scatter(X_features[:, 1], X_features[:, 2], c=y_clusters, cmap='viridis', s=50, alpha=0.6)
        
        self.ax.set_title("Customer Segments (Income vs Score)")
        self.ax.set_xlabel("Annual Income (k$)")
        self.ax.set_ylabel("Spending Score (1-100)")
        self.ax.grid(True, linestyle='--', alpha=0.5)

        # Add Canvas to Tkinter
        self.canvas = FigureCanvasTkAgg(self.fig, master=parent_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

    def predict_segment(self):
        try:
            # 1. Get User Input
            age = float(self.entry_age.get())
            income = float(self.entry_income.get())

            # 2. Make Prediction using Decision Tree
            # Dataframe format mein input dena zaroori hai warnings se bachne ke liye
            input_data = pd.DataFrame([[age, income]], columns=['Age', 'Annual Income (k$)'])
            pred_cluster = dt_model.predict(input_data)[0]

            # 3. Get Business Name
            profile_name = get_profile_name(pred_cluster)

            # 4. Update Result Label
            result_text = f"Cluster: {pred_cluster}\nProfile: {profile_name.upper()}"
            self.lbl_result.config(text=result_text)

            # 5. Update Graph (Show where the user is)
            # Note: Graph Income(X) aur Score(Y) ka hai. 
            # Hamare paas Score nahi hai, toh hum Income(X) par ek vertical line dikha sakte hain
            # ya hypothetical score assume kar sakte hain visualization ke liye.
            
            self.ax.clear() # Purana graph saaf karo
            
            # Re-draw original clusters
            self.ax.scatter(X_features[:, 1], X_features[:, 2], c=y_clusters, cmap='viridis', s=50, alpha=0.3)
            
            # Highlight New User Position (Hum Income jante hain, Score unknown hai isliye line banayenge)
            self.ax.axvline(x=income, color='red', linestyle='--', linewidth=2, label=f'New User Income: {income}k')
            
            self.ax.set_title(f"Segment Identified: {profile_name}")
            self.ax.set_xlabel("Annual Income (k$)")
            self.ax.set_ylabel("Spending Score")
            self.ax.legend()
            self.ax.grid(True)
            
            self.canvas.draw() # Refresh Canvas

        except ValueError:
            messagebox.showerror("Input Error", "Please enter valid numbers for Age and Income!")

# ==========================================
# APP LAUNCHER
# ==========================================
if __name__ == "__main__":
    root = tk.Tk()
    app = CustomerApp(root)
    root.mainloop()