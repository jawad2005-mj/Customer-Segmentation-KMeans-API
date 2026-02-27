# 🎯 AI-Driven Customer Segmentation System

![Python](https://img.shields.io/badge/Python-3.9%2B-blue?style=for-the-badge&logo=python)
![Machine Learning](https://img.shields.io/badge/Model-K--Means%20%7C%20Decision%20Tree-orange?style=for-the-badge)
![Backend](https://img.shields.io/badge/Backend-FastAPI-005571?style=for-the-badge&logo=fastapi)
![GUI](https://img.shields.io/badge/UI-Tkinter-blueviolet?style=for-the-badge)

> **An intelligent clustering pipeline designed to help retail and e-commerce businesses optimize their marketing strategies by grouping customers based on their purchasing behavior.**

---

## 📖 Executive Summary
Understanding the customer is the key to scalable marketing. This project takes raw retail data and applies **Unsupervised Machine Learning (K-Means Clustering)** to discover hidden patterns in customer spending. 

To make this model business-ready, it is wrapped in a **Decision Tree Classifier** to classify *new* customers in real-time. The system is fully deployed with a **FastAPI backend** and includes a **Graphical Dashboard** for marketing teams.

---

## 🚀 Key Features
* **Unsupervised Clustering:** Utilizes K-Means to identify 5 distinct customer personas (e.g., "Big Spenders", "Frugal").
* **Real-Time Classification:** A trained Decision Tree model predicts the segment of any new customer based purely on Age and Income.
* **RESTful API Endpoint:** Built with `FastAPI` to allow seamless integration with web or mobile applications (`my_api.py`).
* **Marketing Dashboard:** An interactive desktop application (`customer_dashboard.py`) built with Tkinter and Matplotlib for visual data analysis.
* **Enterprise Logging:** Implemented standard Python logging (`customer_segmentation.log`) to track pipeline execution and data loading states.

---

## 📂 Repository Structure

| File | Description |
|------|-------------|
| `Customer_Segmentation_using_K_Means_Clustering_.ipynb` | Jupyter Notebook with complete EDA, K-Means clustering, and evaluation. |
| `my_api.py` | FastAPI application serving the predictive model to external services. |
| `customer_dashboard.py` | Tkinter GUI allowing users to input customer stats and view their cluster visually. |
| `customer_segmentation.log` | Real-time log file demonstrating production-level system tracking. |

---

## ⚙️ How to Run the System

### 1. Run the Marketing Dashboard (GUI)
Launch the graphical interface to visualize the customer clusters and test new customer inputs.
```bash
python customer_dashboard.py
```

### 2. Run the FastAPI Server
Start the backend API to serve predictions.

```bash
uvicorn my_api:app --reload
```

Once running, you can test the API directly via the Swagger UI at: http://127.0.0.1:8000/docs

---

**Author:** Muhammad Jawad  
**Role:** ML Developer & Data Analyst  
**LinkedIn:** [https://www.linkedin.com/in/muhammad-jawad-92380629a/]
