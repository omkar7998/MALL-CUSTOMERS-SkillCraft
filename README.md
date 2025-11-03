# MALL-CUSTOMERS-SkillCraft
# 🧩 Customer Segmentation using K-Means Clustering

## 📘 Project Overview

This project aims to group customers of a retail store based on their **Annual Income** and **Spending Score** using the **K-Means Clustering** algorithm. The dataset used is the popular **Mall Customer Dataset**, which contains demographic and spending information for 200 customers.

By applying unsupervised learning, we can identify distinct customer groups to help businesses understand their customers’ purchasing behaviors and improve marketing strategies.

---

## 🎯 Objectives

* To analyze the customer dataset and identify meaningful patterns.
* To determine the optimal number of clusters using the **Elbow Method**.
* To apply **K-Means Clustering** and visualize customer segments.
* To interpret each cluster for business insights.

---

## 🧠 Technologies Used

* **Python 3**
* **Google Colab / Jupyter Notebook**
* **Libraries:**

  * `pandas`
  * `numpy`
  * `matplotlib`
  * `scikit-learn`

---

## 🧾 Dataset Information

**Dataset Name:** Mall_Customers.csv
**Columns:**

* `CustomerID` – Unique ID of each customer
* `Gender` – Male/Female
* `Age` – Age of the customer
* `Annual Income (k$)` – Annual income in thousands
* `Spending Score (1-100)` – Spending score assigned by the mall based on customer behavior

---

## ⚙️ Workflow

### 1. Data Loading

```python
import pandas as pd
df = pd.read_csv('Mall_Customers.csv')
```

### 2. Feature Selection

```python
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]
```

### 3. Finding Optimal Clusters (Elbow Method)

```python
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt

wcss = []
for i in range(1, 11):
    kmeans = KMeans(n_clusters=i, random_state=42)
    kmeans.fit(X)
    wcss.append(kmeans.inertia_)

plt.plot(range(1, 11), wcss, marker='o')
plt.title('Elbow Method')
plt.xlabel('Number of Clusters')
plt.ylabel('WCSS')
plt.show()
```

### 4. Apply K-Means

```python
kmeans = KMeans(n_clusters=5, random_state=42)
df['Cluster'] = kmeans.fit_predict(X)
```

### 5. Visualization

```python
plt.figure(figsize=(8,6))
plt.scatter(X['Annual Income (k$)'], X['Spending Score (1-100)'],
            c=df['Cluster'], cmap='rainbow')
plt.xlabel('Annual Income (k$)')
plt.ylabel('Spending Score (1-100)')
plt.title('Customer Segmentation using K-Means')
plt.show()
```

---

## 📊 Results & Insights

The K-Means model successfully segmented customers into **5 distinct clusters**:

| Cluster | Description                                         |
| ------- | --------------------------------------------------- |
| 0       | High Income – High Spending (Premium Shoppers)      |
| 1       | High Income – Low Spending (Careful Buyers)         |
| 2       | Moderate Income – Moderate Spending                 |
| 3       | Low Income – High Spending (Potential Growth Group) |
| 4       | Low Income – Low Spending (Budget Customers)        |

These insights can help businesses design **targeted marketing campaigns**, **improve product recommendations**, and **enhance customer retention**.

---

## 🧩 Conclusion

Through this project, we demonstrated how **unsupervised learning** using **K-Means clustering** can be applied to real-world data for **customer segmentation**. The results provide valuable business insights and showcase the practical power of machine learning in decision-making.

---

## 📁 Files Included

* `Mall_Customers.csv` – Dataset
* `KMeans_Customer_Segmentation.ipynb` – Jupyter/Colab notebook
* `README.md` – Project documentation

---

## 🧑‍💻 Author

**[Your Name]**
📍 Data Science Enthusiast | Machine Learning Learner
🔗 [LinkedIn Profile](https://linkedin.com)
📧 [your.email@example.com](mailto:your.email@example.com)
