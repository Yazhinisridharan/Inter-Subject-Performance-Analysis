# ================================
# IMPORT LIBRARIES
# ================================
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.metrics import *

from scipy.stats import norm

# ================================
# 1. STUDENT CORRELATION MATRIX
# ================================
print("\n--- Experiment 1: Correlation Matrix ---")
data = np.random.randint(50, 100, (50, 5))
corr = np.corrcoef(data, rowvar=False)
sns.heatmap(corr, annot=True)
plt.title("Correlation Matrix")
plt.show()

# ================================
# 2. LOGISTIC REGRESSION
# ================================
print("\n--- Experiment 2: Logistic Regression ---")
df = pd.DataFrame(np.random.rand(100, 5), columns=['A','B','C','D','E'])
df['Target'] = np.random.randint(0,2,100)

X = df.drop("Target", axis=1)
y = df["Target"]

X_train, X_test, y_train, y_test = train_test_split(X,y,test_size=0.2)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

model = LogisticRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

print("Accuracy:", accuracy_score(y_test, y_pred))

# ================================
# 3. LINEAR REGRESSION
# ================================
print("\n--- Experiment 3: Linear Regression ---")
X = np.arange(50).reshape(-1,1)
y = X.flatten()*2 + np.random.randn(50)

lr = LinearRegression()
lr.fit(X,y)
plt.scatter(X,y)
plt.plot(X, lr.predict(X), color='red')
plt.title("Linear Regression")
plt.show()

# ================================
# 4. RANDOM SAMPLING
# ================================
print("\n--- Experiment 4: Sampling ---")
emp = pd.DataFrame({
    "ID": range(1,101),
    "Name": ["Emp"+str(i) for i in range(1,101)]
})
print(emp.sample(frac=0.25))

# ================================
# 5. Z-TEST
# ================================
print("\n--- Experiment 5: Z-Test ---")
sample = np.random.normal(150,10,40)
mean = np.mean(sample)
std = np.std(sample, ddof=1)

z = (mean - 140)/(std/np.sqrt(40))
critical = norm.ppf(0.95)

print("Z:", z)
print("Decision:", "Reject H0" if z>critical else "Accept H0")

# ================================
# 6. NUMPY OPERATIONS
# ================================
print("\n--- Experiment 6: NumPy Operations ---")
sales = np.random.randint(1000,3000,12)

print("Mean:", np.mean(sales))
print("Sum:", np.sum(sales))
print("Product:", np.prod(sales))

reshaped = sales.reshape(12,1)
print("Transpose:", reshaped.T)

# ================================
# 7. HANDLE NaN & CLEAN DATA
# ================================
print("\n--- Experiment 7: Data Cleaning ---")
arr = np.array([[10,20],[30,np.nan],[50,60]])

col_mean = np.nanmean(arr, axis=0)
inds = np.where(np.isnan(arr))
arr[inds] = np.take(col_mean, inds[1])

print(arr)

# ================================
# 8. FINANCIAL ANALYSIS
# ================================
print("\n--- Experiment 8: Financial Model ---")
returns = np.random.normal(0.001,0.01,(252,3))
mean_returns = np.mean(returns, axis=0)
cov = np.cov(returns,rowvar=False)

print("Returns:", mean_returns)
print("Risk:", np.sqrt(np.diag(cov)))

# ================================
# 9. STUDENT ANALYSIS
# ================================
print("\n--- Experiment 9: Student Analysis ---")
scores = np.random.randint(40,100,(10,5))

print("Average:", np.mean(scores,axis=0))
print("Pass Rate:", np.mean(scores>=60,axis=0))

# ================================
# 10. SALES ANALYSIS
# ================================
print("\n--- Experiment 10: Sales Analysis ---")
df = pd.DataFrame({
    "Quantity": np.random.randint(1,10,50),
    "Price": np.random.randint(100,500,50)
})

df["Revenue"] = df["Quantity"]*df["Price"]

print("Total Revenue:", df["Revenue"].sum())
print("Average Quantity:", df["Quantity"].mean())

sns.scatterplot(x="Price", y="Quantity", data=df)
plt.show()
