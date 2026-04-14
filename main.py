# 📚 Import Libraries
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report

# 📂 Load Dataset
df = pd.read_csv("social_media_addiction.csv")

print("Columns:\n", df.columns)
print("\nFirst 5 rows:\n", df.head())

# 🧹 Drop useless column
if 'User_ID' in df.columns:
    df.drop("User_ID", axis=1, inplace=True)

# 🧠 Encode categorical columns
le = LabelEncoder()
for col in df.select_dtypes(include=['object']).columns:
    df[col] = le.fit_transform(df[col])

# 🎯 Features & Target
X = df.drop("Addiction_Level", axis=1)
y = df["Addiction_Level"]

# 📊 Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 📏 Scaling
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# 🤖 Model
model = LogisticRegression(max_iter=1000)
model.fit(X_train, y_train)

# 🔮 Prediction
y_pred = model.predict(X_test)

# 📈 Accuracy
print("\nAccuracy:", accuracy_score(y_test, y_pred))

# 📊 Report
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# 🔥 Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure()
sns.heatmap(cm, annot=True, fmt='d')
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# 📊 Feature Importance
importance = pd.Series(model.coef_[0], index=X.columns)

plt.figure(figsize=(8,6))
importance.sort_values().plot(kind="barh")
plt.title("Feature Impact on Addiction")
plt.show()

# ===============================
# 🔥 ADVANCED VISUALIZATIONS
# ===============================

# 1️⃣ Correlation Heatmap
plt.figure(figsize=(10,8))
sns.heatmap(df.corr(), annot=True, cmap="coolwarm")
plt.title("Feature Correlation Heatmap")
plt.show()

# 2️⃣ Usage Time vs Addiction
plt.figure()
sns.boxplot(x=y, y=df["Daily_Usage_Time_min"])
plt.title("Addiction vs Daily Usage Time")
plt.xlabel("Addiction Level")
plt.ylabel("Usage Time (minutes)")
plt.show()

# 3️⃣ Mental Health vs Addiction
plt.figure()
sns.boxplot(x=y, y=df["Mental_Health_Index"])
plt.title("Addiction vs Mental Health")
plt.show()

# 4️⃣ Platform vs Addiction
plt.figure()
sns.countplot(x="Platform", hue="Addiction_Level", data=df)
plt.title("Platform vs Addiction Level")
plt.xticks(rotation=30)
plt.show()

# 5️⃣ Pairplot (Very Attractive)
sns.pairplot(df, hue="Addiction_Level")
plt.show()

# 6️⃣ Target Distribution
plt.figure()
sns.countplot(x=y)
plt.title("Addiction Level Distribution")
plt.show()