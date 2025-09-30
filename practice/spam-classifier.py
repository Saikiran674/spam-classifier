import pandas as pd

# Load dataset
df = pd.read_csv("/Users/saikiran/Documents/practice/classi/SMSSpamCollection", sep='\t', names=["label", "message"])

print(df.head())
print("Dataset size:", df.shape)

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import accuracy_score, classification_report

# Features & labels
X = df["message"]
y = df["label"]

# Convert text → numeric features
vectorizer = TfidfVectorizer(stop_words="english")
X = vectorizer.fit_transform(X)

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
model = MultinomialNB()
model.fit(X_train, y_train)

# Evaluate
y_pred = model.predict(X_test)
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Try custom input
msg = ["Congratulations! You won a $500 Walmart gift card"]
msg_vector = vectorizer.transform(msg)
print("Prediction:", model.predict(msg_vector)[0])

from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns
import matplotlib.pyplot as plt

# After predicting
y_pred = model.predict(X_test)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=model.classes_, yticklabels=model.classes_)
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()

# Detailed Report
print(classification_report(y_test, y_pred))
