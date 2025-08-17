"""
TASK 1: Classification with Multiple Algorithms

Requirements:
- Datasets: Titanic, Fake News, Breast Cancer
- Algorithms: Logistic Regression, SVM, KNN, Decision Tree, Random Forest, Naive Bayes
- Preprocessing: Handle missing values, normalization, encoding
- Train, test, and evaluate all algorithms
- Compare results: Accuracy, Precision, Recall, F1-score, Confusion Matrix

"""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix, classification_report
from sklearn.feature_extraction.text import TfidfVectorizer
import random

# Set random seeds for reproducibility
np.random.seed(42)
random.seed(42)

# ---- Dataset loading functions ----
def load_titanic():
    # Download: https://www.kaggle.com/c/titanic/data
    df = pd.read_csv("titanic.csv")
    return df, "Survived"

def load_fake_news():
    # Download: https://www.kaggle.com/clmentbisaillon/fake-and-real-news-dataset
    df = pd.read_csv("Fake.csv")
    df['label'] = 1  # Fake
    df2 = pd.read_csv("True.csv")
    df2['label'] = 0  # Real
    df = pd.concat([df, df2], ignore_index=True)
    return df, "label"

def load_breast_cancer():
    # Download: https://archive.ics.uci.edu/ml/datasets/Breast+Cancer+Wisconsin+Diagnostic
    df = pd.read_csv("data.csv")
    df['diagnosis'] = df['diagnosis'].map({'M':1, 'B':0})
    return df, "diagnosis"

# ---- Preprocessing ----
def preprocess_titanic(df):
    # Select relevant columns
    df = df[["Survived","Pclass","Sex","Age","SibSp","Parch","Fare","Embarked"]]
    # Handle missing values
    df["Age"].fillna(df["Age"].median(), inplace=True)
    df["Embarked"].fillna(df["Embarked"].mode()[0], inplace=True)
    # Encode categorical variables
    df["Sex"] = LabelEncoder().fit_transform(df["Sex"])
    df["Embarked"] = LabelEncoder().fit_transform(df["Embarked"])
    X = df.drop("Survived",axis=1)
    y = df["Survived"]
    # Normalization
    X = StandardScaler().fit_transform(X)
    return X, y

def preprocess_fake_news(df):
    # Use TF-IDF on 'title' and 'text' columns, fill missing with empty string
    df["title"] = df["title"].fillna("")
    df["text"] = df["text"].fillna("")
    df["combined"] = df["title"] + " " + df["text"]
    X = TfidfVectorizer(max_features=1000, stop_words='english').fit_transform(df["combined"]).toarray()
    y = df["label"]
    return X, y

def preprocess_breast_cancer(df):
    df = df.drop(['id','Unnamed: 32'],axis=1,errors='ignore')
    X = df.drop("diagnosis",axis=1)
    y = df["diagnosis"]
    X = StandardScaler().fit_transform(X)
    return X, y

# ---- Model Training & Evaluation ----
def train_and_eval(X, y, dataset_name):
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000),
        "SVM": SVC(probability=True),
        "KNN": KNeighborsClassifier(),
        "Decision Tree": DecisionTreeClassifier(),
        "Random Forest": RandomForestClassifier(),
        "Naive Bayes": GaussianNB()
    }
    print(f"\n===== {dataset_name.upper()} RESULTS =====")
    results = []
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, average='weighted', zero_division=0)
        rec = recall_score(y_test, y_pred, average='weighted', zero_division=0)
        f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
        cm = confusion_matrix(y_test, y_pred)
        print(f"\n{name}:")
        print(f" Accuracy: {acc:.4f} | Precision: {prec:.4f} | Recall: {rec:.4f} | F1: {f1:.4f}")
        print(" Confusion Matrix:\n", cm)
        print(classification_report(y_test, y_pred, zero_division=0))
        results.append([name, acc, prec, rec, f1])
    # Print summary
    print("\nSummary Table:")
    print(pd.DataFrame(results, columns=["Model","Accuracy","Precision","Recall","F1"]))
    print("="*40)

if __name__ == "__main__":
    # Titanic
    titanic_df, titanic_target = load_titanic()
    X, y = preprocess_titanic(titanic_df)
    train_and_eval(X, y, "Titanic")

    # Fake News
    fake_df, fake_target = load_fake_news()
    X, y = preprocess_fake_news(fake_df)
    train_and_eval(X, y, "Fake News")

    # Breast Cancer
    bc_df, bc_target = load_breast_cancer()
    X, y = preprocess_breast_cancer(bc_df)
    train_and_eval(X, y, "Breast Cancer")