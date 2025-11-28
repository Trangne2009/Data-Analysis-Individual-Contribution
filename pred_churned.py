import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report, roc_auc_score, roc_curve
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
import seaborn as sns
import time

# Đọc dữ liệu
df = pd.read_excel('processed_offical.xlsx')

# Mã hóa dữ liệu
categorical_columns = df.select_dtypes(include=['object', 'category']).columns
for col in categorical_columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])

# Xử lý NaN bằng trung bình của cột
df.fillna(df.mean(), inplace=True)

X = df.drop('Churned', axis=1)
y = df['Churned']

# Chia dữ liệu thành train/test set
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

def evaluate_model(model, model_name, X_train, X_test, y_train, y_test):
    start_time = time.time()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1]
    end_time = time.time()

    print(f"{model_name} Classifier:")
    print("Running Time:", end_time - start_time, "seconds")
    print("Accuracy:", accuracy_score(y_test, y_pred))
    print("Classification Report:\n", classification_report(y_test, y_pred))
    print("AUC-ROC Score:", roc_auc_score(y_test, y_proba))
    
    # Vẽ ROC curve
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    plt.figure(figsize=(10, 6))
    plt.plot(fpr, tpr, label=f'{model_name} (AUC = {roc_auc_score(y_test, y_proba):.2f})')
    plt.plot([0, 1], [0, 1], linestyle='--', color='gray')  # Đường tham chiếu
    plt.xlabel('False Positive Rate')
    plt.ylabel('True Positive Rate')
    plt.title(f'{model_name} ROC Curve')
    plt.legend()
    plt.show()

def plot_confusion_matrix(y_true, y_pred, title):
    cm = confusion_matrix(y_true, y_pred)
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Non-Churned', 'Churned'], yticklabels=['Non-Churned', 'Churned'])
    plt.title(title)
    plt.xlabel('Predicted Labels')
    plt.ylabel('True Labels')
    plt.show()

# Logistic Regression
logistic_model = LogisticRegression(random_state=42)
y_pred_log = logistic_model.fit(X_train, y_train).predict(X_test)  # Gán giá trị y_pred_log
evaluate_model(logistic_model, "Logistic Regression", X_train, X_test, y_train, y_test)
plot_confusion_matrix(y_test, y_pred_log, "Confusion Matrix - Logistic Regression")

# Decision Tree
decision_tree_model = DecisionTreeClassifier(random_state=42)
y_pred_dt = decision_tree_model.fit(X_train, y_train).predict(X_test)  # Gán giá trị y_pred_dt
evaluate_model(decision_tree_model, "Decision Tree", X_train, X_test, y_train, y_test)
plot_confusion_matrix(y_test, y_pred_dt, "Confusion Matrix - Decision Tree")

# Random Forest
random_forest_model = RandomForestClassifier(random_state=42, n_estimators=100)
y_pred_rf = random_forest_model.fit(X_train, y_train).predict(X_test)  # Gán giá trị y_pred_rf
evaluate_model(random_forest_model, "Random Forest", X_train, X_test, y_train, y_test)
plot_confusion_matrix(y_test, y_pred_rf, "Confusion Matrix - Random Forest")

# XGBoost
xgb_model = XGBClassifier(random_state=42)
y_pred_xgb = xgb_model.fit(X_train, y_train).predict(X_test)  # Gán giá trị y_pred_xgb
evaluate_model(xgb_model, "XGBoost", X_train, X_test, y_train, y_test)
plot_confusion_matrix(y_test, y_pred_xgb, "Confusion Matrix - XGBoost")
