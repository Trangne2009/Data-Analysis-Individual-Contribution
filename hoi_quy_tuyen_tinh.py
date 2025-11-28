import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import LabelEncoder
from statsmodels.stats.outliers_influence import variance_inflation_factor
import seaborn as sns
import matplotlib.pyplot as plt

# Đọc dữ liệu
df = pd.read_excel("processed_offical.xlsx")
print(df.dtypes)

# Mã hóa dữ liệu cho các cột phân loại
categorical_columns = df.select_dtypes(include=['object', 'category']).columns
for col in categorical_columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])
    
# Danh sách các cột tự chọn muốn bỏ (thêm cột vào danh sách này)
columns_to_exclude = ['Transaction_ID', 'Customer_ID', 'Name', 'Email', 'Phone', 'Address', 'Zipcode']  

# Lọc các cột kiểu số và không thuộc danh sách loại bỏ
numerical_columns = [col for col in df.select_dtypes(include=['number']).columns if col not in columns_to_exclude]

# Tính ma trận tương quan
correlation_matrix = df[numerical_columns].corr()

print("Ma trận tương quan Pearson:")
print(correlation_matrix)

# Chọn các thuộc tính liên quan đến biến mục tiêu
target = 'Total_Amount'  # Thay bằng tên cột mục tiêu
correlation_with_target = correlation_matrix[target].drop(target)
selected_features = correlation_with_target[abs(correlation_with_target) > 0.3].index.tolist()
print("Selected features: ", selected_features)

print("Các thuộc tính được chọn dựa trên tương quan Pearson:")
print(selected_features)

# Kiểm tra và loại bỏ đa cộng tuyến bằng VIF
X = df[selected_features]
X = X.dropna()  # Đảm bảo không có giá trị thiếu

# Thêm hệ số chặn vào dữ liệu
X_with_const = np.append(np.ones((X.shape[0], 1)), X.values, axis=1)
vif = [variance_inflation_factor(X_with_const, i) for i in range(X_with_const.shape[1])]
vif_data = pd.DataFrame({'Feature': ['Intercept'] + selected_features, 'VIF': vif})
print("VIF: ", vif_data)

# Loại bỏ các biến có VIF > 5 (đa cộng tuyến cao)
selected_features_vif = vif_data[vif_data['VIF'] <= 5]['Feature'].tolist()
selected_features_vif.remove('Intercept')
print("Các thuộc tính được chọn sau khi loại bỏ đa cộng tuyến:")
print(selected_features_vif)

# Xây dựng mô hình hồi quy tuyến tính
X = df[selected_features_vif]
y = df[target]

# Chia tập dữ liệu thành tập huấn luyện và kiểm tra
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Huấn luyện mô hình
model = LinearRegression()
model.fit(X_train, y_train)

# Dự đoán trên tập kiểm tra
y_pred = model.predict(X_test)

# Đánh giá mô hình
mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

print("Đánh giá mô hình hồi quy tuyến tính:")
print(f"Mean Squared Error (MSE): {mse:.4f}")
print(f"R-squared (R²): {r2:.4f}")

# Trực quan hóa
# Biểu đồ phân phối của dư sai
residuals = y_test - y_pred
sns.histplot(residuals, kde=True)
plt.title("Phân phối của dư sai")
plt.xlabel("Dư sai")
plt.ylabel("Tần suất")
plt.show()

# Biểu đồ dư sai so với giá trị dự đoán
plt.scatter(y_pred, residuals)
plt.axhline(y=0, color='r', linestyle='--')
plt.title("Dư sai vs Giá trị dự đoán")
plt.xlabel("Giá trị dự đoán")
plt.ylabel("Dư sai")
plt.show()

# Biểu đồ phân tán giữa giá trị thực tế và giá trị dự đoán
plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred, alpha=0.5, color="blue", label="Dữ liệu")
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color='red', linewidth=2, label="Đường chuẩn")
plt.title("Biểu đồ phân tán: Giá trị thực tế vs Giá trị dự đoán")
plt.xlabel("Giá trị thực tế")
plt.ylabel("Giá trị dự đoán")
plt.legend()
plt.show()

from sklearn.linear_model import Ridge, Lasso, ElasticNet

# Ridge Regression
ridge_model = Ridge(alpha=1.0)  # alpha là tham số điều chỉnh
ridge_model.fit(X_train, y_train)

ridge_y_pred = ridge_model.predict(X_test)

# Đánh giá Ridge Regression
ridge_mse = mean_squared_error(y_test, ridge_y_pred)
ridge_r2 = r2_score(y_test, ridge_y_pred)

print("Đánh giá mô hình Hồi quy Ridge:")
print(f"Mean Squared Error (MSE): {ridge_mse:.4f}")
print(f"R-squared (R²): {ridge_r2:.4f}")

# Lasso Regression
lasso_model = Lasso(alpha=0.1)  # alpha là tham số điều chỉnh
lasso_model.fit(X_train, y_train)

lasso_y_pred = lasso_model.predict(X_test)

# Đánh giá Lasso Regression
lasso_mse = mean_squared_error(y_test, lasso_y_pred)
lasso_r2 = r2_score(y_test, lasso_y_pred)

print("Đánh giá mô hình Hồi quy Lasso:")
print(f"Mean Squared Error (MSE): {lasso_mse:.4f}")
print(f"R-squared (R²): {lasso_r2:.4f}")

# Elastic Net Regression
alphas = [0.01, 0.1, 0.5, 1.0]
l1_ratios = [0.1, 0.5, 0.9]
# Mô hình ElasticNet
param_grid = {'alpha': alphas, 'l1_ratio': l1_ratios}
elastic_net = ElasticNet()
# GridSearchCV
grid_search = GridSearchCV(estimator=elastic_net, param_grid=param_grid, cv=5, scoring='r2')
grid_search.fit(X_train, y_train)

# Đánh giá kết quả tốt nhất
best_model = grid_search.best_estimator_
best_alpha, best_l1_ratio = grid_search.best_params_

print("Best alpha:", best_model.alpha)
print("Best l1_ratio:", best_model.l1_ratio)

# Dự đoán và đánh giá
y_pred = best_model.predict(X_test)
elastic_net_mse = mean_squared_error(y_test, y_pred)
elastic_net_r2 = r2_score(y_test, y_pred)

print("Đánh giá mô hình Hồi quy Elastic Net:")
print(f"Mean Squared Error (MSE): {elastic_net_mse:.4f}")
print(f"R-squared (R²): {elastic_net_r2:.4f}")

# So sánh thời gian huấn luyện (nếu cần)
import time

# Linear Regression timing
start_time = time.time()
model.fit(X_train, y_train)
end_time = time.time()
linear_training_time = end_time - start_time

# Ridge Regression timing
start_time = time.time()
ridge_model.fit(X_train, y_train)
end_time = time.time()
ridge_training_time = end_time - start_time

# Lasso Regression timing
start_time = time.time()
lasso_model.fit(X_train, y_train)
end_time = time.time()
lasso_training_time = end_time - start_time

# Elastic Net Regression timing
start_time = time.time()
grid_search.fit(X_train, y_train)
end_time = time.time()
elastic_net_training_time = end_time - start_time

# In kết quả thời gian huấn luyện
print("\nThời gian huấn luyện:")
print(f"Linear Regression: {linear_training_time:.4f} giây")
print(f"Ridge Regression: {ridge_training_time:.4f} giây")
print(f"Lasso Regression: {lasso_training_time:.4f} giây")
print(f"Elastic Net Regression: {elastic_net_training_time:.4f} giây")
