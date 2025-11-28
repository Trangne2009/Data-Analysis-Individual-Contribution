import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder

# Bước 1: Đọc dữ liệu đã chuẩn hóa
df = pd.read_excel('processed_offical.xlsx')

# Mã hóa dữ liệu cho các cột phân loại
categorical_columns = df.select_dtypes(include=['object', 'category']).columns
for col in categorical_columns:
    le = LabelEncoder()
    df[col] = le.fit_transform(df[col])

# Danh sách các cột tự chọn muốn bỏ (thêm cột vào danh sách này)
columns_to_exclude = ['Transaction_ID', 'Customer_ID', 'Name', 'Email', 'Phone', 'Address', 'Zipcode', 'Total_Amount']  

# Lọc các cột kiểu số và không thuộc danh sách loại bỏ
numerical_columns = [col for col in df.select_dtypes(include=['number']).columns if col not in columns_to_exclude]

# Tính toán ma trận hệ số tương quan
correlation_matrix = df[numerical_columns].corr()

# Xuất hệ số tương quan ra màn hình
print("Ma trận hệ số tương quan:")
print(correlation_matrix)

# Bước 3: Vẽ Heatmap
plt.figure(figsize=(12, 10))  # Điều chỉnh kích thước đồ thị nếu có nhiều cột
sns.heatmap(
    correlation_matrix,
    annot=True,
    cmap='coolwarm',
    fmt=".1f",
    linewidths=2.0,
    square=True
)
plt.title('Heatmap of Correlation Between Variables')
plt.show()

# Bước 4: Nhận xét dựa trên hệ số tương quan
print("\nNhận xét:")
selected_columns = numerical_columns  # Chọn tất cả các cột kiểu số
for col1 in selected_columns:
    for col2 in selected_columns:
        if col1 != col2:
            corr_value = correlation_matrix.loc[col1, col2]
            if abs(corr_value) > 0.3:
                print(f"- {col1} và {col2} có tương quan trung bình đến mạnh (hệ số: {corr_value:.2f}).")
            """elif abs(corr_value) > 0.3:
                print(f"- {col1} và {col2} có tương quan trung bình (hệ số: {corr_value:.2f}).")"""
            