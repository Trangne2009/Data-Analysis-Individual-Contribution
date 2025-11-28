import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import matplotlib.pyplot as plt
import seaborn as sns

def perform_customer_segmentation(file_path, n_clusters=3):
    # Đọc dữ liệu
    df = pd.read_excel(file_path)
    
    # Tạo cột mới để phân loại mua sắm Online và In-Store
    df['Online_Purchases'] = df['Total_Purchases'] * df['Amount']  # Giá trị Online
    df['In_Store_Purchases'] = df['Total_Purchases'] * (df['Total_Amount'] - df['Amount'])  # Giá trị In-Store
    
    # Chuẩn hóa dữ liệu
    scaler = StandardScaler()
    df[['Online_Purchases', 'In_Store_Purchases']] = scaler.fit_transform(df[['Online_Purchases', 'In_Store_Purchases']])
    
    # Tìm số lượng nhóm tối ưu với Elbow Method
    wcss = []
    for k in range(1, 11):
        kmeans = KMeans(n_clusters=k, random_state=42)
        kmeans.fit(df[['Online_Purchases', 'In_Store_Purchases']])
        wcss.append(kmeans.inertia_)
    
    # Vẽ Elbow Method
    plt.figure(figsize=(8, 6))
    plt.plot(range(1, 11), wcss, marker='o')
    plt.title('Elbow Method')
    plt.xlabel('Number of Clusters')
    plt.ylabel('WCSS')
    plt.show()
    
    # Áp dụng K-Means với số lượng nhóm tối ưu
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    df['Customer_Segment'] = kmeans.fit_predict(df[['Online_Purchases', 'In_Store_Purchases']])
    
    # Vẽ phân bố nhóm khách hàng
    sns.scatterplot(data=df, x='Online_Purchases', y='In_Store_Purchases', hue='Customer_Segment', palette='viridis', s=100)
    plt.title('Customer Segments based on Online and In-Store Purchases')
    plt.xlabel('Normalized Online Purchases')
    plt.ylabel('Normalized In-Store Purchases')
    plt.show()
    
    # Kết quả phân nhóm
    return df['Customer_Segment'].value_counts()

# Ví dụ sử dụng hàm:
file_path = 'processed_offical.xlsx'  # Đường dẫn đến file dữ liệu
segment_counts = perform_customer_segmentation(file_path, n_clusters=3)
print(segment_counts)
