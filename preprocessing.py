import pandas as pd
import numpy as np
import matplotlib.pyplot as plt 
import seaborn as sns
from sklearn.utils import resample
from sklearn.ensemble import RandomForestClassifier 
from sklearn.preprocessing import StandardScaler

df = pd.read_csv('retail_data_40000_rows.csv')

float_columns = [
    'Zipcode', 'Age', 'Total_Purchases', 'Amount', 'Total_Amount', 'Ratings', 'Total_Spent'
]

categorical_columns = [
    'City', 'State', 'Country', 'Gender', 'Income', 'Customer_Segment', 'Year', 'Month', 'Product_Category', 'Product_Brand',
    'Product_Type', 'Feedback', 'Shipping_Method', 'Payment_Method', 'Order_Status', 'products', 'Churned', 'Date', 'Time'
]

# Xử lý giá trị thiếu:
def process_missing_values(df):
    rows, columns = df.shape
    print(f"Số dòng: {rows}")
    print(f"Số cột: {columns}")

    # Liệt kê các giá trị thiếu trước khi xử lý
    missing_values_before = df.isnull().sum()
    print("Missing values before processing:\n", missing_values_before)
    
    data_types = df.dtypes
    print("Data types:\n", data_types)
    
    # Chuyển đổi các cột số, bỏ qua các giá trị không phải là số
    numerical_columns = ['Transaction_ID', 'Customer_ID', 'Phone', 'Zipcode', 'Age', 'Total_Purchases', 'Amount', 'Total_Amount', 'Ratings']
    for column in numerical_columns:
        df[column] = pd.to_numeric(df[column], errors='coerce')
    
    # Điền giá trị trung bình cho các cột số
    for column in numerical_columns:
        df[column] = df[column].fillna(df[column].mean())
    
    # Điền giá trị mode cho các cột danh mục 
    categorical_columns = ['Name', 'Income', 'Email', 'Address', 'City', 'State', 'Country', 'Year', 'Gender', 'Customer_Segment', 'Month', 'Time', 'Product_Category', 'Product_Brand', 'Product_Type', 'Feedback', 'Shipping_Method', 'Payment_Method', 'Order_Status', 'Date']
    for column in categorical_columns:
        df[column] = df[column].fillna(df[column].mode()[0])
        
    # Chuyển đổi các cột object sang category nếu cần
    for col in df.columns:
        if df[col].dtype == 'object':
            df[col] = df[col].astype('category')
        elif df[col].dtype == 'bool':
            df[col] = df[col].astype(bool)
    
    # In missing values after processing
    missing_values_after = df.isnull().sum()
    print("Missing values after processing:\n", missing_values_after)
    
    rows, columns = df.shape
    print(f"Số dòng: {rows}")
    print(f"Số cột: {columns}")
    
    print("Kiểu dữ liệu sau xử lý:")
    print(df.dtypes)

    return df

def normalize(df):
    # Chuyển đổi cột Date và Time sang kiểu datetime để sử dụng trong các phép tính khác
    df['DateTime'] = pd.to_datetime(df['Date'].astype(str) + ' ' + df['Time'].astype(str), errors='coerce')

    # Tách ngày từ cột Date
    df['Date'] = pd.to_datetime(df['Date'], errors='coerce').dt.date  # Chỉ lấy phần ngày

    # Tách giờ từ cột Time
    df['Hour'] = pd.to_datetime(df['Time'], errors='coerce').dt.hour
    
    # In thông tin kiểm tra
    print("Các giá trị trong cột Date sau xử lý:")
    print(df['Date'].head())
    print("Các giá trị trong cột Hour sau xử lý:")
    print(df['Hour'].head())
    
    return df

# Tích hợp dữ liệu:
def integrate_data(df):
    # Tính Lifetime Value (Total_Spent) và thêm vào dataframe
    df['Total_Spent'] = df.groupby('Customer_ID')['Total_Amount'].transform('sum')
    
    # Tính tỷ lệ churn (Churned) và thêm vào dataframe
    df['Churned'] = (pd.to_datetime('2024-12-12') - df.groupby('Customer_ID')['DateTime'].transform('max')).dt.days > 365
    
    return df

# Loại bỏ giá trị ngoại lai:
def boxplot(df):
    num_cols = len(float_columns)
    num_subplots = 3  # Số lượng cột tối đa mỗi cửa sổ
    num_windows = (num_cols + num_subplots - 1) // num_subplots  # Tính số cửa sổ cần thiết
    
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']  # Danh sách màu sắc cụ thể
    
    for window in range(num_windows):
        plt.figure(figsize=(15, 5 * num_subplots))
        start_col = window * num_subplots
        end_col = min((window + 1) * num_subplots, num_cols)
        
        for i, col in enumerate(float_columns[start_col:end_col], 1):
            plt.subplot(num_subplots, 1, i)
            if col in df.columns:  # Chỉ vẽ nếu cột tồn tại
                # Kiểm tra loại dữ liệu của cột
                if df[col].dtype != 'float64' and df[col].dtype != 'int64':
                    print(f"Cột '{col}' có kiểu dữ liệu không hợp lệ ({df[col].dtype}), sẽ loại bỏ.")
                    continue
                sns.boxplot(data=df, x=col, orient="h", width=0.5, palette=[colors[i-1]])
                plt.title(f"Boxplot cho {col}", fontsize=16)
                plt.xlabel("Giá trị", fontsize=14)
            else:
                print(f"Cột '{col}' không tồn tại trong dữ liệu.")
        
        plt.tight_layout()
        plt.show()

def detect_and_handle_outliers(df, columns):
    for col in columns:
        if col in df.columns:
            # Kiểm tra loại dữ liệu
            if df[col].dtype != 'float64' and df[col].dtype != 'int64':
                print(f"Cột '{col}' có kiểu dữ liệu không hợp lệ ({df[col].dtype}), sẽ loại bỏ khỏi xử lý outliers.")
                continue
            
            # Tính Q1, Q3 và IQR
            Q1 = df[col].quantile(0.25)
            Q3 = df[col].quantile(0.75)
            IQR = Q3 - Q1
            
            # Xác định ngưỡng dưới và trên
            lower_bound = max(0, df[col].quantile(0.25) - 1.5 * IQR)  # Ngưỡng dưới mới
            upper_bound = df[col].quantile(0.75) + 1.5 * IQR
            
            # Hiển thị thông tin outliers
            print(f"--- Xử lý outliers cho cột: {col} ---")
            print(f"Ngưỡng dưới: {lower_bound}, Ngưỡng trên: {upper_bound}")
            
            # Phát hiện số lượng outliers
            outliers = df[(df[col] < lower_bound) | (df[col] > upper_bound)]
            print(f"Số lượng outliers phát hiện: {len(outliers)}")
            
            # Xử lý outliers
            df[col] = df[col].clip(lower_bound, upper_bound)
            
            if col == "Age":
                df[col] = df[col].round().astype(int)
            
        else:
            print(f"Cột '{col}' không tồn tại trong dữ liệu.")
    return df

def histogram(df):
    for column in categorical_columns:
        if column in df.columns:
            try:
                if column == 'Time':  # Xử lý riêng cho cột Time
                    # Chuyển đổi cột Time sang chỉ chứa giờ
                    df['Hour'] = pd.to_datetime(df['Time'], errors='coerce').dt.hour
                    counts = df['Hour'].value_counts().sort_index()  # Sắp xếp theo thứ tự giờ
                    print(f"Thông số số lượng cho cột '{column}' (phần giờ):")
                    for value, count in counts.items():
                        print(f"{value}: {count}")
                    # Vẽ biểu đồ histogram cho cột Hour
                    """plt.figure(figsize=(10, 6))
                    plt.bar(counts.index, counts.values, color='blue', alpha=0.7)
                    plt.xlabel('Hour')
                    plt.ylabel('Count')
                    plt.title(f'Histogram for {column}')
                    plt.xticks(counts.index)
                    plt.grid(True)
                    plt.show()"""
                else:
                    counts = df[column].value_counts()
                    print(f"Thông số số lượng cho cột '{column}':")
                    for value, count in counts.items():
                        print(f"{value}: {count}")
                    # Vẽ biểu đồ histogram cho các cột khác
                    """plt.figure(figsize=(10, 6))
                    plt.bar(counts.index, counts.values, color='blue', alpha=0.7)
                    plt.xlabel(column)
                    plt.ylabel('Count')
                    plt.title(f'Histogram for {column}')
                    plt.xticks(rotation=45)  # Xoay nhãn trục X nếu cần
                    plt.grid(True)
                    plt.show()"""
                print()
            except Exception as e:
                print(f"Xảy ra lỗi khi xử lý cột '{column}': {e}")
        else:
            print(f"Cột '{column}' không tồn tại trong dữ liệu.")
                    
categorical_columns_v2 = [
    'State', 'Country', 'Gender', 'Income', 'Customer_Segment', 'Year', 'Month', 'Product_Category', 'Product_Brand',
    'Product_Type', 'Feedback', 'Shipping_Method', 'Payment_Method', 'Order_Status', 'Churned', 'Date', 'Time'
]

def histogram_processed(df):
    output_lines = []  # Danh sách lưu trữ nội dung để ghi vào file nếu cần
    
    # Tỷ lệ giảm của lớp 'Medium'
    target_ratio = 0.5
    
    for column in categorical_columns_v2:
        if column in df.columns:
            try:
                if column == 'Time':  # Xử lý riêng cho cột Time
                    df['Hour'] = pd.to_datetime(df['Time'], format='%H:%M:%S', errors='coerce').dt.hour
                    counts = df['Hour'].value_counts().sort_index()  # Sắp xếp theo thứ tự giờ
                    output_lines.append(f"Thông số số lượng cho cột '{column}' (phần giờ):")
                    output_lines.append(counts.to_string())
                    """# Vẽ biểu đồ histogram cho cột Hour
                    plt.figure(figsize=(10, 6))
                    plt.bar(counts.index, counts.values, color='blue', alpha=0.7)
                    plt.xlabel('Hour')
                    plt.ylabel('Count')
                    plt.title(f'Histogram for {column}')
                    plt.xticks(counts.index)
                    plt.grid(True)
                    plt.show()"""
                
                elif column == 'Date':  # Xử lý riêng cho cột Date
                    df['Date'] = pd.to_datetime(df['Date'], errors='coerce')  # Chuyển thành datetime
                    df['DayOnly'] = df['Date'].dt.day  # Chỉ giữ lại phần ngày
                    df['Month'] = df['Date'].dt.month
                    df['MonthGroup'] = df['DayOnly'].apply(lambda x: 'Đầu tháng' if x <= 15 else 'Cuối tháng')  # Tạo cột MonthGroup
                    df['Date'] = df['DayOnly']  # Ghi đè giá trị cột Date bằng giá trị của DayOnly
                    counts = df['MonthGroup'].value_counts()
                    output_lines.append(f"Thông số số lượng cho cột '{column}' (đầu/ cuối tháng):")
                    output_lines.append(counts.to_string())
                    """# Vẽ biểu đồ histogram cho cột MonthGroup
                    plt.figure(figsize=(10, 6))
                    counts.plot(kind='bar', color=['skyblue', 'salmon'])
                    plt.xlabel('Month Group')
                    plt.ylabel('Count')
                    plt.title(f'Histogram for {column} (Đầu/ Cuối tháng)')
                    plt.grid(axis='y')
                    plt.show()"""
                    
                else:
                    counts = df[column].value_counts()
                    output_lines.append(f"Thông số số lượng cho cột '{column}':")
                    output_lines.append(counts.to_string())
                    # Vẽ biểu đồ histogram cho các cột khác
                    """plt.figure(figsize=(10, 6))
                    plt.bar(counts.index, counts.values, color='blue', alpha=0.7)
                    plt.xlabel(column)
                    plt.ylabel('Count')
                    plt.title(f'Histogram for {column}')
                    plt.xticks(rotation=45)  # Xoay nhãn trục X nếu cần
                    plt.grid(True)
                    plt.show()"""
                
            except Exception as e:
                output_lines.append(f"Lỗi khi xử lý cột '{column}': {e}")
        else:
            output_lines.append(f"Cột '{column}' không tồn tại trong dữ liệu.")

        output_lines.append("")  # Thêm dòng trống giữa các cột

    # Xuất ra màn hình
    for line in output_lines:
        print(line)
        
def group_states(state):
    other_states = [
        "Berlin", "New Mexico", "Ontario", "New South Wales", "West Virginia", "Alabama", "Pennsylvania", "Illinois", "Iowa", "Idaho",
        "Connecticut", "New Jersey", "Alaska", "South Dakota", "New York", "Kentucky", "New Hampshire", "Michigan", "Tennessee", 
        "North Carolina", "Missouri", "Wisconsin", "Montana", "Florida", "Maryland", "North Dakota", "Washington", "Indiana", "Massachusetts",
        "Georgia", "Maine", "Nevada", "Kansas", "Minnesota", "Ohio", "Oklahoma", "Virginia", "Vermont", "Mississippi", "Rhode Island", 
        "Utah", "Oregon", "Nebraska", "South Carolina", "Arkansas", "Louisiana", "Delaware", "Texas", "California", "Hawaii", "Colorado",
        "Wyoming", "Arizona" 
    ]
    
    if state == "England":
        return "England"
    elif state in other_states:
        return "Other"
    else:
        return state
    
def group_country(country):
    other_country = [
        "Germany", "USA", "Canada", "Australia" 
    ]
    
    if country == "UK":
        return "UK"
    elif country in other_country:
        return "GUCA"
    else:
        return country
    
def group_income(income):
    other_income = [
        "High", "Low"
    ]
    
    if income == "Medium":
        return "Medium"
    elif income in other_income:
        return "High/Low"
    else:
        return income
    
def group_custom_segment(custom_segment):
    other_income = [
        "New", "Premium"
    ]
    
    if custom_segment == "Regular":
        return "Medium"
    elif custom_segment in other_income:
        return "New/Premium"
    else:
        return custom_segment
    
def group_order(order):
    other_order = [
        "Pending", "Shipped", "Processing"
    ]
    
    if order == "Delivered":
        return "Delivered"
    elif order in other_order:
        return "Pending/Shipped/Processing"
    else:
        return order
    
def group_month(month):
    other_month = [
        "January", "July", "December", "June", "August", "September", "April", "October"
    ]
    
    if month in other_month:
        return "Tháng Cao điểm/Thấp điểm"
    else:
        return "Tháng Trung bình"
 
def group_products_type(product_type):
    # Các nhóm được định nghĩa trước
    product_type_groups = {
        "Books": ["Thriller", "Literature"],
        "Chocolate/Snack": ["Chocolate", "Snacks"],
        "Short": ["Jeans", "Shorts", "Dress"],
        "Headphone/Laptop": ["Headphones", "Laptop"],
        "Others": ["Tools", "Lighting", "Children's"],
        "Home": ["Kitchen", "Bathroom", "Bedding"],
        "Coffee/Juice": ["Coffee", "Juice"],
        "Shirt/Jacket": ["Shirt", "Jacket"]
    }
    
    if product_type in ["Fiction", "Smartphone", "Non-Fiction", "Furniture", "Soft Drink", "Water", "Television", "Shoes", "Tablet", "T-shirt"]:
        return product_type
    
    # Kiểm tra trong các nhóm đã định nghĩa
    for group, items in product_type_groups.items():
        if product_type in items:
            return group
    
def balance_classes(df, column, minority_count):
    # Get the majority and minority classes
    majority_class = df[column].value_counts().idxmax()
    minority_class = df[column].value_counts().idxmin()

    # Separate majority and minority classes
    majority = df[df[column] == majority_class]
    minority = df[df[column] == minority_class]

    # Resample the majority class to match the minority class count
    majority_balanced = resample(majority, 
                                 replace=False,  # No replacement to reduce majority
                                 n_samples=minority_count,  # Reduce to minority class count
                                 random_state=42)
    
    # Combine balanced majority with minority class
    balanced_df = pd.concat([majority_balanced, minority])

    return balanced_df

def balance_classes_v3(df, column):
    classes = df[column].unique()
    max_count = df[column].value_counts().max()
    balanced_classes = []
    
    for cls in classes:
        class_subset = df[df[column] == cls]
        if len(class_subset) < max_count:
            # Tăng lớp nhỏ lên mức max_count
            class_subset = resample(class_subset, 
                                    replace=True, 
                                    n_samples=max_count, 
                                    random_state=42)
        balanced_classes.append(class_subset)
    
    # Kết hợp các lớp lại
    balanced_df = pd.concat(balanced_classes).reset_index(drop=True)
    return balanced_df

def main():
    df_1 = process_missing_values(df)
    
    df_2 = normalize(df_1)
    
    df_3 = integrate_data(df_2)
    
    #boxplot(df_3)
    
    columns_to_check = ['Age', 'Total_Amount', 'Total_Spent']
    df_4 = detect_and_handle_outliers(df_3, columns_to_check)
    
    #boxplot(df_4)
    
    histogram(df_4)

    df_4.drop('City', axis=1, inplace=True)
    
    df_4.drop('products', axis=1, inplace=True)
   
    df_4['State'] = df_4['State'].apply(group_states)
    df_4['Country'] = df_4['Country'].apply(group_country)
    df_4['Income'] = df_4['Income'].apply(group_income)
    df_4['Customer_Segment'] = df_4['Customer_Segment'].apply(group_custom_segment)
    
    customer_segment_balanced = balance_classes(df_4, 'Customer_Segment', 5815)

    year_balanced = balance_classes(df_4, 'Year', 6648)
    
    month_balanced = balance_classes(df_4, 'Month', 1375)
    
    other_balanced = balance_classes(df_4, 'Order_Status', 1059)

    df_5 = pd.concat([customer_segment_balanced, year_balanced, month_balanced, other_balanced]).drop_duplicates().reset_index(drop=True)
    
    df_5['Month'] = df_5['Month'].apply(group_month)
    
    df_5['Product_Type'] = df_5['Product_Type'].apply(group_products_type)
    
    df_5['Order_Status'] = df_5['Order_Status'].apply(group_order)
    
    df_6 = balance_classes_v3(df_5, 'Order_Status')
    
    histogram_processed(df_6)
    
    if 'Hour' in df_6.columns:
        df_6.drop('Hour', axis=1, inplace=True)
        
    if 'DateTime' in df_6.columns:
        df_6.drop('DateTime', axis=1, inplace=True)
        
    if 'DayOnly' in df_6.columns:
        df_6.drop('DayOnly', axis=1, inplace=True)
        
    # 1.3 Xây dựng tập dữ liệu sạch
    # Chuẩn hóa cột số bằng StandardScaler
    numerical_cols = df_6.select_dtypes(include=['number']).columns.tolist()
    scaler = StandardScaler()
    df_6[numerical_cols] = scaler.fit_transform(df_6[numerical_cols])
    
    # Điền giá trị mode cho các cột danh mục 
    type_columns = ['Product_Type']
    for column in type_columns:
        df_6[column] = df_6[column].fillna(df_6[column].mode()[0])
        
    """output_file = "processed_offical.xlsx"
    df_6.to_excel(output_file, index=False)

    print(f"Dữ liệu đã được lưu vào file: {output_file}")"""
    
if __name__ == "__main__":
    main()
