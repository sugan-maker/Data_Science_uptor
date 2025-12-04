import pandas as pd
from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score

df = pd.read_csv("house_price_bd.csv")
print(df)
print(df.columns)
# df_information = df.info()
# print(df_information)
# print("-------------------")
# null_counts_per_column = df.isnull().sum()

# print("Null counts per column:")
# print(null_counts_per_column)
df.dropna(inplace=True)

print(df['Price_in_taka'].dtype)

df['Price_in_taka'] = df['Price_in_taka'].replace({"৳":"",",":""},regex=True).astype(int) # astype(int)is modify the data object into integer, regex=True is set for string replacements
print(df['Price_in_taka'])
print(df['Price_in_taka'].dtype)
print("sugan")
x = df[['Bedrooms', 'Bathrooms']]
y = df['Price_in_taka']
# print("--------------")
# print(df['Floor_no'].dtype)
# print(df['Floor_no'].unique())
# print("-----------------------")

# l_e = LabelEncoder()
# df['Floor_no'] = l_e.fit_transform(df['Floor_no']).astype(int)
# print(df['Floor_no'])
# print(df['Floor_no'].dtype)

x_train, x_test, y_train, y_test = train_test_split(x,y, train_size=0.8,random_state=42)
model = LinearRegression()
model.fit(x_train, y_train)

print(x_test)
prediction = model.predict(x_test)
print(prediction)

accuracy_testing = r2_score(y_test,prediction)
print(accuracy_testing)
