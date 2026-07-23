import pandas as pd

df=pd.read_csv("dataset_2.csv")
# print(df)

# print(df[['Area_SqFt','Price']])

# Show the data to remove
df[df.isnull().any(axis=1)] 

# Remove Null Rows (Atleast one cell is empty)
df.dropna(inplace=True)#Drop Null values

# print(df.head(10))

# Remove Duplicate
df.drop_duplicates(inplace=True)

# Set data Standaed : Column price to int
df['Price']=df['Price'].astype(int)

# Column Area_SqFt in float 
df['Area_SqFt']=df['Area_SqFt'].astype(float)

# Column Rooms in int
df['Rooms']=df['Rooms'].astype(int)

# print(df.groupby('Location') ['Location'].count())

# print(df.groupby('Street_Type') ['Street_Type'].count())

# print(df.groupby('Furnishing') ['Furnishing'].count())

# print(df.groupby('Has_Pool') ['Has_Pool'].count())


# Plotting the gragh
# import matplotlib.pyplot as plt
# df.plot(kind='scatter',x='Area_SqFt', y='Price')
# plt.show()


# Transformation 
df_encoded=pd.get_dummies(df,columns=['Location'],drop_first=True,dtype=int)

# giving number to Location
df['Location']=pd.factorize(df["Location"])[0]
df["Street_Type"]=pd.factorize(df["Street_Type"])[0]
df["Furnishing"]=pd.factorize(df["Furnishing"])[0]
df["Property_Type"]=pd.factorize(df["Property_Type"])[0]
df["Has_Pool"]=pd.factorize(df["Has_Pool"])[0]



from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

X=df[['Area_SqFt','Rooms','Build_Year','Location',
       'Street_Type','Furnishing','Property_Type','Has_Pool']] #Independent variable

y=df['Price']  #Target/ Dependent Variable

ml_model=LinearRegression()
ml_model.fit(X,y)  # Training the Data

# Query the model
Area_SqFt=2200.600900
Rooms=3
Build_Year=2024
Location=5 #Lucknow
Street_Type=2 # Highway facing
Furnishing=1
Property_Type=0
Has_Pool=0

import numpy as np

# npArray=np.array([Area_SqFt,Rooms,Build_Year,Location,
#                   Street_Type,Furnishing,Property_Type,Has_Pool])

# reShapedArr=npArray.reshape(-1,1)

ndArrayData=ml_model.predict([[Area_SqFt,Rooms,Build_Year,Location,
                 Street_Type,Furnishing,Property_Type,Has_Pool]])
print(ndArrayData)

#print(df)


