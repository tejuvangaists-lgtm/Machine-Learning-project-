import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix
import seaborn as sns
import matplotlib.pyplot as plt
df=pd.read_csv("credit risk benchmark dataset.csv")
df['income']=df['income'].replace([0,1],np.nan)
median_values1=df['income'].median()
df['income']=df['income'].fillna(median_values1)
dropping1=df.drop('dlq_2yrs',axis=1)
df['dependent']=df['dependent'].replace([0],np.nan)
median_values2=df['dependent'].median()
df['dependent']=df['dependent'].fillna(median_values2)
df['realestate']=df['realestate'].replace([0],np.nan)
median_values3=df['realestate'].median()
df['realestate']=df['realestate'].fillna(median_values3)
df['late30to50']=df['late30to50'].replace([0],np.nan)
median_values4=df['late30to50'].median()
df['late30to50']=df['late30to50'].fillna(median_values4)
df['debtratio']=df['debtratio'].replace([0],np.nan)
median_values5=df['debtratio'].median()
df['debtratio']=df['debtratio'].fillna(median_values5)
df['late60to80']=df['late60to80'].replace([0],np.nan)
median_values6=df['late60to80'].median()
df['late60to80']=df['late60to80'].fillna(median_values6)
dropping2=df.drop('late90',axis=1)
x=df.drop('late60to80',axis=1)
y=df['late60to80']
x_train,x_test,y_train,y_test=train_test_split(x,y,test_size=0.2,random_state=42)
print(f"training set shape:{x_train.shape}")
print(f"testing set shape:{x_test.shape}")

scaler = StandardScaler()
x_train_scaled = pd.DataFrame(scaler.fit_transform(x_train), columns=x_train.columns)
x_test_scaled = pd.DataFrame(scaler.transform(x_test), columns=x_test.columns)
model = LogisticRegression(solver='lbfgs', max_iter=5000)
model.fit(x_train_scaled, y_train)
print("Model successfully trained with scaled data")
print(x_train.dtypes)
y_pred=model.predict(x_test_scaled)
print(classification_report(y_test, y_pred,zero_division=0))
cm = confusion_matrix(y_test, y_pred)
sns.heatmap(cm, annot=True, fmt='d')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.title('Confusion Matrix')
plt.show()
