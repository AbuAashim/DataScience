import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import LabelEncoder,StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

df = pd.read_csv('moviesTMBD.csv')
# print(df)

df = df.drop(columns=['index', 'id', 'title', 'release_date', 'original_language', 'adult', 'overview'])
print(df)

df.dropna(inplace = True) # Handling Missing Values


# Split Data
x = df[['popularity' , 'vote_average']]
y = df['vote_count']


# Train Test Split
x_train,x_test,y_train,y_test = train_test_split(x,y,test_size=0.2,random_state=2)

# Model Train
model = LinearRegression() 
model.fit(x_train,y_train)

input_popularity = 120.5
input_vote_average = 7.8

new_data = pd.DataFrame({
    "popularity": [input_popularity],
    "vote_average": [input_vote_average]
})

# Prediction
predict_data = model.predict(new_data)
print(f"Predicted Vote Count: {round(predict_data[0])}")

# Model Dump
import joblib
joblib.dump(model,"moviesTMBD.joblib")




