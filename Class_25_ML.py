# clustering
import pandas as pd
from sklearn.cluster import KMeans
 
data = {
    "age":[22,25,24,45,50,48,20,47],
    "income":[22000,25000,24000,45000,50000,48000,20000,47000]
}
 
df = pd.DataFrame(data)
print(df)
 
# input | feature
x = df[['age','income']]
 
# model
model = KMeans(n_clusters=2,random_state=42) # n_clusters -> 2
model.fit(x)
 
# clusters
clusters = model.labels_ # 0 is defining the young age and 1 is define the older age
print(clusters)
df['groups'] = clusters # add new cols
print(df)



# example
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
 
data = {
    "age":[22,25,24,45,50,48,20,47],
    "income":[22000,25000,24000,45000,50000,48000,20000,47000]
}
 
df = pd.DataFrame(data)
print(df)
 
x = df[['age','income']]
 
model = KMeans(n_clusters=2,random_state=42)
model.fit(x)
 
df['cluster'] = model.labels_
 
plt.scatter(df['age'],df['income'],c=df['cluster'])
plt.xlabel('age')
plt.ylabel('income')
plt.title('Group the Data')
plt.show()



# K-Means Clustering
import pandas as pd
from sklearn.cluster import KMeans
 
data = {
    "study_hours":[2,3,1,8,9,7,4,5],
    "marks":[35,40,30,85,90,80,55,60]
}
 
df = pd.DataFrame(data)
print(df)
 
# Features
x = df[['study_hours','marks']]
 
# Model
model = KMeans(n_clusters=2, random_state=42)
model.fit(x)
 
# Cluster Labels
clusters = model.labels_
print(clusters)
 
# Add Cluster Column
df['groups'] = clusters
 
print(df)
 
plt.scatter(df['study_hours'], df['marks'])
centres = model.cluster_centers_
 
plt.title("Student Performance Clustering")
plt.xlabel("Study Hours")
plt.ylabel("Marks")
plt.show()