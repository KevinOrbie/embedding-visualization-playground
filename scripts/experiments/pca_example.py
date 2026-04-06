import pandas as pd

url = "https://archive.ics.uci.edu/ml/machine-learning-databases/iris/iris.data"

# load dataset into Pandas DataFrame
df = pd.read_csv(url, names=['sepal length','sepal width','petal length','petal width','target'])


# ================================================================
from sklearn.preprocessing import StandardScaler

features = ['sepal length', 'sepal width', 'petal length', 'petal width']

# Separating out the features
x = df.loc[:, features].values
# Numpy Matrix: 150 x 4 (150 rows and 4 columns)
print(x.shape) # Print the shape of the features

# Separating out the target
y = df.loc[:,['target']].values
# Numpy Matrix: 150 x 1 (150 rows and 1 column)
print(y.shape) # Print the shape of the target

# Standardizing the features (columns) by removing the mean and scaling to unit variance.
# Computed over each Column, calculate the mean and standard deviation, and perform standardization by centering and scaling.
x = StandardScaler().fit_transform(x)


# ================================================================
from sklearn.decomposition import PCA
# Defailt sklearn behaviour: (n_samples, n_features)

# Linear dimensionality reduction using Singular Value Decomposition of the data to project it to a lower dimensional space. 
# The input data is centered but not scaled for each feature before applying the SVD.
pca = PCA(n_components=2)

principalComponents = pca.fit_transform(x)
# Numpy Matrix: 150 x 2 (150 rows and 2 columns)
print(principalComponents.shape) # Print the shape of the principal components

principalDf = pd.DataFrame(data = principalComponents
             , columns = ['principal component 1', 'principal component 2'])

finalDf = pd.concat([principalDf, df[['target']]], axis = 1)


# ================================================================
import matplotlib.pyplot as plt

fig = plt.figure(figsize = (8,8))
ax = fig.add_subplot(1,1,1) 
ax.set_xlabel('Principal Component 1', fontsize = 15)
ax.set_ylabel('Principal Component 2', fontsize = 15)
ax.set_title('2 component PCA', fontsize = 20)

targets = ['Iris-setosa', 'Iris-versicolor', 'Iris-virginica']
colors = ['r', 'g', 'b']
for target, color in zip(targets,colors):
    indicesToKeep = finalDf['target'] == target
    ax.scatter(finalDf.loc[indicesToKeep, 'principal component 1']
               , finalDf.loc[indicesToKeep, 'principal component 2']
               , c = color
               , s = 50)
ax.legend(targets)
ax.grid()

# Show the plot
plt.savefig("pca_plot.png")
plt.show()
