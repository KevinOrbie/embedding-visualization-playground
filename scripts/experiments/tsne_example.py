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
from sklearn.manifold import TSNE
# Default sklearn behavior: (n_samples, n_features)
# https://scikit-learn.org/stable/modules/generated/sklearn.manifold.TSNE.html

# Non-linear dimensionality reduction using t-SNE.
tsne = TSNE(n_components=2, random_state=42, perplexity=30)

tsne_components = tsne.fit_transform(x)
# Numpy Matrix: 150 x 2 (150 rows and 2 columns)
print(tsne_components.shape) # Print the shape of the t-SNE components

tsneDf = pd.DataFrame(data = tsne_components
             , columns = ['tsne component 1', 'tsne component 2'])

finalDf = pd.concat([tsneDf, df[['target']]], axis = 1)


# ================================================================
import matplotlib.pyplot as plt

fig = plt.figure(figsize = (8,8))
ax = fig.add_subplot(1,1,1) 
ax.set_xlabel('t-SNE Component 1', fontsize = 15)
ax.set_ylabel('t-SNE Component 2', fontsize = 15)
ax.set_title('2 component t-SNE', fontsize = 20)

targets = ['Iris-setosa', 'Iris-versicolor', 'Iris-virginica']
colors = ['r', 'g', 'b']
for target, color in zip(targets,colors):
    indicesToKeep = finalDf['target'] == target
    ax.scatter(finalDf.loc[indicesToKeep, 'tsne component 1']
               , finalDf.loc[indicesToKeep, 'tsne component 2']
               , c = color
               , s = 50)
ax.legend(targets)
ax.grid()

# Show the plot
plt.savefig("tsne_plot.png")
plt.show()
