# Generate Embeddings and use them for dimensionality reduction and visualization.
# Generate Matrix [n_samples, n_features] and reduce to [n_samples, n_components] for visualization.

# =========================== IMPORTS ===========================
from sentence_transformers import SentenceTransformer
from openTSNE import TSNE
import numpy as np
import pandas as pd
import plotly.express as px

# ============================ SCRIPT ============================
# Load Dataset
dataset = []
with open('cat-facts.txt', 'r') as file:
  dataset = [line.strip() for line in file if line.strip()]
  print(f'Loaded {len(dataset)} entries')

# Load pre-trained SentenceTransformer model
model = SentenceTransformer("Qwen/Qwen3-Embedding-0.6B")

# Generate Document embeddings
document_embeddings = model.encode(dataset)
print(f'Generated embeddings with shape: {document_embeddings.shape}')
# ===============================================================

# Generate Query embedding
query = "What do you know about cats in ancient Egypt?"
query_embedding = model.encode([query], prompt_name="query")[0]
print(f'Generated query embedding with shape: {query_embedding.shape}')


# ===============================================================
# The input data is centered but not scaled for each feature before applying the SVD.
# pca = PCA(n_components=2)

# document_components = pca.fit_transform(document_embeddings)
# # Numpy Matrix: 150 x 2 (150 rows and 2 columns)
# print(document_components.shape) # Print the shape of the principal components

# query_components = pca.transform(query_embeddings)
# print(query_components.shape) # Print the shape of the query component

# ===============================================================
# Non-linear dimensionality reduction using t-SNE.
tsne = TSNE(n_components=2, random_state=42, perplexity=30)

# Fit t-SNE on document embeddings.
tsne_embedding = tsne.fit(document_embeddings)
document_components = np.asarray(tsne_embedding)
print(document_components.shape)  # Print the shape of the document components

# Compute Euclidean distance in embedding space from the query to each document.
# query_distances = np.linalg.norm(document_embeddings - query_embedding, axis=1)
query_distances = 1 - model.similarity(query_embedding, document_embeddings).numpy().reshape(-1)

# ===============================================================
plane_result = pd.DataFrame(data = document_components
             , columns = ['principal component 1', 'principal component 2'])
plane_result['text'] = dataset
plane_result['query_distance'] = query_distances
plane_result['hover_text'] = plane_result['text'].str.wrap(70).str.replace('\n', '<br>', regex=False)

# Visualize document embeddings in 2D with distance-to-query coloring.
fig = px.scatter(
  plane_result,
  x='principal component 1',
  y='principal component 2',
  color='query_distance',
  color_continuous_scale='Viridis',
  custom_data=['hover_text'],
  title='t-SNE of Document Embeddings (Colored by Query Distance)',
  labels={
    'principal component 1': 'Principal Component 1',
    'principal component 2': 'Principal Component 2',
    'query_distance': f'Distance to Query: {query}',
  },
)
fig.update_traces(marker={'size': 10, 'opacity': 0.85})
fig.update_traces(hovertemplate='<b>Text</b><br>%{customdata[0]}<extra></extra>')
fig.update_layout(template='plotly_white')
fig.write_html('pca_document_embeddings.html')
fig.show()
