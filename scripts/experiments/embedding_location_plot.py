# Generate Embeddings and use them for dimensionality reduction and visualization.
# Generate Matrix [n_samples, n_features] and reduce to [n_samples, n_components] for visualization.

# =========================== IMPORTS ===========================
from sentence_transformers import SentenceTransformer
from sklearn.decomposition import PCA
from openTSNE import TSNE
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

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
queries = [
  "What do you know about cats throughout history?",
  "What do you know about cats in ancient Egypt?",
  "What do you know about cats in the Middle Ages?",
  "What can you tell me about cat health and wellness?",
  "What can you tell me about cat behavior and communication?",
  "What can you tell me about cat breeds and characteristics?",
  "What can you tell me about cat care and maintenance?"
]
query_embeddings = model.encode(queries, prompt_name="query")
print(f'Generated query embedding with shape: {query_embeddings.shape}')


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

# Fit t-SNE on documents and project queries into the same learned space.
tsne_embedding = tsne.fit(document_embeddings)
document_components = np.asarray(tsne_embedding)
print(document_components.shape)  # Print the shape of the document components

query_components = tsne_embedding.transform(query_embeddings)
print(query_components.shape)  # Print the shape of the query components

# ===============================================================
plane_result = pd.DataFrame(data = document_components
             , columns = ['principal component 1', 'principal component 2'])
plane_result['text'] = dataset
plane_result['hover_text'] = plane_result['text'].str.wrap(70).str.replace('\n', '<br>', regex=False)

# Visualize the PCA result with interactive hover labels.
fig = px.scatter(
  plane_result,
  x='principal component 1',
  y='principal component 2',
  custom_data=['hover_text'],
  title='PCA of Document Embeddings',
  labels={
    'principal component 1': 'Principal Component 1',
    'principal component 2': 'Principal Component 2',
  },
)
fig.update_traces(marker={'size': 10, 'opacity': 0.85})
fig.update_traces(hovertemplate='<b>Text</b><br>%{customdata[0]}<extra></extra>')
fig.add_trace(go.Scatter(
  x=query_components[:, 0],
  y=query_components[:, 1],
  mode='markers',
  marker=dict(size=16, color='crimson', symbol='star'),
  name='Query',
  customdata=[[q] for q in queries],
  hovertemplate='<b>Query</b><br>%{customdata[0]}<extra></extra>',
))
fig.update_layout(template='plotly_white')
fig.write_html('pca_document_embeddings.html')
fig.show()
