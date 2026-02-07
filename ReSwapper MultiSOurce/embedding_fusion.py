#%%
import numpy as np
import torch
import torch.nn as nn
import cv2
from sklearn.decomposition import PCA
#%%
class EmbeddingFusion:

    def __init__(self, embedding_dim = 512):
        self.embedding_dim = embedding_dim

    def fn_fusion(self, embeddings):
        # Ensure shape is [N, 512]
        if len(embeddings.shape) == 1:
            embeddings = embeddings.reshape(1, -1)

        unified = np.mean(embeddings, axis=0)

        # normalizer

        unified = unified / np.linalg.norm(unified)

        return unified.reshape(1, -1)

#%%
def tester():

    # dummy embeddings

    num_sources = 5
    embeddings = np.random.randn(num_sources, 512)

    # simulating arcface
    embeddings = embeddings / np.linalg.norm(embeddings, axis=1, keepdims=True)

    fusion = EmbeddingFusion()
    embeddings = fusion.fn_fusion(embeddings)

    print(embeddings.shape)
#%%
if __name__ == "__main__":
    tester()