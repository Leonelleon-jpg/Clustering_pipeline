from AutomatedClustering import ClusteringAutomatization
import pandas as pd
import numpy as np
import umap
import matplotlib.pyplot as plt
from scipy.io import loadmat

def flatten_matlab_1d(obj):
    """Convert MATLAB object arrays like array(['GSM...'], dtype='<U10')
    into a plain Python string Index for pandas alignment.
    """
    out = []
    for item in np.ravel(obj):
        if isinstance(item, np.ndarray):
            if item.size == 0:
                out.append('')
            else:
                out.append(str(item.reshape(-1)[0]))
        elif isinstance(item, bytes):
            out.append(item.decode('utf-8'))
        else:
            out.append(str(item))
    return out

def flatten_reaction_names(obj):
    """Convert reaction names from MATLAB arrays to plain column labels."""
    out = []
    for item in np.ravel(obj):
        if isinstance(item, np.ndarray):
            if item.size == 0:
                out.append('')
            else:
                out.append(str(item.reshape(-1)[0]))
        elif isinstance(item, bytes):
            out.append(item.decode('utf-8'))
        else:
            out.append(str(item))
    return out

# =============================================================================
# 1. CARGA DE DATOS
# =============================================================================
print("Cargando datos metabólicos...")

data = loadmat('DatosClustering_Norma2_Diabético_todos.mat')
rxns_names = flatten_reaction_names(data['TodasLasReacciones'][:, 0])
mat_names = flatten_matlab_1d(data['nombresClustering'][0, :])
df_metabolico_main = pd.DataFrame(data['MatrizClustering'], columns=rxns_names, index=mat_names)

# =============================================================================
# 2. INICIALIZAR Y EJECUTAR EL PIPELINE
# =============================================================================
metric = 'custom'
distance_type = 'cosine'
flux = 0.7
struct = 0.3
pipeline = ClusteringAutomatization(data=df_metabolico_main, name='Flux Metabolic Models', seed=42)
pipeline.preprocess()
pipeline.distance_subjects(method=metric, alpha=flux, beta=struct, custom_flux_distance=distance_type)


# 3. UMAP
reducer = umap.UMAP(
    n_components=2,
    n_neighbors=10,
    min_dist=0.1,
    metric="precomputed",
    spread=2.0,
    random_state=42
)

embedding = reducer.fit_transform(pipeline.distance_matrix)

# 4. Visualización global
plt.figure(figsize=(8, 6))

plt.scatter(
    embedding[:, 0],
    embedding[:, 1],
    s=25,
    alpha=0.75
)

plt.xlabel("UMAP 1")
plt.ylabel("UMAP 2")
plt.title("Global metabolic flux structure")

plt.tight_layout()
plt.show()