from AutomatedClustering import ClusteringAutomatization
import pandas as pd
import numpy as np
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

data = loadmat('DatosClustering_Norma2_Controles_todos.mat')
rxns_names = flatten_reaction_names(data['TodasLasReacciones'][:, 0])
mat_names = flatten_matlab_1d(data['nombresClustering'][0, :])
df_metabolico_sec = pd.DataFrame(data['MatrizClustering'], columns=rxns_names, index=mat_names)

clinicos_path = r'C:\Users\leole\OneDrive\Documentos\Thesis\data_base\datos_clinicos_paper_v2.csv'
df_clinicos = pd.read_csv(clinicos_path).set_index('ID_Muestra')

# =============================================================================
# 2. INICIALIZAR Y EJECUTAR EL PIPELINE
# =============================================================================
metric = 'custom'
distance_type = 'cosine'
pipeline = ClusteringAutomatization(data=df_metabolico_main, name='Flux Metabolic Models', seed=42)
# Ejecutamos todo el benchmark. 
# Definimos k_range de 2 a 5 para encontrar si hay 2, 3, 4 o 5 subfenotipos.
pipeline.execute_all(
    k_range=range(2,11), 
    components=50, 
    distance_metric=metric, 
    custom_flux_distance=distance_type,
    flux=0.7, 
    struct=0.3
    )

# =============================================================================
# 3. EXTRACCIÓN Y ANÁLISIS DE RESULTADOS
# =============================================================================
pipeline.get_clusters_performance_and_best_clusters()

pipeline.get_labels_best_clusters()

# Keep only the clinical rows whose sample IDs match the metabolic matrix
# and project one clinical label column into the UMAP visualization.
df_clinicos['hba1c status'] = ['controlled' if status < 6 else 'non-controlled' for status in df_clinicos['hba1c (%)']]
label_col = 'disease'
labels = df_clinicos.loc[df_metabolico_main.index, label_col]

pipeline.graphics_clusters(labels, name=label_col)