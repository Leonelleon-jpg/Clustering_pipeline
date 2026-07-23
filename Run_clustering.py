from AutomatedClustering import ClusteringAutomatization
import pandas as pd
from scipy.io import loadmat

# =============================================================================
# 1. CARGA DE DATOS
# =============================================================================
print("Cargando datos metabólicos...")

data = loadmat('DatosClustering_Norma2_diab.mat')
rxns_names = data['TodasLasReacciones'][:, 0]
names = data['nombresClustering'][0, :]
df_metabolico = pd.DataFrame(data['MatrizClustering'], columns=[f'{rxn}' for rxn in rxns_names], index=names)

# =============================================================================
# 2. INICIALIZAR Y EJECUTAR EL PIPELINE
# =============================================================================
pipeline = ClusteringAutomatization(data=df_metabolico, name='Flux Metabolic Models', seed=42)
# Ejecutamos todo el benchmark. 
# Definimos k_range de 2 a 5 para encontrar si hay 2, 3, 4 o 5 subfenotipos.
pipeline.execute_all(
    k_range=range(2,11), 
    components=50, 
    distance_metric='custom_binary', 
    custom_flux_distance='spearman_correlation',
    flux=0.7, 
    struct=0.3
    )

# =============================================================================
# 3. EXTRACCIÓN Y ANÁLISIS DE RESULTADOS
# =============================================================================
print("\n" + "="*60)
print("             TOP RESULTADOS POR ALGORITMO          ")
print("="*60)

algorithms = ['kmeans', 'kmedoids', 'spectral', 'hdbscan', 'agglomerative', 'dbscan', 'birch', 'gmm', 'optics', 'fcm']

dict_results = {}

for algorithm in algorithms:
    print(f"\n[TOP {algorithm.upper()}]")
    df_algorithm = pipeline.get_results_df(algorithm=algorithm, data_type='all')
    print(df_algorithm.head(3))

    df_algorithm.to_csv(f'{algorithm.upper()} results of best clusters.csv')

    dict_results[algorithm] = df_algorithm

pipeline.graphics_clusters() 