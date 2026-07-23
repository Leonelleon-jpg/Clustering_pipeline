import pandas as pd
import numpy as np
from scipy.io import loadmat
from scipy.spatial.distance import pdist, squareform
from sklearn.preprocessing import MinMaxScaler

data = loadmat('DatosClustering_Norma2_oldModels.mat')
rxns_names = data['TodasLasReacciones'][:, 0]
names = data['nombresClustering'][0, :]
df_metabolico = pd.DataFrame(data['MatrizClustering'], columns=[f'{rxn}' for rxn in rxns_names], index=names)

preprocess_data = (df_metabolico - df_metabolico.mean()) / (df_metabolico.std() + 1e-9)

def calculate_jaccard_metabolic_distance(u, v):
    mask_u = ~np.isnan(u)
    mask_v = ~np.isnan(v)
    shared_presence = np.logical_and(mask_u, mask_v)
    union_presence = np.logical_or(mask_u, mask_v)
            
    if np.sum(union_presence) == 0:
        dist_struct = 1.0
    else:
        dist_struct = 1.0 - (np.sum(shared_presence) / np.sum(union_presence))
    
    return dist_struct
    
def calculate_rmse_metabolic_distance(u, v):
    mask_u = ~np.isnan(u)
    mask_v = ~np.isnan(v)
    shared_presence = np.logical_and(mask_u, mask_v)
    shared_indices = np.where(shared_presence)[0]
            
    if len(shared_indices) == 0:
            dist_flux = 1.0  
    else:
        flujos_u = u[shared_indices]   
        flujos_v = v[shared_indices]
        # RMSE 
        dist_flux = np.sqrt(np.sum((flujos_u - flujos_v) ** 2) / len(shared_indices)) 
        # MAE 
        #dist_flux = np.sum((flujos_u - flujos_v)) / len(shared_indices)
    
    return dist_flux


def distance_subjects(data, alpha=0.5, beta=0.5): 
    """Calcula la matriz de distancias biológicas."""
    
    distancias_jaccard = pdist(data.values, metric=calculate_jaccard_metabolic_distance)
    matriz_cruda = squareform(distancias_jaccard)
    distance_jaccard = np.clip(matriz_cruda, a_min=0, a_max=None)

    distancias_rmse = pdist(data.values, metric=calculate_rmse_metabolic_distance)
    matriz_cruda = squareform(distancias_rmse)
    distance_rmse = np.clip(matriz_cruda, a_min=0, a_max=None)
            
    # Scale both matrices globally to preserve symmetry
    min_j, max_j = distance_jaccard.min(), distance_jaccard.max()
    min_r, max_r = distance_rmse.min(), distance_rmse.max()
    distance_jaccard_trans = (distance_jaccard) / (max_j)
    distance_rmse_trans = (distance_rmse) / (max_r)

    np.fill_diagonal(distance_jaccard_trans, 0.0)
    np.fill_diagonal(distance_rmse_trans, 0.0)

    distance_matrix = (distance_rmse_trans * alpha) + (distance_jaccard_trans * beta)


    print(f"Matriz de distancias completadas.")

    return distance_jaccard, distance_rmse, distance_matrix

distance_jaccard, distance_rmse, distance_total = distance_subjects(data=preprocess_data)

