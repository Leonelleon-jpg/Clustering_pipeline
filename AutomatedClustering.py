import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler
from scipy.spatial.distance import pdist, squareform
from scipy.stats import rankdata
from sklearn.metrics.pairwise import nan_euclidean_distances
from sklearn.manifold import MDS, Isomap  
import umap
from sklearn.decomposition import KernelPCA
from kneed import KneeLocator
from sklearn.cluster import KMeans, DBSCAN, HDBSCAN, Birch, SpectralClustering, AgglomerativeClustering, OPTICS
from sklearn.mixture import GaussianMixture
from sklearn_extra.cluster import KMedoids
from sklearn.neighbors import NearestNeighbors
import skfuzzy as fuzz 
from sklearn.metrics import silhouette_score, davies_bouldin_score
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os
import re
import warnings

warnings.filterwarnings("ignore")

class ClusteringAutomatization:
    def __init__(self, data, name='Dataset', seed=42, output_dir='.'):
        self.data = data
        self.name = name
        self.output_dir = output_dir
        self.scaled_data = None  
        self.distance_matrix = None 
        self.affinity_matrix = None
        self.mds_data = None     
        self.umap_data = None
        self.isomap_data = None   
        self.kpca_data = None    
        self.seed = seed 
        
        self.history = {}
        base_algorithms = ['kmeans', 'birch', 'gmm', 'dbscan', 'hdbscan', 'agglomerative', 'spectral', 'kmedoids', 'optics', 'fcm']
        spaces = ['mds', 'umap', 'isomap', 'kpca']
        
        for algo in base_algorithms:
            for space in spaces:
                self.history[f'{algo}_{space}'] = []
                
        for algo in ['dbscan', 'hdbscan', 'agglomerative', 'kmedoids', 'optics']:
            self.history[f'{algo}_distance'] = []
        self.history['spectral_affinity'] = []

    def _alg_dir(self, algorithm_name):
        path = os.path.join(self.output_dir, algorithm_name)
        os.makedirs(path, exist_ok=True)
        return path

    def preprocess(self):
        self.scaled_data = (self.data - self.data.mean()) / (self.data.std() + 1e-9)

    def calculate_jaccard_metabolic_distance(self, u, v):
        mask_u = ~np.isnan(u)
        mask_v = ~np.isnan(v) 
        shared_presence = np.logical_and(mask_u, mask_v)
        union_presence = np.logical_or(mask_u, mask_v)
        if np.sum(union_presence) == 0:
            return 1.0
        jaccard_distance = 1.0 - (np.sum(shared_presence) / np.sum(union_presence))

        return max(0, jaccard_distance)
    
    def calculate_rmse_metabolic_distance(self, u, v):
        mask_u = ~np.isnan(u)
        mask_v = ~np.isnan(v)
        shared_presence = np.logical_and(mask_u, mask_v)
        shared_indices = np.where(shared_presence)[0]
        if len(shared_indices) == 0:
            return 1.0  
        flujos_u = u[shared_indices]   
        flujos_v = v[shared_indices]
        
        return np.sqrt(np.sum((flujos_u - flujos_v) ** 2) / len(shared_indices)) 
    
    def calculate_manhattan_metabolic_distance(self, u, v):
        mask_u = ~np.isnan(u)
        mask_v = ~np.isnan(v)
        shared_presence = np.logical_and(mask_u, mask_v)
        shared_indices = np.where(shared_presence)[0]
        if len(shared_indices) == 0:
            return 1.0  
        flujos_u = u[shared_indices]   
        flujos_v = v[shared_indices]
        
        return np.sum(abs(flujos_u - flujos_v)) / len(shared_indices) 

    def calculate_cosine_metabolic_distance(self, u, v):
        mask_u = ~np.isnan(u)
        mask_v = ~np.isnan(v)
        shared_presence = np.logical_and(mask_u, mask_v)
        shared_indices = np.where(shared_presence)[0]
        
        # 1. Ajuste a distancia máxima real (2.0) si no comparten nada
        if len(shared_indices) == 0:
            return 2.0  
            
        flujos_u = u[shared_indices]   
        flujos_v = v[shared_indices]
        
        dot_product = np.dot(flujos_u, flujos_v)
        norm_u = np.linalg.norm(flujos_u)
        norm_v = np.linalg.norm(flujos_v)

        # 2. Ajuste a distancia máxima real (2.0) si los flujos son todos cero absoluto
        if norm_u == 0 or norm_v == 0:
            return 2.0
        
        # Distancia coseno teórica
        dist_cosine = 1.0 - (dot_product / (norm_u * norm_v))
        
        # 3. Blindaje contra errores de punto flotante (evita números negativos minúsculos)
        return max(0.0, dist_cosine)

    def calculate_pearson_metabolic_distance(self, u, v):
        mask_u = ~np.isnan(u)
        mask_v = ~np.isnan(v)
        shared_presence = np.logical_and(mask_u, mask_v)
        shared_indices = np.where(shared_presence)[0]
        
        # 1. Si no comparten absolutamente ninguna ruta, distancia máxima (opuestos)
        if len(shared_indices) == 0:
            return 2.0  
            
        flujos_u = u[shared_indices]   
        flujos_v = v[shared_indices]
            
        # 2. CENTRAR LOS DATOS (Esta es la magia de Pearson vs Coseno)
        mean_u = np.mean(flujos_u)
        mean_v = np.mean(flujos_v)
        
        u_centered = flujos_u - mean_u
        v_centered = flujos_v - mean_v
        
        # 3. Calcular producto punto y normas sobre los datos centrados
        dot_product = np.dot(u_centered, v_centered)
        norm_u = np.linalg.norm(u_centered)
        norm_v = np.linalg.norm(v_centered)
        
        # 4. Regla de Varianza Cero (¡Muy importante en biología!)
        # Si un paciente tiene el MISMO valor en todas sus rutas compartidas 
        # (varianza = 0), la correlación matemática no existe. 
        # Asignamos 1.0 que significa "Neutral / Sin correlación".
        if norm_u == 0 or norm_v == 0:
            return 1.0
            
        # 5. Distancia de correlación teórica
        dist_pearson = 1.0 - (dot_product / (norm_u * norm_v))
        
        # 6. Blindaje contra errores de punto flotante (evita negativos como -1e-16)
        return max(0.0, dist_pearson)

    def calculate_spearman_metabolic_distance(self, u, v):
        mask_u = ~np.isnan(u)
        mask_v = ~np.isnan(v)
        shared_presence = np.logical_and(mask_u, mask_v)
        shared_indices = np.where(shared_presence)[0]
        
        # 1. Si no comparten absolutamente ninguna ruta, distancia máxima
        if len(shared_indices) == 0:
            return 2.0  
            
        flujos_u = u[shared_indices]   
        flujos_v = v[shared_indices]
        
        # 2. CONVERTIR A RANGOS (La magia de Spearman)
        # Transforma los flujos (ej. [0.5, 9.2, -1.5]) en jerarquías (ej. [2, 3, 1])
        rank_u = rankdata(flujos_u)
        rank_v = rankdata(flujos_v)
        
        # 3. Aplicar Pearson sobre los rangos (Centrar a la media del rango)
        mean_u = np.mean(rank_u)
        mean_v = np.mean(rank_v)
        
        u_centered = rank_u - mean_u
        v_centered = rank_v - mean_v
        
        # 4. Calcular producto punto y normas
        dot_product = np.dot(u_centered, v_centered)
        norm_u = np.linalg.norm(u_centered)
        norm_v = np.linalg.norm(v_centered)
        
        # 5. Regla de Varianza Cero
        # Ocurre si todos los flujos compartidos tenían exactamente el mismo valor,
        # por lo que todos recibieron el mismo rango (ej. rango 1.5 para todos).
        if norm_u == 0 or norm_v == 0:
            return 1.0
            
        # 6. Distancia de correlación teórica
        dist_spearman = 1.0 - (dot_product / (norm_u * norm_v))
        
        # 7. Blindaje contra errores de punto flotante
        return max(0.0, dist_spearman)

    def gower_distance_correct(self, df):
        X = df.values
        n_samples, n_features = X.shape
        ranges = np.nanmax(X, axis=0) - np.nanmin(X, axis=0)
        ranges[ranges == 0] = 1.0
        dist_matrix = np.zeros((n_samples, n_samples))
        for i in range(n_samples):
            for j in range(n_samples):
                if i == j: continue
                diff = np.abs(X[i] - X[j]) / ranges
                valid_mask = ~np.isnan(diff)
                if np.any(valid_mask):
                    dist_matrix[i, j] = np.sum(diff[valid_mask]) / np.sum(valid_mask)
                else:
                    dist_matrix[i, j] = 1.0 
        return dist_matrix

    def compute_jaccard_matrix(self):
        distancias_jaccard = pdist(self.scaled_data.values, metric=self.calculate_jaccard_metabolic_distance)
        distance_jaccard = np.clip(squareform(distancias_jaccard), a_min=0, a_max=None)
        np.fill_diagonal(distance_jaccard, 0.0)
        return distance_jaccard

    def compute_custom_flux_matrix(self, distance='euclidean'):
        if distance == 'euclidean':
            distance_flux = squareform(pdist(self.scaled_data.values, metric=self.calculate_rmse_metabolic_distance))
        elif distance == 'manhattan':
            distance_flux = squareform(pdist(self.scaled_data.values, metric=self.calculate_manhattan_metabolic_distance))
        elif distance == 'cosine':
            distance_flux = squareform(pdist(self.scaled_data.values, metric=self.calculate_cosine_metabolic_distance))
        elif distance == 'pearson_correlation':
            distance_flux = squareform(pdist(self.scaled_data.values, metric=self.calculate_pearson_metabolic_distance))
        elif distance == 'spearman_correlation':
            distance_flux = squareform(pdist(self.scaled_data.values, metric=self.calculate_spearman_metabolic_distance))
        else:
            raise ValueError(f"Métrica no reconocida: '{distance}'.")

        distance_flux = np.clip(distance_flux, a_min=0, a_max=None)
        max_d = distance_flux.max()
        distance_flux_trans = distance_flux / (max_d + 1e-9)
        np.fill_diagonal(distance_flux_trans, 0.0)
        return distance_flux_trans

    def calculate_distance(self, alpha=0.5, beta=0.5, distance='euclidean'):
        distance_jaccard = self.compute_jaccard_matrix()
        try:
            distance_flux_trans = self.compute_custom_flux_matrix(distance=distance)
        except ValueError:
            print('Métrica no reconocida, ingresarla de nuevo.')
            return

        distance_total = (distance_flux_trans * alpha) + (distance_jaccard * beta)
        np.fill_diagonal(distance_total, 0.0)
        
        return np.clip(distance_total, a_min=0, a_max=None)
    
    def calculate_binary_distance(self, alpha=0.5, beta=0.5, distance='euclidean'):
        df_binary = self.data.notna().astype(int)
        distance_jaccard = squareform(pdist(df_binary, metric='jaccard'))
        df_flux = self.data.fillna(0.0)
        scaler = RobustScaler(with_centering=False)
        flujos_escalados = scaler.fit_transform(df_flux)
        if distance == 'euclidean':
            distance_flux = squareform(pdist(flujos_escalados, metric='euclidean'))
        elif distance == 'manhattan':
            distance_flux = squareform(pdist(flujos_escalados, metric='cityblock'))
        elif distance == 'cosine': 
            distance_flux = squareform(pdist(flujos_escalados, metric='cosine'))
        elif distance == 'pearson_correlation':
            distance_flux = squareform(pdist(flujos_escalados, metric='correlation'))
        elif distance == 'spearman_correlation':
            flujos_jerarquizados = rankdata(flujos_escalados, axis=1)
            distance_flux = squareform(pdist(flujos_jerarquizados, metric='correlation'))
        else: 
            print('Métrica no reconocida, ingresarla de nuevo.')
            return
        max_flujo = distance_flux.max()
        distance_flux_trans = distance_flux / (max_flujo + 1e-9) if max_flujo > 0 else distance_flux
        distance_total = (alpha * distance_flux_trans) + (beta * distance_jaccard)
        np.fill_diagonal(distance_total, 0.0)
        return np.clip(distance_total, a_min=0, a_max=None)
    
    def set_distance_matrix(self, distance_matrix, kernel_gamma_multiplier=1.0):
        self.distance_matrix = np.clip(distance_matrix, a_min=0, a_max=None)
        self.distance_matrix = (self.distance_matrix + self.distance_matrix.T) / 2.0
        np.fill_diagonal(self.distance_matrix, 0.0)
        mediana_dist = np.median(self.distance_matrix)
        if mediana_dist == 0: 
            mediana_dist = np.mean(self.distance_matrix) + 1e-9
        sigma = mediana_dist * kernel_gamma_multiplier
        self.affinity_matrix = np.exp(-(self.distance_matrix ** 2) / (2.0 * (sigma ** 2)))
        self.affinity_matrix = (self.affinity_matrix + self.affinity_matrix.T) / 2.0

    def distance_subjects(self, method='custom', kernel_gamma_multiplier=1.0, alpha=0.5, beta=0.5, custom_flux_distance='euclidean'):
        print(f"Calculando la matriz de distancias usando el método: {method.upper()}...")
        if method == 'custom':
            dist_matrix = self.calculate_distance(alpha=alpha, beta=beta, distance=custom_flux_distance)

        elif method == 'custom_binary':
            dist_matrix = self.calculate_binary_distance(alpha=alpha, beta=beta, distance=custom_flux_distance)

        elif method == 'nan_euclidean':
            dist_matrix = nan_euclidean_distances(self.scaled_data.values)
        
        elif method == 'gower':
            dist_matrix = self.gower_distance_correct(self.scaled_data)
        else:
            raise ValueError(f"Método de distancia no reconocido: '{method}'.")

        self.set_distance_matrix(dist_matrix, kernel_gamma_multiplier=kernel_gamma_multiplier)

    def execute_mds(self, components):
        mds = MDS(n_components=components, metric=True, dissimilarity='precomputed', random_state=self.seed, normalized_stress='auto', n_jobs=-1)
        self.mds_data = mds.fit_transform(self.distance_matrix)

    def execute_umap(self, components):
        reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, n_components=components, metric='precomputed', random_state=self.seed)
        self.umap_data = reducer.fit_transform(self.distance_matrix)

    def execute_isomap(self, components, n_neighbors=20):
        n_neighbors = min(n_neighbors, max(1, self.distance_matrix.shape[0] - 1))
        n_components = min(components, max(1, self.distance_matrix.shape[0] - 1))
        isomap = Isomap(n_neighbors=n_neighbors, n_components=n_components, metric='precomputed', n_jobs=-1)
        try:
            self.isomap_data = isomap.fit_transform(self.distance_matrix)
        except ValueError as exc:
            if 'negative eigenvalues' in str(exc):
                warnings.warn(
                    'Isomap failed because the precomputed distance matrix is not PSD or not Euclidean. '
                    'Falling back to MDS for the isomap embedding.'
                )
                self.isomap_data = MDS(
                    n_components=n_components,
                    metric=True,
                    dissimilarity='precomputed',
                    random_state=self.seed,
                    normalized_stress='auto',
                    n_jobs=-1
                ).fit_transform(self.distance_matrix)
            else:
                raise

    def execute_kpca(self, components):
        kpca = KernelPCA(n_components=components, kernel='precomputed', eigen_solver='dense', remove_zero_eig=True, random_state=self.seed, n_jobs=-1)
        self.kpca_data = kpca.fit_transform(self.affinity_matrix)

    def _calculate_balance_metrics(self, labels):
        clústeres_válidos = labels[labels != -1]
        if len(clústeres_válidos) == 0: return [0], 0.0, 0.0
        conteo_clusters = np.bincount(clústeres_válidos)
        conteo_clusters = conteo_clusters[conteo_clusters > 0]
        proporciones = conteo_clusters / np.sum(conteo_clusters)
        k_real = len(conteo_clusters)
        entropy = -np.sum(proporciones * np.log2(proporciones + 1e-9))
        norm_entropy = entropy / np.log2(k_real) if k_real > 1 else 0.0
        min_size_pct = (np.min(conteo_clusters) / len(labels)) * 100
        return conteo_clusters, norm_entropy, min_size_pct

    def _evaluate_clustering(self, data, labels, is_distance=False, is_affinity=False):
        """Calcula Silhouette sobre self.distance_matrix, Silhouette en el espacio de entrenamiento,
        Davies-Bouldin (solo en espacios euclidianos) y métricas de balance excluyendo ruido (-1)."""
        if self.distance_matrix is None:
            raise ValueError("self.distance_matrix no ha sido calculada. Ejecuta distance_subjects() primero.")

        non_noise_idx = np.where(labels != -1)[0]
        valid_labels = labels[non_noise_idx]
        n_clusters = len(np.unique(valid_labels))

        if n_clusters <= 1 or n_clusters >= len(non_noise_idx):
            return -1.0, -1.0, np.nan, [0], 0.0, 0.0

        dist_sub = self.distance_matrix[np.ix_(non_noise_idx, non_noise_idx)]
        sil_distance = silhouette_score(X=dist_sub, labels=valid_labels, metric='precomputed')

        if is_distance:
            sil_space = sil_distance
            dbi = np.nan
        elif is_affinity:
            affinity_dist_sub = (1.0 - data)[np.ix_(non_noise_idx, non_noise_idx)]
            sil_space = silhouette_score(X=affinity_dist_sub, labels=valid_labels, metric='precomputed')
            dbi = np.nan
        else:
            sil_space = silhouette_score(X=data[non_noise_idx], labels=valid_labels, metric='euclidean')
            dbi = davies_bouldin_score(data[non_noise_idx], valid_labels)

        conteo, norm_entropy, min_size_pct = self._calculate_balance_metrics(labels)
        return sil_distance, sil_space, dbi, conteo, norm_entropy, min_size_pct

    # ==========================================================
    # ALGORITMOS ACTUALIZADOS (SILHOUETTE SOBRE self.distance_matrix)
    # ==========================================================
    
    def run_kmeans(self, data, label, k_range):
        out_dir = self._alg_dir('KMEANS')
        df_data = {}
        for k in k_range:
            km = KMeans(n_clusters=k, n_init=10, random_state=self.seed)
            labels = km.fit_predict(data)
            sil, sil_space, dbi, conteo, norm_entropy, min_size_pct = self._evaluate_clustering(data, labels)
            df_data[f'k: {k}'] = labels
            self.history[f'kmeans_{label}'].append({
                'data_type': label, 'k': k, 'silhouette': sil, 'silhouette_space': sil_space,
                'davies_bouldin': dbi, 'entropy_balance': norm_entropy,
                'min_cluster_pct': min_size_pct, 'cluster_sizes': conteo
            })
        pd.DataFrame(df_data, index=self.data.index).to_csv(os.path.join(out_dir, f'KMEANS_{label}_labels.csv'))

    def run_birch(self, data, label, k_range):
        out_dir = self._alg_dir('BIRCH')
        df_data = {}
        for k in k_range:
            try:
                brc = Birch(n_clusters=k)
                labels = brc.fit_predict(data)
                sil, sil_space, dbi, conteo, norm_entropy, min_size_pct = self._evaluate_clustering(data, labels)
                df_data[f'k: {k}'] = labels
                self.history[f'birch_{label}'].append({
                    'data_type': label, 'k': k, 'silhouette': sil, 'silhouette_space': sil_space,
                    'davies_bouldin': dbi, 'entropy_balance': norm_entropy,
                    'min_cluster_pct': min_size_pct, 'cluster_sizes': conteo
                })
            except: continue
        pd.DataFrame(df_data, index=self.data.index).to_csv(os.path.join(out_dir, f'BIRCH_{label}_labels.csv'))

    def run_gmm(self, data, label, k_range):
        out_dir = self._alg_dir('GMM')
        cov_options = ['full', 'tied', 'diag', 'spherical']
        df_data = {}
        for k in k_range:
            for cov in cov_options:
                try:
                    gmm = GaussianMixture(n_components=k, covariance_type=cov, random_state=self.seed) 
                    labels = gmm.fit_predict(data)
                    sil, sil_space, dbi, conteo, norm_entropy, min_size_pct = self._evaluate_clustering(data, labels)
                    df_data[f'k: {k}, covariance: {cov}'] = labels
                    self.history[f'gmm_{label}'].append({
                        'data_type': label, 'k': k, 'covariance': cov,
                        'silhouette': sil, 'silhouette_space': sil_space, 'davies_bouldin': dbi,
                        'entropy_balance': norm_entropy, 'min_cluster_pct': min_size_pct, 'cluster_sizes': conteo})
                except: continue
        pd.DataFrame(df_data, index=self.data.index).to_csv(os.path.join(out_dir, f'GMM_{label}_labels.csv'))       

    def find_knee_eps(self, data, k_neighbors, is_distance):
        metric = 'precomputed' if is_distance else 'minkowski'
        neigh = NearestNeighbors(n_neighbors=k_neighbors, metric=metric)
        nbrs = neigh.fit(data)
        distances, _ = nbrs.kneighbors(data)
        k_distances = np.sort(distances[:, k_neighbors-1])
        knee = KneeLocator(range(len(k_distances)), k_distances, S=1.0, curve='convex', direction='increasing')
        return k_distances[knee.knee] if knee.knee else np.mean(k_distances)

    def run_dbscan_grid_search(self, data, label, is_distance):
        out_dir = self._alg_dir('DBSCAN')
        min_pts_options = [2, 3, 4, 5, 6, 7, 8, 9]
        df_data = {}
        for min_pts in min_pts_options:
            try: knee_eps = self.find_knee_eps(data, min_pts, is_distance)
            except: continue
            eps_range = np.linspace(knee_eps * 0.5, knee_eps * 1.5, 6)
            for eps in eps_range:
                if eps <= 0: continue
                metric_param = 'precomputed' if is_distance else 'euclidean'
                db = DBSCAN(eps=eps, min_samples=min_pts, metric=metric_param)
                labels = db.fit_predict(data)
                
                n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
                n_noise = list(labels).count(-1)
                noise_percentage = (n_noise * 100) / len(labels)
                
                sil, sil_space, dbi, conteo, norm_entropy, min_size_pct = self._evaluate_clustering(
                    data, labels, is_distance=is_distance
                )
                if n_clusters > 1:
                    df_data[f'min_samples: {min_pts}, eps: {eps}'] = labels
                
                self.history[f'dbscan_{label}'].append({
                    'data_type': label, 'min_samples': min_pts, 'eps': eps, 'k': n_clusters,
                    'n_noise': n_noise, 'silhouette': sil, 'silhouette_space': sil_space,
                    'davies_bouldin': dbi, 'entropy_balance': norm_entropy,
                    'noise_percentage': noise_percentage, 'min_cluster_pct': min_size_pct, 'cluster_sizes': conteo
                })
        pd.DataFrame(df_data, index=self.data.index).to_csv(os.path.join(out_dir, f'DBSCAN_{label}_labels.csv')) 

    def run_hdbscan_grid_search(self, data, label, is_distance=None):
        out_dir = self._alg_dir('HDBSCAN')
        if is_distance is None:
            is_distance = (label == 'distance')
        metric_param = 'precomputed' if is_distance else 'euclidean'
        min_cluster_options = [5, 10, 15, 20, 25, 30]
        min_samples_options = [2, 5, 10, 15] 
        df_data = {}
        for mcs in min_cluster_options:
            for ms in min_samples_options:
                if ms > mcs: continue
                try:
                    clusterer = HDBSCAN(min_cluster_size=mcs, min_samples=ms, metric=metric_param, copy=True)
                    labels = clusterer.fit_predict(data)
                    n_clusters = len(np.unique(labels[labels != -1]))
                    noise_pct = (np.sum(labels == -1) * 100) / len(labels)

                    sil, sil_space, dbi, conteo, norm_entropy, min_size_pct = self._evaluate_clustering(
                        data, labels, is_distance=is_distance
                    )
                    if n_clusters > 1:
                        df_data[f'min_cluster: {mcs}, min_samples: {ms}'] = labels

                    self.history[f'hdbscan_{label}'].append({
                        'data_type': label, 'k': n_clusters,
                        'min_samples': ms, 'min_cluster': mcs, 'silhouette': sil,
                        'silhouette_space': sil_space, 'davies_bouldin': dbi,
                        'entropy_balance': norm_entropy, 'min_cluster_pct': min_size_pct, 
                        'noise_percentage': noise_pct, 'cluster_sizes': conteo
                    })
                except: continue
        pd.DataFrame(df_data, index=self.data.index).to_csv(os.path.join(out_dir, f'HDBSCAN_{label}_labels.csv')) 

    def run_agglomerative(self, data, label, k_range, is_distance):
        out_dir = self._alg_dir('AGGLOMERATIVE')
        df_data = {}
        for k in k_range:
            try:
                linkage_param = 'average' if is_distance else 'ward'
                metric_param = 'precomputed' if is_distance else 'euclidean'
                agg = AgglomerativeClustering(n_clusters=k, metric=metric_param, linkage=linkage_param)
                labels = agg.fit_predict(data)
                
                sil, sil_space, dbi, conteo, norm_entropy, min_size_pct = self._evaluate_clustering(
                    data, labels, is_distance=is_distance
                )
                df_data[f'k: {k}'] = labels
                self.history[f'agglomerative_{label}'].append({
                    'data_type': label, 'k': k, 'silhouette': sil, 'silhouette_space': sil_space,
                    'davies_bouldin': dbi, 'entropy_balance': norm_entropy,
                    'min_cluster_pct': min_size_pct, 'cluster_sizes': conteo
                })
            except: continue
        pd.DataFrame(df_data, index=self.data.index).to_csv(os.path.join(out_dir, f'AGGLOMERATIVE_{label}_labels.csv'))

    def run_spectral(self, data, label, k_range, is_affinity):
        out_dir = self._alg_dir('SPECTRAL')
        gamma_options = ['scale', 0.1, 1.0, 10.0] if not is_affinity else [None]
        df_data = {}
        for k in k_range:
            for gamma in gamma_options:
                try:
                    affinity_param = 'precomputed' if is_affinity else 'rbf'
                    kwargs = {'gamma': gamma} if not is_affinity and gamma is not None else {}
                    spec = SpectralClustering(n_clusters=k, affinity=affinity_param, random_state=self.seed, assign_labels='kmeans', **kwargs)
                    labels = spec.fit_predict(data)
                    
                    sil, sil_space, dbi, conteo, norm_entropy, min_size_pct = self._evaluate_clustering(
                        data, labels, is_affinity=is_affinity
                    )
                    df_data[f'k: {k}, gamma: {gamma}'] = labels
                    self.history[f'spectral_{label}'].append({
                        'data_type': label, 'k': k, 'gamma': gamma if not is_affinity else 'precomputed',
                        'silhouette': sil, 'silhouette_space': sil_space, 'davies_bouldin': dbi,
                        'entropy_balance': norm_entropy, 'min_cluster_pct': min_size_pct, 'cluster_sizes': conteo
                    })
                except: continue
        pd.DataFrame(df_data, index=self.data.index).to_csv(os.path.join(out_dir, f'SPECTRAL_{label}_labels.csv'))

    def run_kmedoids(self, data, label, k_range, is_distance):
        out_dir = self._alg_dir('KMEDOIDS')
        df_data = {}
        for k in k_range:
            try:
                metric_param = 'precomputed' if is_distance else 'euclidean'
                kmed = KMedoids(n_clusters=k, metric=metric_param, random_state=self.seed, method='pam')
                labels = kmed.fit_predict(data)
                
                sil, sil_space, dbi, conteo, norm_entropy, min_size_pct = self._evaluate_clustering(
                    data, labels, is_distance=is_distance
                )
                df_data[f'k: {k}'] = labels
                self.history[f'kmedoids_{label}'].append({
                    'data_type': label, 'k': k, 'silhouette': sil, 'silhouette_space': sil_space,
                    'davies_bouldin': dbi, 'entropy_balance': norm_entropy,
                    'min_cluster_pct': min_size_pct, 'cluster_sizes': conteo
                })
            except: continue
        pd.DataFrame(df_data, index=self.data.index).to_csv(os.path.join(out_dir, f'KMEDOIDS_{label}_labels.csv'))

    def run_optics_grid_search(self, data, label, is_distance):
        out_dir = self._alg_dir('OPTICS')
        df_data = {}
        N = len(data)
        min_samples_options = sorted(list(set([2, 3, max(4, int(0.02 * N)), max(5, int(0.05 * N)), max(6, int(0.08 * N))])))
        min_cluster_size_options = sorted(list(set([max(3, int(0.025 * N)), max(5, int(0.05 * N)), max(10, int(0.10 * N)), max(15, int(0.15 * N))])))
        xi_options = [0.05, 0.10] if N < 100 else ([0.02, 0.05, 0.08] if N < 500 else [0.01, 0.03, 0.05])

        matriz_ref = self.distance_matrix if is_distance else squareform(pdist(data, metric='euclidean'))
        dist_filtradas = matriz_ref[matriz_ref > 0]
        mediana_dist = np.median(dist_filtradas) if len(dist_filtradas) > 0 else 1.0
        eps_options = [mediana_dist * 0.25, mediana_dist * 0.5, mediana_dist * 0.75, mediana_dist * 1.0]
        metric_param = 'precomputed' if is_distance else 'euclidean'

        # ESTRATEGIA A: xi
        for ms in min_samples_options:
            for mcs in min_cluster_size_options:
                if mcs < ms: continue
                for xi in xi_options:
                    try:
                        optics = OPTICS(min_samples=ms, min_cluster_size=mcs, cluster_method='xi', xi=xi, metric=metric_param, n_jobs=-1)
                        labels = optics.fit_predict(data)
                        non_noise_idx = np.where(labels != -1)[0]
                        n_clusters = len(np.unique(labels[non_noise_idx]))
                        n_noise = list(labels).count(-1)
                        noise_pct = (n_noise * 100) / len(labels)

                        sil, sil_space, dbi, conteo, norm_entropy, min_size_pct = self._evaluate_clustering(
                            data, labels, is_distance=is_distance
                        )
                        if n_clusters > 1:
                            df_data[f'xi_ms: {ms}, mcs: {mcs}, xi: {xi}'] = labels

                        self.history[f'optics_{label}'].append({
                            'data_type': label, 'cluster_method': 'xi', 'min_samples': ms, 'min_cluster_size': mcs,
                            'xi': xi, 'eps': np.nan, 'k': n_clusters, 'n_noise': n_noise, 'noise_percentage': noise_pct,
                            'silhouette': sil, 'silhouette_space': sil_space, 'davies_bouldin': dbi,
                            'entropy_balance': norm_entropy, 'min_cluster_pct': min_size_pct, 'cluster_sizes': conteo
                        })
                    except: continue

        # ESTRATEGIA B: dbscan
        for ms in min_samples_options:
            for eps in eps_options:
                try:
                    optics = OPTICS(min_samples=ms, cluster_method='dbscan', eps=eps, metric=metric_param, n_jobs=-1)
                    labels = optics.fit_predict(data)
                    non_noise_idx = np.where(labels != -1)[0]
                    n_clusters = len(np.unique(labels[non_noise_idx]))
                    n_noise = list(labels).count(-1)
                    noise_pct = (n_noise * 100) / len(labels)

                    sil, sil_space, dbi, conteo, norm_entropy, min_size_pct = self._evaluate_clustering(
                        data, labels, is_distance=is_distance
                    )
                    if n_clusters > 1:
                        df_data[f'dbscan_ms: {ms}, eps: {eps:.3f}'] = labels

                    self.history[f'optics_{label}'].append({
                        'data_type': label, 'cluster_method': 'dbscan', 'min_samples': ms, 'min_cluster_size': np.nan,
                        'xi': np.nan, 'eps': eps, 'k': n_clusters, 'n_noise': n_noise, 'noise_percentage': noise_pct,
                        'silhouette': sil, 'silhouette_space': sil_space, 'davies_bouldin': dbi,
                        'entropy_balance': norm_entropy, 'min_cluster_pct': min_size_pct, 'cluster_sizes': conteo
                    })
                except: continue
        pd.DataFrame(df_data, index=self.data.index).to_csv(os.path.join(out_dir, f'OPTICS_{label}_labels.csv'))

    def run_fcm(self, data, label, k_range):
        out_dir = self._alg_dir('FCM')
        m_options = [1.0, 1.5, 2.0, 2.5]
        data_T = data.T 
        df_data = {}
        for k in k_range:
            for m in m_options:
                try:
                    cntr, u, u0, d, jm, p, fpc = fuzz.cluster.cmeans(data_T, c=k, m=m, error=1e-5, maxiter=2000, init=None, seed=self.seed)
                    labels = np.argmax(u, axis=0)
                    sil, sil_space, dbi, conteo, norm_entropy, min_size_pct = self._evaluate_clustering(data, labels)
                    df_data[f'k: {k}, m: {m}'] = labels
                    self.history[f'fcm_{label}'].append({
                        'data_type': label, 'k': k, 'm_fuzzifier': m, 'fpc': fpc,
                        'silhouette': sil, 'silhouette_space': sil_space, 'davies_bouldin': dbi,
                        'entropy_balance': norm_entropy, 'min_cluster_pct': min_size_pct, 'cluster_sizes': conteo
                    })
                except: continue
        pd.DataFrame(df_data, index=self.data.index).to_csv(os.path.join(out_dir, f'FCM_{label}_labels.csv'))

    # ==========================================================
    # ORQUESTADOR
    # ==========================================================
    
    def execute_all(
        self,
        k_range=range(2, 11),
        components=15,
        distance_metric='custom',
        flux=0.5,
        struct=0.5,
        custom_flux_distance='euclidean',
        precomputed_distance_matrix=None,
    ):
        np.random.seed(self.seed)
        if precomputed_distance_matrix is not None:
            self.set_distance_matrix(precomputed_distance_matrix)
        else:
            self.preprocess()
            self.distance_subjects(method=distance_metric, alpha=flux, beta=struct, custom_flux_distance=custom_flux_distance)
        
        self.execute_mds(components)
        self.execute_umap(components)
        self.execute_isomap(components) 
        self.execute_kpca(components)   
        
        print(f"\n[{self.name}] Iniciando Benchmark de Clustering...")
        spaces_to_evaluate = [
            ('mds', self.mds_data), ('umap', self.umap_data),
            ('isomap', self.isomap_data), ('kpca', self.kpca_data)      
        ]
        
        for label, dataset in spaces_to_evaluate:
            print(f"  > Corriendo algoritmos sobre espacio embebido: {label.upper()}")
            self.run_kmeans(dataset, label, k_range)
            self.run_birch(dataset, label, k_range)
            self.run_gmm(dataset, label, k_range)
            self.run_dbscan_grid_search(dataset, label, is_distance=False)
            self.run_hdbscan_grid_search(dataset, label, is_distance=False)
            self.run_agglomerative(dataset, label, k_range, is_distance=False)
            self.run_spectral(dataset, label, k_range, is_affinity=False)
            self.run_kmedoids(dataset, label, k_range, is_distance=False)
            self.run_optics_grid_search(dataset, label, is_distance=False)
            self.run_fcm(dataset, label, k_range)

        print("  > Corriendo algoritmos sobre matriz de Distancia Biológica directa")
        self.run_dbscan_grid_search(self.distance_matrix, 'distance', is_distance=True)
        self.run_hdbscan_grid_search(self.distance_matrix, 'distance', is_distance=True)
        self.run_agglomerative(self.distance_matrix, 'distance', k_range, is_distance=True)
        self.run_kmedoids(self.distance_matrix, 'distance', k_range, is_distance=True)
        self.run_optics_grid_search(self.distance_matrix, 'distance', is_distance=True)
        
        print("  > Corriendo algoritmo sobre matriz de Afinidad Espectral")
        self.run_spectral(self.affinity_matrix, 'affinity', k_range, is_affinity=True)
        print("\n" + "-"*40 + "\n¡Pipeline Completado Exitosamente!\n" + "-"*40) 

    def get_results_df(self, algorithm='kmeans', data_type='all'):
        df_list = []
        dist_key = 'affinity' if algorithm == 'spectral' else 'distance'
        keys_to_check = {
            'distance': f"{algorithm}_{dist_key}", 'mds': f"{algorithm}_mds",
            'umap': f"{algorithm}_umap", 'isomap': f"{algorithm}_isomap", 'kpca': f"{algorithm}_kpca"       
        }
        if data_type == 'all':
            for k, key in keys_to_check.items():
                if key in self.history and self.history[key]:
                    df_list.append(pd.DataFrame(self.history[key]))
        else:
            target_key = keys_to_check.get(data_type)
            if target_key and self.history[target_key]:
                df_list.append(pd.DataFrame(self.history[target_key]))
        if df_list:
            return pd.concat(df_list, ignore_index=True).sort_values(by='silhouette', ascending=False)
        return pd.DataFrame()
    
    def get_clusters_performance_and_best_clusters(self):
        print("\n" + "="*60)
        print("             TOP RESULTADOS POR ALGORITMO          ")
        print("="*60)

        algorithms = ['kmeans', 'kmedoids', 'spectral', 'hdbscan', 'agglomerative', 'dbscan', 'birch', 'gmm', 'optics', 'fcm']

        dict_results = {}

        for algorithm in algorithms:
            print(f"\n[TOP {algorithm.upper()}]")
            df_algorithm = self.get_results_df(algorithm=algorithm, data_type='all')
            if df_algorithm.empty:
                continue

            out_dir = self._alg_dir(algorithm.upper())
            
            # 1. ELIMINAR DISTRIBUCIONES CLONADAS
            # Si coinciden en reducción, silueta y tamaños, es literalmente la misma agrupación.
            # Nos quedamos con la primera aparición (keep='first').

            # 1. CREAR COLUMNA TEMPORAL EN FORMATO TEXTO PARA PODER FILTRAR
            df_algorithm['cluster_sizes_str'] = df_algorithm['cluster_sizes'].astype(str)
            columnas_clave = ['data_type', 'silhouette', 'cluster_sizes_str', 'davies_bouldin']
            df_unicos = df_algorithm.drop_duplicates(subset=columnas_clave, keep='first')
            
            print(df_unicos.head(3))
            # Guardar todos los resultados pero ya sin repeticiones fantasma
            df_unicos.to_csv(os.path.join(out_dir, f'{algorithm.upper()}_performance_clusters_all.csv'))

            # 2. APLICAR TUS FILTROS SOBRE LOS DATOS ÚNICOS
            if 'noise_percentage' in df_unicos.columns:
                df_best = df_unicos[(df_unicos['min_cluster_pct'] >= 5.0) & (df_unicos['noise_percentage'] <= 5.0)].head(10)
            else:
                df_best = df_unicos[df_unicos['min_cluster_pct'] >= 5.0].head(10)

            # Guardar el verdadero Top 10 diverso
            df_best.to_csv(os.path.join(out_dir, f'{algorithm.upper()}_best_performance_clusters.csv'))
            dict_results[algorithm] = df_best

        return dict_results

    def search_specific_column(self, alg, row, columns):
            """Busca la columna exacta considerando todos los hiperparámetros."""
            valid_cols = [c for c in columns if c.lower() not in ['unnamed: 0', 'index', 'id']]
            
            if alg == 'FCM':
                k = int(row['k'])
                if 'm_fuzzifier' in row and not pd.isna(row['m_fuzzifier']):
                    m_fuzz = float(row['m_fuzzifier'])
                elif 'm' in row and not pd.isna(row['m']):
                    m_fuzz = float(row['m'])
                else:
                    m_fuzz = 2.0
                for col in valid_cols:
                    match_k = re.search(r"\bk:\s*(\d+)\b", col)
                    match_m = re.search(r"\bm:\s*([0-9\.]+)", col)
                    if match_k and int(match_k.group(1)) == k and match_m and abs(float(match_m.group(1)) - m_fuzz) < 1e-3:
                        return col
    
            elif alg == 'OPTICS':
                method = str(row['cluster_method']).strip().lower()
                if method == 'xi':
                    ms = int(row['min_samples']) if not pd.isna(row['min_samples']) else None
                    mcs = int(row['min_cluster_size']) if not pd.isna(row['min_cluster_size']) else None
                    xi = float(row['xi']) if not pd.isna(row['xi']) else None
                    for col in valid_cols:
                        if not col.startswith('xi_'):
                            continue
                        match_ms = re.search(r"xi_ms:\s*(\d+)\b", col)
                        match_mcs = re.search(r"\bmcs:\s*(\d+)\b", col)
                        match_xi = re.search(r"\bxi:\s*([0-9\.]+)", col)
                        if (
                            match_ms and int(match_ms.group(1)) == ms
                            and match_mcs and int(match_mcs.group(1)) == mcs
                            and match_xi and abs(float(match_xi.group(1)) - xi) < 1e-3
                        ):
                            return col
                elif method == 'dbscan':
                    ms = int(row['min_samples'])
                    target_eps = float(row['eps'])
                    for col in valid_cols:
                        if not col.startswith('dbscan_'):
                            continue
                        match_ms = re.search(r"dbscan_ms:\s*(\d+)\b", col)
                        match_eps = re.search(r"\beps:\s*([0-9\.]+)", col)
                        if match_ms and int(match_ms.group(1)) == ms and match_eps and abs(float(match_eps.group(1)) - target_eps) < 1e-3:
                            return col
    
            elif alg == 'DBSCAN':
                ms = int(row['min_samples'])
                target_eps = float(row['eps'])
                for col in valid_cols:
                    match_ms = re.search(r"\bmin_samples:\s*(\d+)\b", col)
                    match_eps = re.search(r"\beps:\s*([0-9\.]+)", col)
                    if match_ms and int(match_ms.group(1)) == ms and match_eps and abs(float(match_eps.group(1)) - target_eps) < 1e-3:
                        return col
    
            elif alg == 'GMM':
                k = int(row['k'])
                cov = str(row['covariance']).strip().lower()
                for col in valid_cols:
                    match_k = re.search(r"\bk:\s*(\d+)\b", col, flags=re.IGNORECASE)
                    if match_k and int(match_k.group(1)) == k and re.search(rf"\bcovariance:\s*{re.escape(cov)}\b", col, flags=re.IGNORECASE):
                        return col
    
            elif alg == 'HDBSCAN':
                mc = int(row['min_cluster'])
                ms = int(row['min_samples'])
                for col in valid_cols:
                    match_mc = re.search(r"\bmin_cluster:\s*(\d+)\b", col)
                    match_ms = re.search(r"\bmin_samples:\s*(\d+)\b", col)
                    if match_mc and int(match_mc.group(1)) == mc and match_ms and int(match_ms.group(1)) == ms:
                        return col
    
            else:
                # KMEANS, BIRCH, SPECTRAL, AGGLOMERATIVE, KMEDOIDS
                k = int(row['k']) if 'k' in row else (int(row['n_clusters']) if 'n_clusters' in row else None)
                if k is not None:
                    # Si hay gamma o affinity en la fila (SPECTRAL)
                    gamma = None
                    gamma_str = None
                    if 'gamma' in row and not pd.isna(row['gamma']):
                        gamma_str = str(row['gamma']).strip().lower()
                        try:
                            gamma = float(row['gamma'])
                        except (TypeError, ValueError):
                            pass
                    
                    for col in valid_cols:
                        # Comprobar coincidencia exacta de k
                        match_k = re.search(r"\b(?:k|n_clusters):\s*(\d+)\b", col)
                        is_k_match = (match_k and int(match_k.group(1)) == k) or col.strip() == str(k)
                        if is_k_match:
                            if gamma is not None:
                                match_g = re.search(r"\bgamma:\s*([0-9\.]+)", col)
                                if match_g and abs(float(match_g.group(1)) - gamma) < 1e-3:
                                    return col
                                continue
                            if gamma_str == 'scale' and 'gamma: scale' not in col.lower():
                                continue
                            return col
    
            return None

    def get_labels_best_clusters(self):
        BASE_DIR = os.path.abspath(self.output_dir)
        print("\n" + "="*60)
        ALGORITHMS = [
            'AGGLOMERATIVE', 'BIRCH', 'DBSCAN', 'FCM', 'GMM', 
            'HDBSCAN', 'KMEANS', 'KMEDOIDS', 'OPTICS', 'SPECTRAL'
        ]
        for alg in ALGORITHMS:
            print(f"[{alg}] Procesando...")
        
            alg_dir = os.path.join(BASE_DIR, alg) if os.path.exists(os.path.join(BASE_DIR, alg)) else BASE_DIR
            best_file = os.path.join(alg_dir, f"{alg}_best_performance_clusters.csv")
        
            if not os.path.exists(best_file):
                print(f"  -> [Omitido] No se encontró {best_file}")
                continue
            
            best_df = pd.read_csv(best_file)
            extracted_df = pd.DataFrame()
            cols_count = 0
            source_index = None
        
            for idx, row in best_df.iterrows():
                data_type = str(row['data_type']).strip().lower()
                labels_file = os.path.join(alg_dir, f"{alg}_{data_type}_labels.csv")
            
                if not os.path.exists(labels_file):
                    print(f"  -> [Aviso] Fila {idx}: No existe archivo {alg}_{data_type}_labels.csv")
                    continue
                
                labels_df = pd.read_csv(labels_file)
                target_col = self.search_specific_column(alg, row, labels_df.columns)
            
                if target_col and target_col in labels_df.columns:
                    cols_count += 1
                    if source_index is None:
                        source_index = labels_df['Unnamed: 0'].copy()
                    # Crear nombre único para evitar que columnas con el mismo tipo se sobrescriban
                    col_name = f"Rank{cols_count}_{data_type}_{target_col}"
                    extracted_df[col_name] = labels_df[target_col]
                else:
                    print(f"  -> [Aviso] Fila {idx}: Columna no hallada en {data_type}_labels.csv para {dict(row)}")
        
            if not extracted_df.empty:
                out_path = os.path.join(alg_dir, f"{alg}_TOP_extracted_labels.csv")
                extracted_df.index = source_index.to_numpy()
                try:
                    extracted_df.to_csv(out_path, index=True, index_label='Unnamed: 0')
                except PermissionError:
                    out_path = os.path.join(alg_dir, f"{alg}_TOP_extracted_labels_new.csv")
                    extracted_df.to_csv(out_path, index=True, index_label='Unnamed: 0')
                    print(f"  -> [Aviso] El archivo original está bloqueado; se guardó una copia nueva en: {out_path}")
                print(f"  -> ¡Éxito! CSV guardado con {len(extracted_df.columns)} columnas en: {out_path}")
            else:
                print(f"  -> [Aviso] No se extrajeron columnas para {alg}")

    def graphics_clusters(self, labels, name=None):
        # Probar distintas combinaciones de n_neighbors y min_dist
        n_neighbors = 10
        min_dist = 0.1

        # Accept either a one-column DataFrame or a Series of labels.
        if isinstance(labels, pd.DataFrame):
            if labels.shape[1] != 1:
                raise ValueError("graphics_clusters expects a single label column from the clinical table.")
            labels = labels.iloc[:, 0]

        labels = pd.Series(labels).astype('category')
        label_codes = labels.cat.codes
        categories = labels.cat.categories.tolist()

        cmap = plt.cm.Spectral
        norm = plt.Normalize(vmin=0, vmax=max(len(categories) - 1, 1))
        colors = cmap(norm(np.arange(len(categories))))

        fig, ax = plt.subplots(figsize=(12, 12))

        reducer = umap.UMAP(
            n_neighbors=n_neighbors,
            min_dist=min_dist,
            n_components=2,
            metric='precomputed',
            random_state=42,
            spread=2.0
        )
        embedding = reducer.fit_transform(self.distance_matrix)

        ax.scatter(
            embedding[:, 0],
            embedding[:, 1],
            c=label_codes,
            s=15,
            alpha=0.8,
            cmap=cmap,
            norm=norm
        )
        ax.set_title(f"UMAP 2D of the data using label: {name}")
        ax.axis('off')

        handles = [mpatches.Patch(color=colors[k], label=str(lbl)) for k, lbl in enumerate(categories)]
        fig.legend(handles=handles, title=name or 'Label', loc='upper right')

        plt.tight_layout()
        plt.show()