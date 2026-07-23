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
import os
import warnings

warnings.filterwarnings("ignore")

class ClusteringAutomatization:
    def __init__(self, data, name='Dataset', seed=42):
        self.data = data
        self.name = name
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

    def calculate_distance(self, alpha=0.5, beta=0.5, distance='euclidean'):
        distancias_jaccard = pdist(self.scaled_data.values, metric=self.calculate_jaccard_metabolic_distance)
        distance_jaccard = np.clip(squareform(distancias_jaccard), a_min=0, a_max=None)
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
            print('Métrica no reconocida, ingresarla de nuevo.')
            return
        
        distance_flux = np.clip(distance_flux, a_min=0, a_max=None)
        max_d = distance_flux.max()
        distance_flux_trans = distance_flux / (max_d + 1e-9)
        np.fill_diagonal(distance_jaccard, 0.0)
        np.fill_diagonal(distance_flux_trans, 0.0)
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
    
    def distance_subjects(self, method='custom', kernel_gamma_multiplier=1.0, alpha=0.5, beta=0.5, custom_flux_distance='euclidean'):
        print(f"Calculando la matriz de distancias usando el método: {method.upper()}...")
        if method == 'custom':
            self.distance_matrix = self.calculate_distance(alpha=alpha, beta=beta, distance=custom_flux_distance)

        elif method == 'custom_binary':
            self.distance_matrix = self.calculate_binary_distance(alpha=alpha, beta=beta, distance=custom_flux_distance)

        elif method == 'nan_euclidean':
            self.distance_matrix = nan_euclidean_distances(self.scaled_data.values)
        
        elif method == 'gower':
            self.distance_matrix = self.gower_distance_correct(self.scaled_data)
            
        self.distance_matrix = np.clip(self.distance_matrix, a_min=0, a_max=None)
        mediana_dist = np.median(self.distance_matrix)
        if mediana_dist == 0: 
            mediana_dist = np.mean(self.distance_matrix) + 1e-9
        sigma = mediana_dist * kernel_gamma_multiplier
        self.affinity_matrix = np.exp(-(self.distance_matrix ** 2) / (2.0 * (sigma ** 2)))
        self.affinity_matrix = (self.affinity_matrix + self.affinity_matrix.T) / 2.0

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

    # ==========================================================
    # ALGORITMOS ACTUALIZADOS (SILHOUETTE BASADO EN EL ESPACIO DE ENTRENAMIENTO)
    # ==========================================================
    
    def run_kmeans(self, data, label, k_range):
        os.makedirs('K-Means_labels', exist_ok=True)
        df_data = {}
        for k in k_range:
            km = KMeans(n_clusters=k, n_init=10, random_state=self.seed)
            labels = km.fit_predict(data)
            # Evaluado en el espacio de entrenamiento (Siempre Euclidiano para KMeans)
            sil = silhouette_score(X=data, labels=labels, metric='euclidean')
            dbi = davies_bouldin_score(data, labels) 
            conteo, norm_entropy, min_size_pct = self._calculate_balance_metrics(labels)
            df_data[f'N_Clusters: {k}'] = labels
            self.history[f'kmeans_{label}'].append({
                'data_type': label, 'k': k, 'silhouette': sil, 'davies_bouldin': dbi,
                'entropy_balance': norm_entropy, 'min_cluster_pct': min_size_pct, 'cluster_sizes': conteo
            })
        pd.DataFrame(df_data, index=self.data.index).to_csv(os.path.join('K-Means_labels', f'K_means_using_{label}.csv'))

    def run_birch(self, data, label, k_range):
        os.makedirs('BIRCH_labels', exist_ok=True)
        df_data = {}
        for k in k_range:
            try:
                brc = Birch(n_clusters=k)
                labels = brc.fit_predict(data)
                # Evaluado en el espacio de entrenamiento
                sil = silhouette_score(X=data, labels=labels, metric='euclidean')
                dbi = davies_bouldin_score(data, labels)
                conteo, norm_entropy, min_size_pct = self._calculate_balance_metrics(labels)
                df_data[f'N_Clusters: {k}'] = labels
                self.history[f'birch_{label}'].append({
                    'data_type': label, 'k': k, 'silhouette': sil, 'davies_bouldin': dbi,
                    'entropy_balance': norm_entropy, 'min_cluster_pct': min_size_pct, 'cluster_sizes': conteo
                })
            except: continue
        pd.DataFrame(df_data, index=self.data.index).to_csv(os.path.join('BIRCH_labels', f'BIRCH_using_{label}.csv'))

    def run_gmm(self, data, label, k_range):
        os.makedirs('GMM_labels', exist_ok=True)
        cov_options = ['full', 'tied', 'diag', 'spherical']
        df_data = {}
        for k in k_range:
            for cov in cov_options:
                try:
                    gmm = GaussianMixture(n_components=k, covariance_type=cov, random_state=self.seed) 
                    labels = gmm.fit_predict(data)
                    # Evaluado en el espacio de entrenamiento
                    sil = silhouette_score(X=data, labels=labels, metric='euclidean')
                    dbi = davies_bouldin_score(data, labels)
                    conteo, norm_entropy, min_size_pct = self._calculate_balance_metrics(labels)
                    df_data[f'N_Clusters: {k}, Cov: {cov}'] = labels
                    self.history[f'gmm_{label}'].append({
                        'data_type': label, 'k': k, 'covariance_type': cov,
                        'silhouette': sil, 'davies_bouldin': dbi,
                        'entropy_balance': norm_entropy, 'min_cluster_pct': min_size_pct, 'cluster_sizes': conteo})
                except: continue
        pd.DataFrame(df_data, index=self.data.index).to_csv(os.path.join('GMM_labels', f'GMM_using_{label}.csv'))       

    def find_knee_eps(self, data, k_neighbors, is_distance):
        metric = 'precomputed' if is_distance else 'minkowski'
        neigh = NearestNeighbors(n_neighbors=k_neighbors, metric=metric)
        nbrs = neigh.fit(data)
        distances, _ = nbrs.kneighbors(data)
        k_distances = np.sort(distances[:, k_neighbors-1])
        knee = KneeLocator(range(len(k_distances)), k_distances, S=1.0, curve='convex', direction='increasing')
        return k_distances[knee.knee] if knee.knee else np.mean(k_distances)

    def run_dbscan_grid_search(self, data, label, is_distance):
        os.makedirs('DBSCAN_labels', exist_ok=True)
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
                
                if n_clusters > 1:
                    non_noise_idx = np.where(labels != -1)[0]
                    # Dinámico: Si entrenó con matriz, evalúa con submatriz. Si no, usa coordenadas euclidianas sin ruido.
                    if is_distance:
                        sil = silhouette_score(X=data[np.ix_(non_noise_idx, non_noise_idx)], labels=labels[non_noise_idx], metric='precomputed')
                    else:
                        sil = silhouette_score(X=data[non_noise_idx], labels=labels[non_noise_idx], metric='euclidean')
                    dbi = davies_bouldin_score(data[non_noise_idx], labels[non_noise_idx]) if not is_distance else np.nan
                    conteo, norm_entropy, min_size_pct = self._calculate_balance_metrics(labels)
                    df_data[f'Min_Pts: {min_pts}, Epsilon: {eps}'] = labels
                else: 
                    sil, dbi, norm_entropy, min_size_pct, conteo = -1, np.nan, 0, 0, [0]
                
                self.history[f'dbscan_{label}'].append({
                    'data_type': label, 'min_samples': min_pts, 'eps': eps, 'k': n_clusters,
                    'n_noise': n_noise, 'silhouette': sil, 'davies_bouldin': dbi,
                    'entropy_balance': norm_entropy, 'min_cluster_pct': min_size_pct, 'cluster_sizes': conteo
                })
        pd.DataFrame(df_data, index=self.data.index).to_csv(os.path.join('DBSCAN_labels', f'DBSCAN_using_{label}.csv')) 

    def run_hdbscan_grid_search(self, data, label):
        os.makedirs('HDBSCAN_labels', exist_ok=True)
        min_cluster_options = [5, 10, 15, 20, 25, 30]
        min_samples_options = [2, 5, 10, 15] 
        df_data = {}
        for mcs in min_cluster_options:
            for ms in min_samples_options:
                if ms > mcs: continue
                try:
                    clusterer = HDBSCAN(min_cluster_size=mcs, min_samples=ms, metric='euclidean')
                    labels = clusterer.fit_predict(data)
                    non_noise_idx = np.where(labels != -1)[0]
                    
                    if len(np.unique(labels[non_noise_idx])) > 1:
                        # Dinámico según el espacio de entrada
                        if label == 'distance':
                            sil = silhouette_score(X=data[np.ix_(non_noise_idx, non_noise_idx)], labels=labels[non_noise_idx], metric='precomputed')
                        else:
                            sil = silhouette_score(X=data[non_noise_idx], labels=labels[non_noise_idx], metric='euclidean')
                        noise_pct = np.sum(labels == -1) / len(labels)
                    else:
                        sil, noise_pct = np.nan, 1.0
                        
                    dbi = davies_bouldin_score(data[non_noise_idx], labels[non_noise_idx]) if len(np.unique(labels[non_noise_idx])) > 1 else np.nan
                    conteo, norm_entropy, min_size_pct = self._calculate_balance_metrics(labels)
                    df_data[f'Min_Cluster: {mcs}, Min_Samples: {ms}'] = labels
                    self.history[f'hdbscan_{label}'].append({
                        'data_type': label, 'k': len(np.unique(labels)) - (1 if -1 in labels else 0),
                        'min_samples': ms, 'eps': mcs, 'silhouette': sil, 'davies_bouldin': dbi,
                        'entropy_balance': norm_entropy, 'min_cluster_pct': min_size_pct, 
                        'noise_percentage': noise_pct, 'cluster_sizes': conteo
                    })
                except: continue
        pd.DataFrame(df_data, index=self.data.index).to_csv(os.path.join('HDBSCAN_labels', f'HDBSCAN_using_{label}.csv')) 

    def run_agglomerative(self, data, label, k_range, is_distance):
        os.makedirs('Agglomerative_labels', exist_ok=True)
        df_data = {}
        for k in k_range:
            try:
                linkage_param = 'average' if is_distance else 'ward'
                metric_param = 'precomputed' if is_distance else 'euclidean'
                agg = AgglomerativeClustering(n_clusters=k, metric=metric_param, linkage=linkage_param)
                labels = agg.fit_predict(data)
                
                # Dinámico según el espacio de entrenamiento
                if is_distance:
                    sil = silhouette_score(X=data, labels=labels, metric='precomputed')
                else:
                    sil = silhouette_score(X=data, labels=labels, metric='euclidean')
                    
                dbi = davies_bouldin_score(data, labels) if not is_distance else np.nan
                conteo, norm_entropy, min_size_pct = self._calculate_balance_metrics(labels)
                df_data[f'N_Clusters: {k}'] = labels
                self.history[f'agglomerative_{label}'].append({
                    'data_type': label, 'k': k, 'silhouette': sil, 'davies_bouldin': dbi,
                    'entropy_balance': norm_entropy, 'min_cluster_pct': min_size_pct, 'cluster_sizes': conteo
                })
            except: continue
        pd.DataFrame(df_data, index=self.data.index).to_csv(os.path.join('Agglomerative_labels', f'Agglomerative_using_{label}.csv'))

    def run_spectral(self, data, label, k_range, is_affinity):
        os.makedirs('Spectral_labels', exist_ok=True)
        gamma_options = ['scale', 0.1, 1.0, 10.0] if not is_affinity else [None]
        df_data = {}
        for k in k_range:
            for gamma in gamma_options:
                try:
                    affinity_param = 'precomputed' if is_affinity else 'rbf'
                    kwargs = {'gamma': gamma} if not is_affinity and gamma is not None else {}
                    spec = SpectralClustering(n_clusters=k, affinity=affinity_param, random_state=self.seed, assign_labels='kmeans', **kwargs)
                    labels = spec.fit_predict(data)
                    
                    # Si es la matriz de afinidad (A), su distancia implícita es (1 - A)
                    if is_affinity:
                        sil = silhouette_score(X=(1.0 - data), labels=labels, metric='precomputed')
                    else:
                        sil = silhouette_score(X=data, labels=labels, metric='euclidean')
                        
                    dbi = davies_bouldin_score(data, labels) if not is_affinity else np.nan
                    conteo, norm_entropy, min_size_pct = self._calculate_balance_metrics(labels)
                    df_data[f'N_Clusters: {k}, Gamma: {gamma}'] = labels
                    self.history[f'spectral_{label}'].append({
                        'data_type': label, 'k': k, 'gamma': gamma if not is_affinity else 'precomputed',
                        'silhouette': sil, 'davies_bouldin': dbi,
                        'entropy_balance': norm_entropy, 'min_cluster_pct': min_size_pct, 'cluster_sizes': conteo
                    })
                except: continue
        pd.DataFrame(df_data, index=self.data.index).to_csv(os.path.join('Spectral_labels', f'Spectral_using_{label}.csv'))

    def run_kmedoids(self, data, label, k_range, is_distance):
        os.makedirs('K-Medoids_labels', exist_ok=True)
        df_data = {}
        for k in k_range:
            try:
                metric_param = 'precomputed' if is_distance else 'euclidean'
                kmed = KMedoids(n_clusters=k, metric=metric_param, random_state=self.seed, method='pam')
                labels = kmed.fit_predict(data)
                
                if is_distance:
                    sil = silhouette_score(X=data, labels=labels, metric='precomputed')
                else:
                    sil = silhouette_score(X=data, labels=labels, metric='euclidean')
                    
                dbi = davies_bouldin_score(data, labels) if not is_distance else np.nan
                conteo, norm_entropy, min_size_pct = self._calculate_balance_metrics(labels)
                df_data[f'N_Clusters: {k}'] = labels
                self.history[f'kmedoids_{label}'].append({
                    'data_type': label, 'k': k, 'silhouette': sil, 'davies_bouldin': dbi,
                    'entropy_balance': norm_entropy, 'min_cluster_pct': min_size_pct, 'cluster_sizes': conteo
                })
            except: continue
        pd.DataFrame(df_data, index=self.data.index).to_csv(os.path.join('K-Medoids_labels', f'K-Medoids_using_{label}.csv'))

    def run_optics_grid_search(self, data, label, is_distance):
        os.makedirs('OPTICS_labels', exist_ok=True)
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
                        noise_pct = n_noise / len(labels)

                        if n_clusters > 1:
                            if is_distance:
                                sil = silhouette_score(X=data[np.ix_(non_noise_idx, non_noise_idx)], labels=labels[non_noise_idx], metric='precomputed')
                            else:
                                sil = silhouette_score(X=data[non_noise_idx], labels=labels[non_noise_idx], metric='euclidean')
                            dbi = davies_bouldin_score(data[non_noise_idx], labels[non_noise_idx]) if not is_distance else np.nan
                            conteo, norm_entropy, min_size_pct = self._calculate_balance_metrics(labels)
                            df_data[f'xi_ms{ms}_mcs{mcs}_xi{xi}'] = labels
                        else:
                            sil, dbi, norm_entropy, min_size_pct, conteo = -1, np.nan, 0, 0, [0]

                        self.history[f'optics_{label}'].append({
                            'data_type': label, 'cluster_method': 'xi', 'min_samples': ms, 'min_cluster_size': mcs,
                            'xi': xi, 'eps': np.nan, 'k': n_clusters, 'n_noise': n_noise, 'noise_percentage': noise_pct,
                            'silhouette': sil, 'davies_bouldin': dbi, 'entropy_balance': norm_entropy, 
                            'min_cluster_pct': min_size_pct, 'cluster_sizes': conteo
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
                    noise_pct = n_noise / len(labels)

                    if n_clusters > 1:
                        if is_distance:
                            sil = silhouette_score(X=data[np.ix_(non_noise_idx, non_noise_idx)], labels=labels[non_noise_idx], metric='precomputed')
                        else:
                            sil = silhouette_score(X=data[non_noise_idx], labels=labels[non_noise_idx], metric='euclidean')
                        dbi = davies_bouldin_score(data[non_noise_idx], labels[non_noise_idx]) if not is_distance else np.nan
                        conteo, norm_entropy, min_size_pct = self._calculate_balance_metrics(labels)
                        df_data[f'dbscan_ms{ms}_eps{eps:.3f}'] = labels
                    else:
                        sil, dbi, norm_entropy, min_size_pct, conteo = -1, np.nan, 0, 0, [0]

                    self.history[f'optics_{label}'].append({
                        'data_type': label, 'cluster_method': 'dbscan', 'min_samples': ms, 'min_cluster_size': np.nan,
                        'xi': np.nan, 'eps': eps, 'k': n_clusters, 'n_noise': n_noise, 'noise_percentage': noise_pct,
                        'silhouette': sil, 'davies_bouldin': dbi, 'entropy_balance': norm_entropy, 
                        'min_cluster_pct': min_size_pct, 'cluster_sizes': conteo
                    })
                except: continue
        pd.DataFrame(df_data, index=self.data.index).to_csv(os.path.join('OPTICS_labels', f'OPTICS_using_{label}.csv'))

    def run_fcm(self, data, label, k_range):
        os.makedirs('FCM_labels', exist_ok=True)
        m_options = [1.0, 1.5, 2.0, 2.5]
        data_T = data.T 
        df_data = {}
        for k in k_range:
            for m in m_options:
                try:
                    cntr, u, u0, d, jm, p, fpc = fuzz.cluster.cmeans(data_T, c=k, m=m, error=1e-5, maxiter=2000, init=None, seed=self.seed)
                    labels = np.argmax(u, axis=0)
                    # Evaluado en el espacio de entrenamiento
                    sil = silhouette_score(X=data, labels=labels, metric='euclidean')
                    dbi = davies_bouldin_score(data, labels)
                    conteo, norm_entropy, min_size_pct = self._calculate_balance_metrics(labels)
                    df_data[f'N_Clusters: {k}, m: {m}'] = labels
                    self.history[f'fcm_{label}'].append({
                        'data_type': label, 'k': k, 'm_fuzzifier': m, 'fpc': fpc,
                        'silhouette': sil, 'davies_bouldin': dbi,
                        'entropy_balance': norm_entropy, 'min_cluster_pct': min_size_pct, 'cluster_sizes': conteo
                    })
                except: continue
        pd.DataFrame(df_data, index=self.data.index).to_csv(os.path.join('FCM_labels', f'FCM_using_{label}.csv'))

    # ==========================================================
    # ORQUESTADOR
    # ==========================================================
    def execute_all(self, k_range=range(2, 11), components=15, distance_metric='custom', flux=0.5, struct=0.5, custom_flux_distance='euclidean'):
        np.random.seed(self.seed)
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
            self.run_hdbscan_grid_search(dataset, label)
            self.run_agglomerative(dataset, label, k_range, is_distance=False)
            self.run_spectral(dataset, label, k_range, is_affinity=False)
            self.run_kmedoids(dataset, label, k_range, is_distance=False)
            self.run_optics_grid_search(dataset, label, is_distance=False)
            self.run_fcm(dataset, label, k_range)

        print("  > Corriendo algoritmos sobre matriz de Distancia Biológica directa")
        self.run_dbscan_grid_search(self.distance_matrix, 'distance', is_distance=True)
        self.run_hdbscan_grid_search(self.distance_matrix, 'distance')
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
    
    def graphics_clusters(self):
        # Probar distintas combinaciones de n_neighbors y min_dist
        n_neighbors_list = [3, 5, 10]
        min_dist_list = [0.001, 0.05, 0.1]

        fig, axes = plt.subplots(len(n_neighbors_list), len(min_dist_list), figsize=(12, 12))

        for i, nn in enumerate(n_neighbors_list):
            for j, md in enumerate(min_dist_list):
                reducer = umap.UMAP(
                    n_neighbors=nn,
                    min_dist=md,
                    n_components=2,
                    metric='precomputed',
                    random_state=42,
                    spread=2.0
                )
                embedding = reducer.fit_transform(self.distance_matrix)
                
                ax = axes[i, j]
                ax.scatter(embedding[:, 0], embedding[:, 1], s=15, alpha=0.8)
                ax.set_title(f"n_neighbors={nn} | min_dist={md}")
                ax.axis('off')

        plt.tight_layout()
        plt.show()