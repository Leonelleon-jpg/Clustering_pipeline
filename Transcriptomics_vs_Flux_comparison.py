import argparse
import contextlib
import json
import os
import time

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import umap
from scipy.io import loadmat
from scipy.spatial.distance import pdist, squareform
from scipy.stats import rankdata
from sklearn.metrics import adjusted_rand_score

from AutomatedClustering import ClusteringAutomatization


ALGORITHMS = [
    'AGGLOMERATIVE', 'BIRCH', 'DBSCAN', 'FCM', 'GMM',
    'HDBSCAN', 'KMEANS', 'KMEDOIDS', 'OPTICS', 'SPECTRAL',
]


def flatten_matlab_1d(obj):
    out = []
    for item in np.ravel(obj):
        if isinstance(item, np.ndarray):
            out.append('' if item.size == 0 else str(item.reshape(-1)[0]))
        elif isinstance(item, bytes):
            out.append(item.decode('utf-8'))
        else:
            out.append(str(item))
    return out


def load_flux_dataframe(mat_path):
    data = loadmat(mat_path)
    rxns = flatten_matlab_1d(data['TodasLasReacciones'][:, 0])
    names = [s.strip() for s in flatten_matlab_1d(data['nombresClustering'][0, :])]
    return pd.DataFrame(data['MatrizClustering'], columns=rxns, index=names)


def load_transcriptomics_dataframe(pkl_path, sample_ids):
    df_raw = pd.read_pickle(pkl_path)
    df_raw.index = df_raw.index.astype(str).str.strip()
    missing = [s for s in sample_ids if s not in df_raw.index]
    if missing:
        raise ValueError(f"Faltan {len(missing)} muestras en {pkl_path}: {missing[:5]}")
    sub = df_raw.loc[sample_ids]
    vals = sub.to_numpy(dtype=np.float64)
    return pd.DataFrame(vals, index=sample_ids, columns=sub.columns)


def compute_exact_spearman_distance_no_nan(df_numeric):
    """Exact vectorized equivalent of AutomatedClustering.calculate_distance(..., distance='spearman_correlation')
    for matrices with 0 NaNs (where Jaccard presence/absence distance is identically 0).
    1) Column-wise Z-score standardization: (X - mean) / (std + 1e-9)
    2) Row-wise rank transformation: rankdata(X_scaled, axis=1)
    3) Pairwise correlation distance on ranks: 1 - pearson(rank_u, rank_v)
    4) Normalization by max_d + 1e-9, clip >= 0, exact symmetry, 0 diagonal.
    """
    X = df_numeric.to_numpy(dtype=np.float64)
    if np.isnan(X).any():
        raise ValueError("La matriz contiene NaNs; usa ClusteringAutomatization.calculate_distance().")

    means = X.mean(axis=0)
    stds = X.std(axis=0, ddof=1)
    X_scaled = (X - means) / (stds + 1e-9)

    ranks = rankdata(X_scaled, axis=1)
    dist_spearman = squareform(pdist(ranks, metric='correlation'))
    dist_spearman = np.clip(dist_spearman, a_min=0.0, a_max=None)
    max_d = dist_spearman.max()
    dist_norm = dist_spearman / (max_d + 1e-9)
    dist_norm = (dist_norm + dist_norm.T) / 2.0
    np.fill_diagonal(dist_norm, 0.0)
    return dist_norm


def compute_flux_distance_matrix(df_flux, flux_weight=0.9, struct_weight=0.1, flux_distance='spearman_correlation'):
    p = ClusteringAutomatization(data=df_flux, name='FluxDist', seed=42)
    p.preprocess()
    p.distance_subjects(
        method='custom',
        alpha=flux_weight,
        beta=struct_weight,
        custom_flux_distance=flux_distance,
    )
    return p.distance_matrix


def is_run_completed(out_dir):
    meta_path = os.path.join(out_dir, 'run_metadata.json')
    if not os.path.exists(meta_path):
        return False
    try:
        with open(meta_path, 'r', encoding='utf-8') as f:
            return bool(json.load(f).get('completed', False))
    except (OSError, json.JSONDecodeError):
        return False


def run_protocol_on_matrix(df_data, dist_matrix, name, out_dir, k_range, components, seed, resume=True):
    os.makedirs(out_dir, exist_ok=True)
    if resume and is_run_completed(out_dir):
        print(f"[{name}] Ya completado en {out_dir} (omitiendo re-ejecución).", flush=True)
        return

    t0 = time.time()
    pipeline = ClusteringAutomatization(data=df_data, name=name, seed=seed, output_dir=out_dir)
    pipeline.execute_all(
        k_range=k_range,
        components=components,
        distance_metric='custom',
        flux=0.9,
        struct=0.1,
        custom_flux_distance='spearman_correlation',
        precomputed_distance_matrix=dist_matrix,
    )
    pipeline.get_clusters_performance_and_best_clusters()
    pipeline.get_labels_best_clusters()
    elapsed = time.time() - t0

    meta = {
        'name': name,
        'n_samples': int(df_data.shape[0]),
        'n_features': int(df_data.shape[1]),
        'components': components,
        'k_range': [min(k_range), max(k_range)],
        'seed': seed,
        'elapsed_seconds': round(elapsed, 2),
        'completed': True,
    }
    with open(os.path.join(out_dir, 'run_metadata.json'), 'w', encoding='utf-8') as f:
        json.dump(meta, f, indent=2)
    print(f"[{name}] Protocolo completado en {elapsed:.1f}s -> {out_dir}", flush=True)


def extract_modality_metrics(modality_dir, modality_label):
    rows = []
    labels_by_alg = {}

    for alg in ALGORITHMS:
        best_path = os.path.join(modality_dir, alg, f'{alg}_best_performance_clusters.csv')
        all_path = os.path.join(modality_dir, alg, f'{alg}_performance_clusters_all.csv')
        labels_path = os.path.join(modality_dir, alg, f'{alg}_TOP_extracted_labels.csv')

        row_info = {
            'modality': modality_label,
            'algorithm': alg,
            'best_data_type': np.nan,
            'best_k': np.nan,
            'silhouette_distance': np.nan,
            'silhouette_space': np.nan,
            'davies_bouldin_rank1': np.nan,
            'davies_bouldin_best_mds': np.nan,
            'davies_bouldin_best_umap': np.nan,
            'davies_bouldin_best_any_embedded': np.nan,
            'silhouette_best_mds': np.nan,
            'silhouette_best_umap': np.nan,
            'noise_percentage': np.nan,
            'entropy_balance': np.nan,
            'min_cluster_pct': np.nan,
            'cluster_sizes_str': '',
        }

        if os.path.exists(best_path):
            df_best = pd.read_csv(best_path)
            if not df_best.empty:
                r = df_best.iloc[0]
                row_info['best_data_type'] = r.get('data_type', np.nan)
                row_info['best_k'] = r.get('k', np.nan)
                row_info['silhouette_distance'] = r.get('silhouette', np.nan)
                row_info['silhouette_space'] = r.get('silhouette_space', np.nan)
                row_info['davies_bouldin_rank1'] = r.get('davies_bouldin', np.nan)
                row_info['noise_percentage'] = r.get('noise_percentage', 0.0)
                row_info['entropy_balance'] = r.get('entropy_balance', np.nan)
                row_info['min_cluster_pct'] = r.get('min_cluster_pct', np.nan)
                row_info['cluster_sizes_str'] = str(r.get('cluster_sizes_str', ''))

        # Filtrar sobre todos los resultados válidos (mismos filtros: min_cluster_pct >= 5, noise <= 5)
        # para obtener la comparación justa de Davies-Bouldin dentro del mismo espacio (MDS y UMAP)
        if os.path.exists(all_path):
            df_all = pd.read_csv(all_path)
            if not df_all.empty:
                cond = df_all['min_cluster_pct'] >= 5.0
                if 'noise_percentage' in df_all.columns:
                    cond = cond & (df_all['noise_percentage'] <= 5.0)
                df_valid = df_all[cond].sort_values(by='silhouette', ascending=False)

                df_mds = df_valid[df_valid['data_type'] == 'mds']
                if not df_mds.empty:
                    row_info['davies_bouldin_best_mds'] = df_mds.iloc[0]['davies_bouldin']
                    row_info['silhouette_best_mds'] = df_mds.iloc[0]['silhouette']

                df_umap = df_valid[df_valid['data_type'] == 'umap']
                if not df_umap.empty:
                    row_info['davies_bouldin_best_umap'] = df_umap.iloc[0]['davies_bouldin']
                    row_info['silhouette_best_umap'] = df_umap.iloc[0]['silhouette']

                df_emb = df_valid[df_valid['data_type'].isin(['mds', 'umap', 'isomap', 'kpca']) & df_valid['davies_bouldin'].notna()]
                if not df_emb.empty:
                    row_info['davies_bouldin_best_any_embedded'] = df_emb.iloc[0]['davies_bouldin']

        if os.path.exists(labels_path):
            df_lbl = pd.read_csv(labels_path, index_col=0)
            df_lbl.index = df_lbl.index.astype(str).str.strip()
            if df_lbl.shape[1] > 0:
                labels_by_alg[alg] = df_lbl.iloc[:, 0].astype(int)

        rows.append(row_info)

    return pd.DataFrame(rows), labels_by_alg


def compute_mean_pairwise_ari(labels_by_alg):
    algs = sorted(labels_by_alg.keys())
    if len(algs) < 2:
        return np.nan, np.nan
    aris_all, aris_no_noise = [], []
    common_idx = labels_by_alg[algs[0]].index
    for i in range(len(algs)):
        yi = labels_by_alg[algs[i]].reindex(common_idx).to_numpy()
        for j in range(i + 1, len(algs)):
            yj = labels_by_alg[algs[j]].reindex(common_idx).to_numpy()
            aris_all.append(adjusted_rand_score(yi, yj))
            mask = (yi != -1) & (yj != -1)
            if mask.sum() > 1:
                aris_no_noise.append(adjusted_rand_score(yi[mask], yj[mask]))
    return float(np.mean(aris_all)), float(np.mean(aris_no_noise))


def compute_2d_umap(dist_matrix, seed=42):
    reducer = umap.UMAP(
        n_neighbors=15,
        min_dist=0.1,
        n_components=2,
        metric='precomputed',
        random_state=seed,
    )
    return reducer.fit_transform(dist_matrix)


def pick_representative_labels(df_metrics, labels_by_alg, prefer_zero_noise=True):
    """Elige el mejor algoritmo (Rank 1 por silhouette_distance; opcionalmente prefiriendo 0 ruido si empata cerca)."""
    df_valid = df_metrics[df_metrics['algorithm'].isin(labels_by_alg.keys())].copy()
    if prefer_zero_noise:
        df_zn = df_valid[df_valid['noise_percentage'].isna() | (df_valid['noise_percentage'] == 0.0)]
        if not df_zn.empty:
            best_row = df_zn.sort_values(by='silhouette_distance', ascending=False).iloc[0]
            return best_row, labels_by_alg[best_row['algorithm']]
    best_row = df_valid.sort_values(by='silhouette_distance', ascending=False).iloc[0]
    return best_row, labels_by_alg[best_row['algorithm']]


def make_comparison_figure(
    dist_flux,
    dist_tx_full,
    df_flux_m,
    df_tx_full_m,
    df_tx_hvg_m,
    labels_flux,
    labels_tx_full,
    ari_flux_all,
    ari_tx_full_all,
    ari_tx_hvg_all,
    cross_ari_flux_vs_tx,
    output_png,
    output_pdf,
    seed=42,
):
    umap_flux = compute_2d_umap(dist_flux, seed=seed)
    umap_tx = compute_2d_umap(dist_tx_full, seed=seed)

    flux_best_row, flux_lbl = pick_representative_labels(df_flux_m, labels_flux, prefer_zero_noise=True)
    tx_best_row, tx_lbl = pick_representative_labels(df_tx_full_m, labels_tx_full, prefer_zero_noise=True)

    # También obtenemos el máximo Silhouette absoluto (incluyendo métodos con ruido <= 5%)
    flux_max_sil = df_flux_m['silhouette_distance'].max()
    tx_full_max_sil = df_tx_full_m['silhouette_distance'].max()

    sns.set_theme(style='whitegrid', font_scale=0.95)
    fig = plt.figure(figsize=(15.5, 10.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 0.95], hspace=0.34, wspace=0.20)

    palette_clusters = ['#2B5C8F', '#D95F02', '#1B9E77', '#7570B3', '#E7298A', '#66A61E']

    # --- PANEL A: 2D UMAP Metabolic Fluxes ---
    ax_a = fig.add_subplot(gs[0, 0])
    uniq_f = sorted(flux_lbl.unique())
    for idx_c, c in enumerate(uniq_f):
        mask = flux_lbl.to_numpy() == c
        color = '#999999' if c == -1 else palette_clusters[idx_c % len(palette_clusters)]
        lbl_txt = f'Noise (n={mask.sum()})' if c == -1 else f'Cluster {c} (n={mask.sum()})'
        ax_a.scatter(
            umap_flux[mask, 0], umap_flux[mask, 1],
            c=color, s=38, alpha=0.88, edgecolors='white', linewidth=0.45, label=lbl_txt
        )
    ax_a.set_title(
        f"A. Metabolic Fluxes (331 × 7,706 reactions)\n"
        f"Best (0% noise): {flux_best_row['algorithm']} (k={int(flux_best_row['best_k'])}) | "
        f"Sil = {flux_best_row['silhouette_distance']:.3f} (max = {flux_max_sil:.3f}) | Mean ARI = {ari_flux_all:.3f}",
        fontsize=10.5, fontweight='bold', pad=10,
    )
    ax_a.set_xlabel('UMAP 1', fontweight='bold')
    ax_a.set_ylabel('UMAP 2', fontweight='bold')
    ax_a.legend(frameon=True, fontsize=8.8, loc='best')
    sns.despine(ax=ax_a)

    # --- PANEL B: 2D UMAP Pure Transcriptomics ---
    ax_b = fig.add_subplot(gs[0, 1])
    uniq_t = sorted(tx_lbl.unique())
    for idx_c, c in enumerate(uniq_t):
        mask = tx_lbl.to_numpy() == c
        color = '#999999' if c == -1 else palette_clusters[idx_c % len(palette_clusters)]
        lbl_txt = f'Noise (n={mask.sum()})' if c == -1 else f'Cluster {c} (n={mask.sum()})'
        ax_b.scatter(
            umap_tx[mask, 0], umap_tx[mask, 1],
            c=color, s=38, alpha=0.88, edgecolors='white', linewidth=0.45, label=lbl_txt
        )
    ax_b.set_title(
        f"B. Pure Transcriptomics (331 × 70,523 transcripts)\n"
        f"Best (0% noise): {tx_best_row['algorithm']} (k={int(tx_best_row['best_k'])}) | "
        f"Sil = {tx_best_row['silhouette_distance']:.3f} (max = {tx_full_max_sil:.3f}) | Mean ARI = {ari_tx_full_all:.3f}",
        fontsize=10.5, fontweight='bold', pad=10,
    )
    ax_b.set_xlabel('UMAP 1', fontweight='bold')
    ax_b.set_ylabel('UMAP 2', fontweight='bold')
    ax_b.legend(frameon=True, fontsize=8.8, loc='best')
    sns.despine(ax=ax_b)

    # --- PANEL C: Grouped Silhouette Bar Chart (full bottom row) ---
    ax_c = fig.add_subplot(gs[1, :])
    df_comb = pd.concat([df_flux_m, df_tx_full_m, df_tx_hvg_m], ignore_index=True)
    modality_en = {
        'Flujos Metabólicos (7,706)': 'Metabolic Fluxes (7,706 reactions)',
        'Transcriptómica (70,523)': 'Pure Transcriptomics (70,523 transcripts)',
        'Transcriptómica HVG (7,706)': 'Transcriptomics HVG (7,706 transcripts)',
    }
    df_comb['modality_en'] = df_comb['modality'].map(modality_en).fillna(df_comb['modality'])
    mod_order = [
        'Metabolic Fluxes (7,706 reactions)',
        'Pure Transcriptomics (70,523 transcripts)',
        'Transcriptomics HVG (7,706 transcripts)',
    ]
    mod_colors = {
        'Metabolic Fluxes (7,706 reactions)': '#1F77B4',
        'Pure Transcriptomics (70,523 transcripts)': '#D62728',
        'Transcriptomics HVG (7,706 transcripts)': '#FF7F0E',
    }

    sns.barplot(
        data=df_comb,
        x='algorithm',
        y='silhouette_distance',
        hue='modality_en',
        order=ALGORITHMS,
        hue_order=mod_order,
        palette=mod_colors,
        edgecolor='black',
        linewidth=0.55,
        ax=ax_c,
    )
    ax_c.set_title(
        'C. Silhouette Score by Clustering Algorithm (Original Distance Matrix; Higher = Better)',
        fontsize=11, fontweight='bold', pad=10,
    )
    ax_c.set_xlabel('')
    ax_c.set_ylabel('Silhouette Score', fontweight='bold')
    ax_c.tick_params(axis='x', rotation=18, labelsize=9.2)
    ymax_c = max(0.36, float(df_comb['silhouette_distance'].max()) * 1.24)
    ax_c.set_ylim(0, ymax_c)
    ax_c.legend(title='', fontsize=9.2, loc='upper center', ncol=3, frameon=True)
    sns.despine(ax=ax_c)

    fig.suptitle(
        f"Pure Transcriptomics vs. Metabolic Fluxes under the Same Clustering Protocol (Spearman, k = 2–10, 50D)\n"
        f"Cross-modality ARI (Metabolic Fluxes vs. Pure Transcriptomics) = {cross_ari_flux_vs_tx:.3f}",
        fontsize=13,
        fontweight='bold',
        y=0.985,
    )
    plt.savefig(output_png, dpi=300, bbox_inches='tight')
    plt.savefig(output_pdf, bbox_inches='tight')
    plt.close()


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(
        description='Compara el protocolo exacto de clustering sobre Transcriptómica pura vs Flujos Metabólicos.'
    )
    parser.add_argument(
        '--mat-file',
        default=os.path.join(base_dir, 'DatosClustering_Norma2_Diabético_todos.mat'),
    )
    parser.add_argument(
        '--pkl-file',
        default=os.path.join(base_dir, 'datos_transcriptomicos.pkl'),
    )
    parser.add_argument(
        '--flux-dir',
        default=os.path.join(base_dir, 'grid_search_results', 'custom_spearman_correlation_alpha0.9_beta0.1'),
    )
    parser.add_argument(
        '--output-dir',
        default=os.path.join(base_dir, 'transcriptomics_vs_flux_comparison'),
    )
    parser.add_argument('--k-min', type=int, default=2)
    parser.add_argument('--k-max', type=int, default=10)
    parser.add_argument('--components', type=int, default=50)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--no-resume', action='store_true')
    parser.add_argument('--threading', action='store_true')
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    k_range = range(args.k_min, args.k_max + 1)

    print("1. Cargando matriz de flujos metabólicos (331 diabéticos)...", flush=True)
    df_flux = load_flux_dataframe(args.mat_file)
    sample_ids = list(df_flux.index)
    print(f"   Flujos: {df_flux.shape[0]} muestras x {df_flux.shape[1]} reacciones", flush=True)

    print("2. Cargando matriz transcriptómica y alineando las 331 muestras...", flush=True)
    df_tx_full = load_transcriptomics_dataframe(args.pkl_file, sample_ids)
    print(f"   Transcriptómica completa: {df_tx_full.shape[0]} muestras x {df_tx_full.shape[1]} transcritos", flush=True)

    # Control de dimensionalidad equivalente: Top 7,706 transcritos de mayor varianza
    n_flux_features = df_flux.shape[1]
    variances = df_tx_full.var(axis=0, ddof=1)
    top_hvg_cols = variances.nlargest(n_flux_features).index
    df_tx_hvg = df_tx_full[top_hvg_cols].copy()
    print(f"   Transcriptómica HVG (control): {df_tx_hvg.shape[0]} muestras x {df_tx_hvg.shape[1]} transcritos", flush=True)

    print("3. Calculando matrices de distancia Spearman...", flush=True)
    t0 = time.time()
    dist_tx_full = compute_exact_spearman_distance_no_nan(df_tx_full)
    print(f"   Distancia Spearman Transcriptómica completa (70,523): {time.time() - t0:.2f}s", flush=True)

    t0 = time.time()
    dist_tx_hvg = compute_exact_spearman_distance_no_nan(df_tx_hvg)
    print(f"   Distancia Spearman Transcriptómica HVG (7,706): {time.time() - t0:.2f}s", flush=True)

    t0 = time.time()
    dist_flux = compute_flux_distance_matrix(df_flux, flux_weight=0.9, struct_weight=0.1, flux_distance='spearman_correlation')
    print(f"   Distancia custom Spearman Flujos (alpha=0.9, beta=0.1): {time.time() - t0:.2f}s", flush=True)

    tx_full_dir = os.path.join(args.output_dir, 'transcriptomics_full_70523')
    tx_hvg_dir = os.path.join(args.output_dir, 'transcriptomics_hvg_7706')

    backend_ctx = joblib.parallel_backend('threading') if args.threading else contextlib.nullcontext()
    with backend_ctx:
        run_protocol_on_matrix(
            df_data=df_tx_full,
            dist_matrix=dist_tx_full,
            name='Transcriptomics_Full_70523',
            out_dir=tx_full_dir,
            k_range=k_range,
            components=args.components,
            seed=args.seed,
            resume=not args.no_resume,
        )
        run_protocol_on_matrix(
            df_data=df_tx_hvg,
            dist_matrix=dist_tx_hvg,
            name='Transcriptomics_HVG_7706',
            out_dir=tx_hvg_dir,
            k_range=k_range,
            components=args.components,
            seed=args.seed,
            resume=not args.no_resume,
        )

    print("\n4. Extrayendo métricas y calculando concordancia (ARI)...", flush=True)
    df_flux_m, labels_flux = extract_modality_metrics(args.flux_dir, 'Flujos Metabólicos (7,706)')
    df_tx_full_m, labels_tx_full = extract_modality_metrics(tx_full_dir, 'Transcriptómica (70,523)')
    df_tx_hvg_m, labels_tx_hvg = extract_modality_metrics(tx_hvg_dir, 'Transcriptómica HVG (7,706)')

    df_all_m = pd.concat([df_flux_m, df_tx_full_m, df_tx_hvg_m], ignore_index=True)
    df_all_m.to_csv(os.path.join(args.output_dir, 'comparison_metrics_by_algorithm.csv'), index=False)

    ari_flux_all, ari_flux_nn = compute_mean_pairwise_ari(labels_flux)
    ari_tx_full_all, ari_tx_full_nn = compute_mean_pairwise_ari(labels_tx_full)
    ari_tx_hvg_all, ari_tx_hvg_nn = compute_mean_pairwise_ari(labels_tx_hvg)

    flux_best_row, flux_lbl = pick_representative_labels(df_flux_m, labels_flux, prefer_zero_noise=True)
    tx_best_row, tx_lbl = pick_representative_labels(df_tx_full_m, labels_tx_full, prefer_zero_noise=True)
    tx_hvg_best_row, tx_hvg_lbl = pick_representative_labels(df_tx_hvg_m, labels_tx_hvg, prefer_zero_noise=True)

    cross_ari_flux_vs_tx_full = float(adjusted_rand_score(flux_lbl.reindex(sample_ids), tx_lbl.reindex(sample_ids)))
    cross_ari_flux_vs_tx_hvg = float(adjusted_rand_score(flux_lbl.reindex(sample_ids), tx_hvg_lbl.reindex(sample_ids)))

    summary_rows = []
    for label, df_m, ari_all, ari_nn, cross_ari in [
        ('Flujos Metabólicos (7,706)', df_flux_m, ari_flux_all, ari_flux_nn, 1.0),
        ('Transcriptómica (70,523)', df_tx_full_m, ari_tx_full_all, ari_tx_full_nn, cross_ari_flux_vs_tx_full),
        ('Transcriptómica HVG (7,706)', df_tx_hvg_m, ari_tx_hvg_all, ari_tx_hvg_nn, cross_ari_flux_vs_tx_hvg),
    ]:
        summary_rows.append({
            'modality': label,
            'max_silhouette_distance': float(df_m['silhouette_distance'].max()),
            'mean_silhouette_distance': float(df_m['silhouette_distance'].mean()),
            'median_silhouette_distance': float(df_m['silhouette_distance'].median()),
            'best_dbi_mds': float(df_m['davies_bouldin_best_mds'].min()),
            'mean_dbi_mds': float(df_m['davies_bouldin_best_mds'].mean()),
            'best_dbi_umap': float(df_m['davies_bouldin_best_umap'].min()),
            'mean_dbi_umap': float(df_m['davies_bouldin_best_umap'].mean()),
            'mean_cross_algorithm_ari_all': ari_all,
            'mean_cross_algorithm_ari_no_noise': ari_nn,
            'ari_vs_flux_consensus': cross_ari,
        })
    df_summary = pd.DataFrame(summary_rows)
    df_summary.to_csv(os.path.join(args.output_dir, 'comparison_global_summary.csv'), index=False)

    print("\n=== RESUMEN GLOBAL: FLUJOS METABÓLICOS VS TRANSCRIPTÓMICA ===", flush=True)
    print(df_summary.to_string(index=False), flush=True)

    print("\n=== DETALLE POR ALGORITMO ===", flush=True)
    show_cols = [
        'modality', 'algorithm', 'best_data_type', 'best_k', 'silhouette_distance',
        'davies_bouldin_best_mds', 'davies_bouldin_best_umap', 'noise_percentage', 'cluster_sizes_str',
    ]
    print(df_all_m[show_cols].to_string(index=False), flush=True)

    print("\n5. Generando figura comparativa (UMAPs + Silhouette + Davies-Bouldin)...", flush=True)
    fig_png = os.path.join(args.output_dir, 'Figure_Transcriptomics_vs_Flux_Comparison.png')
    fig_pdf = os.path.join(args.output_dir, 'Figure_Transcriptomics_vs_Flux_Comparison.pdf')
    make_comparison_figure(
        dist_flux=dist_flux,
        dist_tx_full=dist_tx_full,
        df_flux_m=df_flux_m,
        df_tx_full_m=df_tx_full_m,
        df_tx_hvg_m=df_tx_hvg_m,
        labels_flux=labels_flux,
        labels_tx_full=labels_tx_full,
        ari_flux_all=ari_flux_all,
        ari_tx_full_all=ari_tx_full_all,
        ari_tx_hvg_all=ari_tx_hvg_all,
        cross_ari_flux_vs_tx=cross_ari_flux_vs_tx_full,
        output_png=fig_png,
        output_pdf=fig_pdf,
        seed=args.seed,
    )
    print(f"Figura guardada en:\n  - {fig_png}\n  - {fig_pdf}", flush=True)


if __name__ == '__main__':
    main()
