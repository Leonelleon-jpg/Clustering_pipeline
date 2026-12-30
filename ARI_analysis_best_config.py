import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import adjusted_rand_score


ALGORITHMS = [
    'AGGLOMERATIVE',
    'BIRCH',
    'DBSCAN',
    'FCM',
    'GMM',
    'HDBSCAN',
    'KMEANS',
    'KMEDOIDS',
    'OPTICS',
    'SPECTRAL',
]


def select_best_config(grid_dir, explicit_config=None):
    if explicit_config:
        return explicit_config, None
    summary_path = os.path.join(grid_dir, 'grid_search_best_per_config.csv')
    if not os.path.exists(summary_path):
        raise FileNotFoundError(f"No se encontró el archivo resumen del grid search: {summary_path}")
    df_summary = pd.read_csv(summary_path)
    df_summary = df_summary.sort_values(by='silhouette', ascending=False).reset_index(drop=True)
    best_row = df_summary.iloc[0]
    return str(best_row['config_name']), best_row


def load_rank1_labels(config_dir):
    labels_dict = {}
    meta_rows = []
    common_index = None

    for alg in ALGORITHMS:
        labels_path = os.path.join(config_dir, alg, f'{alg}_TOP_extracted_labels.csv')
        best_path = os.path.join(config_dir, alg, f'{alg}_best_performance_clusters.csv')
        if not os.path.exists(labels_path) or not os.path.exists(best_path):
            raise FileNotFoundError(f"Faltan archivos para {alg} en {config_dir}")

        df_labels = pd.read_csv(labels_path, index_col=0)
        df_labels.index = df_labels.index.astype(str).str.strip()
        df_best = pd.read_csv(best_path)

        rank1_col = df_labels.columns[0]
        series = df_labels[rank1_col]
        if common_index is None:
            common_index = series.index
        else:
            series = series.reindex(common_index)

        if series.isna().any():
            raise ValueError(f"Se encontraron NaN tras alinear muestras para {alg}.")

        labels_dict[alg] = series.astype(int)

        best_row = df_best.iloc[0]
        n_noise = int((series == -1).sum())
        valid_counts = series[series != -1].value_counts().sort_index().to_dict()
        meta_rows.append({
            'algorithm': alg,
            'rank1_column': rank1_col,
            'data_type': best_row.get('data_type', ''),
            'k': int(best_row.get('k', len(valid_counts))),
            'silhouette_distance': float(best_row.get('silhouette', np.nan)),
            'silhouette_space': float(best_row.get('silhouette_space', np.nan)),
            'davies_bouldin': float(best_row.get('davies_bouldin', np.nan)),
            'n_samples': len(series),
            'n_noise': n_noise,
            'noise_pct': (n_noise * 100.0) / len(series),
            'cluster_counts': str(valid_counts),
        })

    df_all_labels = pd.DataFrame(labels_dict, index=common_index)
    df_meta = pd.DataFrame(meta_rows)
    return df_all_labels, df_meta


def compute_ari_matrices(df_labels):
    algs = list(df_labels.columns)
    n = len(algs)
    ari_all = pd.DataFrame(np.ones((n, n), dtype=float), index=algs, columns=algs)
    ari_no_noise = pd.DataFrame(np.ones((n, n), dtype=float), index=algs, columns=algs)
    n_common_no_noise = pd.DataFrame(np.zeros((n, n), dtype=int), index=algs, columns=algs)

    for i, alg_i in enumerate(algs):
        y_i = df_labels[alg_i].to_numpy()
        for j, alg_j in enumerate(algs):
            y_j = df_labels[alg_j].to_numpy()
            ari_all.iloc[i, j] = adjusted_rand_score(y_i, y_j)

            mask = (y_i != -1) & (y_j != -1)
            n_common_no_noise.iloc[i, j] = int(mask.sum())
            if mask.sum() > 1:
                ari_no_noise.iloc[i, j] = adjusted_rand_score(y_i[mask], y_j[mask])
            else:
                ari_no_noise.iloc[i, j] = np.nan

    return ari_all, ari_no_noise, n_common_no_noise


def plot_ari_heatmaps(ari_all, ari_no_noise, n_samples, config_name, output_path):
    sns.set_theme(style='white', font_scale=0.95)
    fig, axes = plt.subplots(1, 2, figsize=(18, 7.5))

    sns.heatmap(
        ari_all,
        ax=axes[0],
        annot=True,
        fmt='.3f',
        cmap='YlGnBu',
        vmin=0.0,
        vmax=1.0,
        square=True,
        linewidths=0.5,
        cbar_kws={'shrink': 0.8, 'label': 'Adjusted Rand Index (ARI)'},
    )
    axes[0].set_title(f'ARI — Todas las muestras (N={n_samples}, ruido incluido)', fontweight='bold', pad=12)
    axes[0].tick_params(axis='x', rotation=45)
    axes[0].tick_params(axis='y', rotation=0)

    sns.heatmap(
        ari_no_noise,
        ax=axes[1],
        annot=True,
        fmt='.3f',
        cmap='YlGnBu',
        vmin=0.0,
        vmax=1.0,
        square=True,
        linewidths=0.5,
        cbar_kws={'shrink': 0.8, 'label': 'Adjusted Rand Index (ARI)'},
    )
    axes[1].set_title('ARI — Excluyendo ruido (-1) por pares', fontweight='bold', pad=12)
    axes[1].tick_params(axis='x', rotation=45)
    axes[1].tick_params(axis='y', rotation=0)

    fig.suptitle(
        f'Concordancia entre los 10 algoritmos (Rank 1) — {config_name}',
        fontsize=14,
        fontweight='bold',
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(
        description='Calcula la matriz de Adjusted Rand Index (ARI) entre los 10 algoritmos de la mejor configuración del grid search.'
    )
    parser.add_argument(
        '--grid-dir',
        default=os.path.join(base_dir, 'grid_search_results'),
        help='Carpeta raíz de resultados del grid search.',
    )
    parser.add_argument(
        '--config',
        default=None,
        help='Nombre de una configuración específica (si se omite, elige la de mayor Silhouette sobre distance_matrix).',
    )
    args = parser.parse_args()

    config_name, best_row = select_best_config(args.grid_dir, args.config)
    config_dir = os.path.join(args.grid_dir, config_name)
    print(f"Mejor configuración seleccionada: {config_name}")
    if best_row is not None:
        print(
            f"  -> Mejor algoritmo: {best_row['algorithm']} ({best_row['data_type']}, k={int(best_row['k'])}), "
            f"Silhouette(distance_matrix)={float(best_row['silhouette']):.6f}"
        )

    df_labels, df_meta = load_rank1_labels(config_dir)
    ari_all, ari_no_noise, n_common = compute_ari_matrices(df_labels)

    # Calcular ARI promedio por algoritmo (sin diagonal)
    algs = list(df_labels.columns)
    mean_all = []
    mean_no_noise = []
    for alg in algs:
        others = [a for a in algs if a != alg]
        mean_all.append(ari_all.loc[alg, others].mean())
        mean_no_noise.append(ari_no_noise.loc[alg, others].mean())
    df_meta['mean_ari_all_samples'] = mean_all
    df_meta['mean_ari_without_noise'] = mean_no_noise

    out_all = os.path.join(config_dir, 'ARI_matrix_all_samples.csv')
    out_no_noise = os.path.join(config_dir, 'ARI_matrix_without_noise.csv')
    out_n_common = os.path.join(config_dir, 'ARI_pairwise_n_samples_without_noise.csv')
    out_meta = os.path.join(config_dir, 'ARI_algorithms_summary.csv')
    out_fig = os.path.join(config_dir, 'ARI_heatmap_best_config.png')

    ari_all.to_csv(out_all)
    ari_no_noise.to_csv(out_no_noise)
    n_common.to_csv(out_n_common)
    df_meta.to_csv(out_meta, index=False)
    plot_ari_heatmaps(ari_all, ari_no_noise, len(df_labels), config_name, out_fig)

    print("\n=== RESUMEN DE LOS 10 ALGORITMOS (RANK 1) ===")
    print(
        df_meta[
            ['algorithm', 'data_type', 'k', 'silhouette_distance', 'n_noise', 'mean_ari_all_samples', 'mean_ari_without_noise']
        ].to_string(index=False)
    )

    print("\n=== MATRIZ ARI (TODAS LAS 331 MUESTRAS, RUIDO INCLUIDO) ===")
    print(ari_all.round(4).to_string())

    print("\n=== MATRIZ ARI (EXCLUYENDO RUIDO -1 POR PARES) ===")
    print(ari_no_noise.round(4).to_string())

    print(f"\nArchivos guardados en: {config_dir}")


if __name__ == '__main__':
    main()
