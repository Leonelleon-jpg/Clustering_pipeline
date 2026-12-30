import argparse
import contextlib
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
from scipy.io import loadmat

from AutomatedClustering import ClusteringAutomatization


ALGORITHMS = [
    'AGGLOMERATIVE', 'BIRCH', 'DBSCAN', 'FCM', 'GMM',
    'HDBSCAN', 'KMEANS', 'KMEDOIDS', 'OPTICS', 'SPECTRAL',
]

DEFAULT_FLUX_DISTANCES = [
    'cosine',
    'euclidean',
    'manhattan',
    'pearson_correlation',
    'spearman_correlation',
]

DEFAULT_WEIGHT_PAIRS = [
    (0.1, 0.9),
    (0.3, 0.7),
    (0.5, 0.5),
    (0.7, 0.3),
    (0.9, 0.1),
]


def flatten_matlab_1d(obj):
    """Convert MATLAB object arrays like array(['GSM...'], dtype='<U10')
    into plain Python strings for pandas alignment.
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


def load_metabolic_dataframe(mat_path):
    data = loadmat(mat_path)
    rxns_names = flatten_matlab_1d(data['TodasLasReacciones'][:, 0])
    mat_names = flatten_matlab_1d(data['nombresClustering'][0, :])
    return pd.DataFrame(data['MatrizClustering'], columns=rxns_names, index=mat_names)


def validate_weight_pairs(weight_pairs):
    validated = []
    for alpha, beta in weight_pairs:
        alpha = round(float(alpha), 6)
        beta = round(float(beta), 6)
        if alpha <= 0.0 or beta <= 0.0:
            raise ValueError(f"Los pesos deben ser mayores a 0; recibido alpha={alpha}, beta={beta}.")
        if not np.isclose(alpha + beta, 1.0, atol=1e-6):
            raise ValueError(f"alpha + beta debe sumar 1.0; recibido alpha={alpha}, beta={beta} (suma={alpha + beta}).")
        validated.append((alpha, beta))
    return validated


def format_config_name(flux_distance, alpha, beta):
    return f"custom_{flux_distance}_alpha{alpha:.1f}_beta{beta:.1f}"


def is_config_completed(config_dir):
    meta_path = os.path.join(config_dir, 'config_metadata.json')
    if not os.path.exists(meta_path):
        return False
    try:
        with open(meta_path, 'r', encoding='utf-8') as f:
            meta = json.load(f)
        return bool(meta.get('completed', False))
    except (OSError, json.JSONDecodeError):
        return False


def collect_config_summary_rows(config_dir, config_name, flux_distance, alpha, beta):
    rows = []
    for alg in ALGORITHMS:
        best_path = os.path.join(config_dir, alg, f'{alg}_best_performance_clusters.csv')
        if not os.path.exists(best_path):
            continue
        df_best = pd.read_csv(best_path)
        if df_best.empty:
            continue
        for rank_idx, (_, row) in enumerate(df_best.iterrows(), start=1):
            row_dict = {
                'config_name': config_name,
                'distance_metric': 'custom',
                'custom_flux_distance': flux_distance,
                'alpha_flux': alpha,
                'beta_struct': beta,
                'algorithm': alg,
                'rank_in_algorithm': rank_idx,
            }
            for col, val in row.items():
                if str(col).lower().startswith('unnamed:'):
                    continue
                row_dict[col] = val
            rows.append(row_dict)
    return rows


def save_master_summaries(output_root, all_rows):
    if not all_rows:
        return

    df_all = pd.DataFrame(all_rows)
    if 'silhouette' in df_all.columns:
        df_all = df_all.sort_values(
            by=['silhouette', 'davies_bouldin'],
            ascending=[False, True],
            na_position='last',
        ).reset_index(drop=True)

    all_path = os.path.join(output_root, 'grid_search_all_best_clusters.csv')
    df_all.to_csv(all_path, index=False)

    df_rank1 = df_all[df_all['rank_in_algorithm'] == 1].copy()
    rank1_path = os.path.join(output_root, 'grid_search_best_per_config_and_algorithm.csv')
    df_rank1.to_csv(rank1_path, index=False)

    best_per_cfg = (
        df_all.drop_duplicates(subset=['config_name'], keep='first')
        .sort_values(by=['silhouette', 'davies_bouldin'], ascending=[False, True], na_position='last')
        .reset_index(drop=True)
    )
    cfg_path = os.path.join(output_root, 'grid_search_best_per_config.csv')
    best_per_cfg.to_csv(cfg_path, index=False)


def parse_args():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(
        description='Grid search de distancias y pesos (alpha=flujo, beta=estructura) sobre ClusteringAutomatization.'
    )
    parser.add_argument(
        '--mat-file',
        default=os.path.join(base_dir, 'DatosClustering_Norma2_Diabético_todos.mat'),
        help='Ruta al archivo .mat con la matriz metabólica.',
    )
    parser.add_argument(
        '--output-dir',
        default=os.path.join(base_dir, 'grid_search_results'),
        help='Carpeta donde se guardarán todos los resultados del grid search.',
    )
    parser.add_argument(
        '--distances',
        nargs='+',
        default=DEFAULT_FLUX_DISTANCES,
        choices=DEFAULT_FLUX_DISTANCES,
        help='Distancias de flujo a evaluar dentro del método custom.',
    )
    parser.add_argument(
        '--alphas',
        nargs='+',
        type=float,
        default=[pair[0] for pair in DEFAULT_WEIGHT_PAIRS],
        help='Valores de alpha (peso de flujo, 0 < alpha < 1). beta se calcula como 1 - alpha.',
    )
    parser.add_argument('--k-min', type=int, default=2, help='Valor mínimo de k (inclusive).')
    parser.add_argument('--k-max', type=int, default=10, help='Valor máximo de k (inclusive).')
    parser.add_argument('--components', type=int, default=50, help='Dimensiones de los embeddings.')
    parser.add_argument('--seed', type=int, default=42, help='Semilla aleatoria.')
    parser.add_argument('--no-resume', action='store_true', help='Re-ejecuta configuraciones aunque ya estén completadas.')
    parser.add_argument(
        '--threading',
        action='store_true',
        help='Usa backend de hilos en joblib (útil en entornos donde loky/wmic no puede crear subprocesos).',
    )
    parser.add_argument(
        '--skip-master-summary',
        action='store_true',
        help='Omite la escritura de CSVs maestros globales (útil al correr subconjuntos en paralelo).',
    )
    parser.add_argument(
        '--merge-only',
        action='store_true',
        help='Solo consolida los CSVs maestros globales a partir de las configuraciones ya completadas.',
    )
    return parser.parse_args()


def rebuild_master_summaries(output_dir, distances, weight_pairs):
    all_summary_rows = []
    found_configs = 0
    for flux_distance in distances:
        for alpha, beta in weight_pairs:
            config_name = format_config_name(flux_distance, alpha, beta)
            config_dir = os.path.join(output_dir, config_name)
            if is_config_completed(config_dir):
                found_configs += 1
                all_summary_rows.extend(
                    collect_config_summary_rows(config_dir, config_name, flux_distance, alpha, beta)
                )
    save_master_summaries(output_dir, all_summary_rows)
    print(f"Consolidación completa: {found_configs} configuraciones incluidas, {len(all_summary_rows)} filas totales.", flush=True)


def run_grid_search(args):
    weight_pairs = validate_weight_pairs([(a, round(1.0 - a, 6)) for a in args.alphas])
    k_range = range(args.k_min, args.k_max + 1)
    os.makedirs(args.output_dir, exist_ok=True)

    if args.merge_only:
        rebuild_master_summaries(args.output_dir, args.distances, weight_pairs)
        summary_path = os.path.join(args.output_dir, 'grid_search_best_per_config.csv')
        if os.path.exists(summary_path):
            print("\n=== TOP 10 CONFIGURACIONES POR SILHOUETTE (sobre self.distance_matrix) ===", flush=True)
            df_top = pd.read_csv(summary_path)
            cols_to_show = [
                c for c in [
                    'config_name', 'algorithm', 'data_type', 'k', 'silhouette',
                    'silhouette_space', 'davies_bouldin', 'entropy_balance',
                    'min_cluster_pct', 'cluster_sizes_str',
                ] if c in df_top.columns
            ]
            print(df_top[cols_to_show].head(10).to_string(index=False), flush=True)
        return

    print(f"Cargando datos metabólicos desde: {args.mat_file}", flush=True)
    df_metabolico = load_metabolic_dataframe(args.mat_file)
    print(f"Matriz cargada: {df_metabolico.shape[0]} muestras x {df_metabolico.shape[1]} reacciones", flush=True)

    total_configs = len(args.distances) * len(weight_pairs)
    print(
        f"Iniciando Grid Search: {len(args.distances)} distancias x {len(weight_pairs)} pares (alpha, beta) "
        f"= {total_configs} configuraciones -> {args.output_dir}",
        flush=True,
    )

    # Preprocesamiento y matriz estructural de Jaccard una sola vez
    base_pipeline = ClusteringAutomatization(data=df_metabolico, name='Base', seed=args.seed, output_dir=args.output_dir)
    base_pipeline.preprocess()

    jaccard_matrix = None
    all_summary_rows = []
    completed_count = 0
    grid_start = time.time()

    backend_ctx = joblib.parallel_backend('threading') if args.threading else contextlib.nullcontext()

    with backend_ctx:
        for flux_distance in args.distances:
            flux_matrix_norm = None

            for alpha, beta in weight_pairs:
                completed_count += 1
                config_name = format_config_name(flux_distance, alpha, beta)
                config_dir = os.path.join(args.output_dir, config_name)
                os.makedirs(config_dir, exist_ok=True)

                if not args.no_resume and is_config_completed(config_dir):
                    print(
                        f"\n[{completed_count}/{total_configs}] {config_name} -> Ya completado (omitiendo, usando resultados guardados).",
                        flush=True,
                    )
                    if not args.skip_master_summary:
                        all_summary_rows.extend(
                            collect_config_summary_rows(config_dir, config_name, flux_distance, alpha, beta)
                        )
                        save_master_summaries(args.output_dir, all_summary_rows)
                    continue

                if jaccard_matrix is None:
                    t_j = time.time()
                    print("\nPrecalculando matriz estructural de Jaccard (1 vez para todo el grid)...", flush=True)
                    jaccard_matrix = base_pipeline.compute_jaccard_matrix()
                    print(f"  -> Matriz de Jaccard lista en {time.time() - t_j:.2f}s", flush=True)

                if flux_matrix_norm is None:
                    t_f = time.time()
                    print(f"\nPrecalculando matriz de flujo normalizada para '{flux_distance}'...", flush=True)
                    flux_matrix_norm = base_pipeline.compute_custom_flux_matrix(distance=flux_distance)
                    print(f"  -> Matriz de flujo '{flux_distance}' lista en {time.time() - t_f:.2f}s", flush=True)

                print(
                    f"\n==================== [{completed_count}/{total_configs}] {config_name} "
                    f"(flux={flux_distance}, alpha={alpha}, beta={beta}) ====================",
                    flush=True,
                )
                t_cfg = time.time()

                distance_total = (flux_matrix_norm * alpha) + (jaccard_matrix * beta)
                np.fill_diagonal(distance_total, 0.0)
                distance_total = np.clip(distance_total, a_min=0, a_max=None)

                pipeline = ClusteringAutomatization(
                    data=df_metabolico,
                    name=config_name,
                    seed=args.seed,
                    output_dir=config_dir,
                )
                pipeline.execute_all(
                    k_range=k_range,
                    components=args.components,
                    distance_metric='custom',
                    flux=alpha,
                    struct=beta,
                    custom_flux_distance=flux_distance,
                    precomputed_distance_matrix=distance_total,
                )
                pipeline.get_clusters_performance_and_best_clusters()
                pipeline.get_labels_best_clusters()

                elapsed = time.time() - t_cfg
                metadata = {
                    'config_name': config_name,
                    'distance_metric': 'custom',
                    'custom_flux_distance': flux_distance,
                    'alpha_flux': alpha,
                    'beta_struct': beta,
                    'components': args.components,
                    'k_range': [args.k_min, args.k_max],
                    'seed': args.seed,
                    'elapsed_seconds': round(elapsed, 2),
                    'completed': True,
                }
                with open(os.path.join(config_dir, 'config_metadata.json'), 'w', encoding='utf-8') as f:
                    json.dump(metadata, f, indent=2)

                if not args.skip_master_summary:
                    all_summary_rows.extend(
                        collect_config_summary_rows(config_dir, config_name, flux_distance, alpha, beta)
                    )
                    save_master_summaries(args.output_dir, all_summary_rows)
                print(
                    f"Configuración {config_name} completada en {elapsed:.1f}s "
                    f"(acumulado: {(time.time() - grid_start) / 60:.1f} min).",
                    flush=True,
                )

    total_min = (time.time() - grid_start) / 60.0
    print(f"\nGrid Search finalizado en {total_min:.2f} minutos.", flush=True)
    if args.skip_master_summary:
        return
    summary_path = os.path.join(args.output_dir, 'grid_search_best_per_config.csv')
    if os.path.exists(summary_path):
        print("\n=== TOP 10 CONFIGURACIONES POR SILHOUETTE (sobre self.distance_matrix) ===", flush=True)
        df_top = pd.read_csv(summary_path)
        cols_to_show = [
            c for c in [
                'config_name', 'algorithm', 'data_type', 'k', 'silhouette',
                'silhouette_space', 'davies_bouldin', 'entropy_balance',
                'min_cluster_pct', 'cluster_sizes_str',
            ] if c in df_top.columns
        ]
        print(df_top[cols_to_show].head(10).to_string(index=False), flush=True)


if __name__ == '__main__':
    run_grid_search(parse_args())
