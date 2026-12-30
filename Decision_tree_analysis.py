import argparse
import contextlib
import json
import os
import random
import secrets

import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.io import loadmat
from sklearn.metrics import accuracy_score
from sklearn.model_selection import GridSearchCV, StratifiedKFold
from sklearn.tree import DecisionTreeClassifier, plot_tree


ALGORITHMS = [
    'AGGLOMERATIVE', 'BIRCH', 'DBSCAN', 'FCM', 'GMM',
    'HDBSCAN', 'KMEANS', 'KMEDOIDS', 'OPTICS', 'SPECTRAL',
]

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DEFAULT_GRID_DIR = os.path.join(BASE_DIR, 'grid_search_results')
RUN_COUNT = 10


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


def select_best_grid_config(grid_dir, explicit_config=None):
    if explicit_config:
        return explicit_config
    summary_path = os.path.join(grid_dir, 'grid_search_best_per_config.csv')
    if not os.path.exists(summary_path):
        raise FileNotFoundError(
            f"No se encontró '{summary_path}'. Especifica --config o ejecuta primero el grid search."
        )
    df_summary = pd.read_csv(summary_path)
    df_summary = df_summary.sort_values(by='silhouette', ascending=False).reset_index(drop=True)
    return str(df_summary.iloc[0]['config_name'])


def load_metabolic_features(mat_path):
    data_features = loadmat(mat_path)
    rxns_names = flatten_matlab_1d(data_features['TodasLasReacciones'][:, 0])
    names = [s.strip() for s in flatten_matlab_1d(data_features['nombresClustering'][0, :])]
    df_metabolico = pd.DataFrame(data_features['MatrizClustering'], columns=rxns_names, index=names)
    df_metabolico.index.name = 'index'
    return df_metabolico


def parse_args():
    parser = argparse.ArgumentParser(
        description='Evalúa árboles de decisión (10 corridas) para la configuración con mejor Silhouette del grid search.'
    )
    parser.add_argument('--seed', type=int, help='Semilla maestra a utilizar.')
    parser.add_argument(
        '--new-seed',
        action='store_true',
        help='Genera una nueva semilla y reemplaza la semilla guardada.',
    )
    parser.add_argument(
        '--grid-dir',
        default=DEFAULT_GRID_DIR,
        help='Carpeta raíz de resultados del grid search.',
    )
    parser.add_argument(
        '--config',
        default=None,
        help='Nombre de configuración específica dentro de --grid-dir (si se omite, elige la de mayor Silhouette).',
    )
    parser.add_argument(
        '--output-dir',
        default=None,
        help='Carpeta de salida para los árboles (por defecto <grid-dir>/<config>/decision_trees).',
    )
    parser.add_argument(
        '--algorithms',
        nargs='+',
        default=ALGORITHMS,
        choices=ALGORITHMS,
        help='Subconjunto de algoritmos a evaluar.',
    )
    parser.add_argument('--runs', type=int, default=RUN_COUNT, help='Número de corridas/semillas (por defecto 10).')
    parser.add_argument('--n-jobs', type=int, default=4, help='Hilos/trabajadores para GridSearchCV.')
    parser.add_argument('--threading', action='store_true', help='Usa backend threading en joblib.')
    parser.add_argument('--shard-tag', default=None, help='Etiqueta opcional para guardar CSVs parciales sin sobrescribir.')
    parser.add_argument('--merge-only', action='store_true', help='Combina los CSVs parciales de shards en los archivos finales.')
    return parser.parse_args()


def merge_shard_outputs(output_dir, aggregate_dir, best_config, master_seed, runs):
    fold_dfs = []
    for f in sorted(os.listdir(output_dir)):
        if f.startswith('decision_tree_fold_results_') and f.endswith('.csv'):
            fold_dfs.append(pd.read_csv(os.path.join(output_dir, f)))
    if fold_dfs:
        pd.concat(fold_dfs, ignore_index=True).to_csv(
            os.path.join(output_dir, 'decision_tree_fold_results.csv'),
            index=False,
        )

    for run_number in range(1, runs + 1):
        run_dir = os.path.join(output_dir, f'run_{run_number:02d}')
        if not os.path.isdir(run_dir):
            continue
        for prefix, target in [
            ('decision_tree_fold_results_', 'decision_tree_fold_results.csv'),
            ('selected_trees_summary_', 'selected_trees_summary.csv'),
        ]:
            parts = [
                pd.read_csv(os.path.join(run_dir, fname))
                for fname in sorted(os.listdir(run_dir))
                if fname.startswith(prefix) and fname.endswith('.csv')
            ]
            if parts:
                pd.concat(parts, ignore_index=True).to_csv(os.path.join(run_dir, target), index=False)

    agg_parts = [
        pd.read_csv(os.path.join(aggregate_dir, fname))
        for fname in sorted(os.listdir(aggregate_dir))
        if fname.startswith('closest_trees_summary_') and fname.endswith('.csv')
    ]
    df_agg = pd.concat(agg_parts, ignore_index=True) if agg_parts else pd.DataFrame()
    if not df_agg.empty:
        df_agg = df_agg.sort_values(by=['algoritmo', 'ranking']).reset_index(drop=True)
    df_agg.to_csv(os.path.join(aggregate_dir, 'closest_trees_summary.csv'), index=False)

    seed_file = os.path.join(output_dir, 'decision_tree_reproducibility.json')
    with open(seed_file, 'w', encoding='utf-8') as f:
        json.dump(
            {
                'config_name': best_config,
                'master_seed': master_seed,
                'run_count': runs,
                'evaluated_ranks': [1, 2, 3],
                'algorithms': ALGORITHMS,
            },
            f,
            indent=2,
        )
    print(f"Consolidación completada en {output_dir}: {len(df_agg)} modelos finales.", flush=True)
    if not df_agg.empty:
        print(
            df_agg[
                ['algoritmo', 'ranking', 'label_column', 'average_of_selected_tree_scores', 'selected_run', 'selected_fold_score', 'top_features']
            ].to_string(index=False),
            flush=True,
        )


def main():
    args = parse_args()
    best_config = select_best_grid_config(args.grid_dir, args.config)
    config_dir = os.path.join(args.grid_dir, best_config)
    if not os.path.isdir(config_dir):
        raise FileNotFoundError(f"No existe el directorio de configuración: {config_dir}")

    output_dir = args.output_dir or os.path.join(config_dir, 'decision_trees')
    seed_file = os.path.join(output_dir, 'decision_tree_reproducibility.json')
    aggregate_dir = os.path.join(output_dir, 'closest_to_10_run_average')

    if args.seed is not None:
        master_seed = args.seed
    elif os.path.exists(seed_file) and not args.new_seed:
        with open(seed_file, 'r', encoding='utf-8') as f:
            master_seed = json.load(f)['master_seed']
    else:
        master_seed = secrets.randbelow(2**32 - 1)

    os.makedirs(output_dir, exist_ok=True)
    os.makedirs(aggregate_dir, exist_ok=True)

    if args.merge_only:
        merge_shard_outputs(output_dir, aggregate_dir, best_config, master_seed, args.runs)
        return

    print(f"Configuración seleccionada (mejor Silhouette): {best_config}")
    print(f"Carpeta de etiquetas: {config_dir}")
    print(f"Carpeta de salida:    {output_dir}")
    print(f"Master seed:          {master_seed}")

    df_metabolico = load_metabolic_features(os.path.join(BASE_DIR, 'DatosClustering_Norma2_Diabético_todos.mat'))
    feature_names = df_metabolico.columns

    results_rows = []
    seed_generator = random.Random(master_seed)
    run_candidates = {}

    backend_ctx = (
        joblib.parallel_backend('threading', n_jobs=args.n_jobs)
        if args.threading
        else contextlib.nullcontext()
    )

    with backend_ctx:
        for run_number in range(1, args.runs + 1):
            run_seed = seed_generator.randrange(1, 2**32 - 1)
            run_seed_generator = random.Random(run_seed)
            # Generamos semillas para todos los ALGORITHMS en orden fijo para reproducibilidad exacta
            all_algorithm_seeds = {
                algorithm: run_seed_generator.randrange(1, 2**32 - 1)
                for algorithm in ALGORITHMS
            }
            run_output_dir = os.path.join(output_dir, f'run_{run_number:02d}')
            os.makedirs(run_output_dir, exist_ok=True)
            run_results_rows = []
            run_selected_rows = []

            print(f'\n========== Corrida {run_number}/{args.runs} ==========', flush=True)

            for alg in args.algorithms:
                print(f"[{alg}] Procesando...", flush=True)
                algorithm_seed = all_algorithm_seeds[alg]

                best_path = os.path.join(config_dir, alg, f'{alg}_best_performance_clusters.csv')
                labels_path = os.path.join(config_dir, alg, f'{alg}_TOP_extracted_labels.csv')
                if not os.path.exists(best_path) or not os.path.exists(labels_path):
                    print(f'[{alg}] Omitido: faltan archivos de configuraciones o etiquetas.')
                    continue

                best_configurations = pd.read_csv(best_path).head(3)
                df_labels = pd.read_csv(labels_path, index_col=0)

                label_columns = list(df_labels.columns[:3])
                rank_count = min(3, len(label_columns), len(best_configurations))
                if rank_count == 0:
                    print(f'[{alg}] Omitido: no hay configuraciones completas.')
                    continue
                label_columns = label_columns[:rank_count]
                best_configurations = best_configurations.head(rank_count)

                df_labels.index = (
                    df_labels.index.astype(str)
                    .str.strip()
                    .str.replace(r"^\['(.*)'\]$", r'\1', regex=True)
                )
                df_labels.index.name = 'index'

                for rank, label_column in enumerate(label_columns, start=1):
                    df_supervised = df_metabolico.join(df_labels[[label_column]], how='inner')
                    # Excluir muestras de ruido (-1) si provienen de DBSCAN / HDBSCAN / OPTICS
                    df_supervised = df_supervised[df_supervised[label_column] != -1]

                    X = df_supervised.drop(columns=[label_column])
                    y = df_supervised[label_column].astype(int)
                    class_counts = y.value_counts()
                    if len(class_counts) < 2 or int(class_counts.min()) < 10:
                        print(
                            f'[{alg}] Rank {rank} omitido: clases={len(class_counts)}, '
                            f'mínimo por clase={int(class_counts.min()) if not class_counts.empty else 0} (< 10 para CV 10-fold).'
                        )
                        continue

                    X_np = X.to_numpy(dtype=np.float32)
                    y_np = y.to_numpy()
                    configuration = best_configurations.iloc[rank - 1].to_dict()

                    external_cv = StratifiedKFold(
                        n_splits=10,
                        shuffle=True,
                        random_state=algorithm_seed,
                    )

                    stored_models = []
                    for fold, (train_index, test_index) in enumerate(external_cv.split(X_np, y_np), start=1):
                        X_train, X_test = X_np[train_index], X_np[test_index]
                        y_train, y_test = y_np[train_index], y_np[test_index]

                        grid_search = GridSearchCV(
                            estimator=DecisionTreeClassifier(random_state=algorithm_seed),
                            param_grid={
                                'max_depth': [4, 5, 6],
                                'min_samples_split': [10, 20, 40],
                                'min_samples_leaf': [5, 10, 20],
                            },
                            scoring='accuracy',
                            cv=StratifiedKFold(
                                n_splits=5,
                                shuffle=True,
                                random_state=algorithm_seed,
                            ),
                            n_jobs=args.n_jobs,
                        )

                        grid_search.fit(X_train, y_train)
                        best_model = grid_search.best_estimator_
                        y_pred = best_model.predict(X_test)
                        score = accuracy_score(y_test, y_pred)

                        stored_models.append({
                            'fold': fold,
                            'modelo': best_model,
                            'hiperparametros': grid_search.best_params_,
                            'score': score,
                        })

                        result_row = {
                            'config_name': best_config,
                            'run': run_number,
                            'run_seed': run_seed,
                            'algoritmo': alg,
                            'ranking': rank,
                            'label_column': label_column,
                            'n_samples_no_noise': len(y_np),
                            'configuration': json.dumps(configuration, default=str, sort_keys=True),
                            'fold': fold,
                            'score': score,
                            'best_params': json.dumps(grid_search.best_params_, sort_keys=True),
                            'master_seed': master_seed,
                            'algorithm_seed': algorithm_seed,
                            'tree_random_state': best_model.random_state,
                            'external_cv_random_state': algorithm_seed,
                            'internal_cv_random_state': algorithm_seed,
                        }
                        results_rows.append(result_row)
                        run_results_rows.append(result_row)

                    average_score = sum(item['score'] for item in stored_models) / len(stored_models)
                    selected_model = min(
                        stored_models,
                        key=lambda item: abs(item['score'] - average_score),
                    )
                    print(
                        f"  Rank {rank} ({label_column}) -> Promedio CV: {average_score:.4f} | "
                        f"Fold cercano: {selected_model['fold']} ({selected_model['score']:.4f})",
                        flush=True,
                    )

                    plt.figure(figsize=(24, 14))
                    plot_tree(
                        selected_model['modelo'],
                        feature_names=feature_names,
                        class_names=[str(clase) for clase in selected_model['modelo'].classes_],
                        filled=True,
                        rounded=True,
                        proportion=True,
                        fontsize=8,
                    )
                    plt.title(
                        f'{best_config} | {alg} - Ranking {rank} - Árbol más cercano al promedio '
                        f'(fold {selected_model["fold"]}, score {selected_model["score"]:.4f})'
                    )
                    plt.tight_layout()
                    plt.savefig(
                        os.path.join(run_output_dir, f'{alg}_rank{rank}_decision_tree.png'),
                        dpi=300,
                        bbox_inches='tight',
                    )
                    plt.close()

                    candidate = {
                        'run': run_number,
                        'run_seed': run_seed,
                        'average_score': average_score,
                        'selected_fold': selected_model['fold'],
                        'selected_score': selected_model['score'],
                        'model': selected_model['modelo'],
                        'feature_names': feature_names,
                        'label_column': label_column,
                        'configuration': configuration,
                    }
                    run_candidates.setdefault((alg, rank), []).append(candidate)
                    run_selected_rows.append({
                        'config_name': best_config,
                        'algoritmo': alg,
                        'ranking': rank,
                        'label_column': label_column,
                        'configuration': json.dumps(configuration, default=str, sort_keys=True),
                        'average_of_fold_scores': average_score,
                        'selected_fold': selected_model['fold'],
                        'selected_fold_score': selected_model['score'],
                    })

            suffix = f"_{args.shard_tag}" if args.shard_tag else ""
            pd.DataFrame(run_results_rows).to_csv(
                os.path.join(run_output_dir, f'decision_tree_fold_results{suffix}.csv'),
                index=False,
            )
            pd.DataFrame(run_selected_rows).to_csv(
                os.path.join(run_output_dir, f'selected_trees_summary{suffix}.csv'),
                index=False,
            )
            with open(os.path.join(run_output_dir, 'reproducibility.json'), 'w', encoding='utf-8') as f:
                json.dump(
                    {
                        'config_name': best_config,
                        'master_seed': master_seed,
                        'run': run_number,
                        'run_seed': run_seed,
                        'algorithm_seeds': all_algorithm_seeds,
                        'random_state_used_within_each_algorithm': (
                            'algorithm_seed is used for the decision tree, external CV and internal CV'
                        ),
                    },
                    f,
                    indent=2,
                )

    aggregate_rows = []
    for (alg, rank), candidates in run_candidates.items():
        average_score = sum(item['selected_score'] for item in candidates) / len(candidates)
        selected_run = min(
            candidates,
            key=lambda item: abs(item['selected_score'] - average_score),
        )
        model = selected_run['model']

        # Extraer top features de importancia del árbol seleccionado
        importances = model.feature_importances_
        top_idx = np.argsort(importances)[::-1]
        top_features = [
            f"{selected_run['feature_names'][i]} ({importances[i]:.3f})"
            for i in top_idx[:5]
            if importances[i] > 0
        ]

        plt.figure(figsize=(24, 14))
        plot_tree(
            model,
            feature_names=selected_run['feature_names'],
            class_names=[str(clase) for clase in model.classes_],
            filled=True,
            rounded=True,
            proportion=True,
            fontsize=8,
        )
        plt.title(
            f'{best_config} | {alg} - Ranking {rank} - Árbol más cercano al promedio de las corridas '
            f'(corrida {selected_run["run"]}, score {selected_run["selected_score"]:.4f})'
        )
        plt.tight_layout()
        plt.savefig(
            os.path.join(aggregate_dir, f'{alg}_rank{rank}_decision_tree.png'),
            dpi=300,
            bbox_inches='tight',
        )
        plt.close()

        aggregate_rows.append({
            'config_name': best_config,
            'algoritmo': alg,
            'ranking': rank,
            'label_column': selected_run['label_column'],
            'configuration': json.dumps(selected_run['configuration'], default=str, sort_keys=True),
            'runs_included': len(candidates),
            'average_of_selected_tree_scores': average_score,
            'selected_run': selected_run['run'],
            'selected_run_seed': selected_run['run_seed'],
            'selected_run_average_of_fold_scores': selected_run['average_score'],
            'selected_fold': selected_run['selected_fold'],
            'selected_fold_score': selected_run['selected_score'],
            'top_features': '; '.join(top_features),
        })

    suffix = f"_{args.shard_tag}" if args.shard_tag else ""
    if not args.shard_tag:
        with open(seed_file, 'w', encoding='utf-8') as f:
            json.dump(
                {
                    'config_name': best_config,
                    'master_seed': master_seed,
                    'run_count': args.runs,
                    'evaluated_ranks': [1, 2, 3],
                    'algorithms': args.algorithms,
                },
                f,
                indent=2,
            )

    pd.DataFrame(results_rows).to_csv(
        os.path.join(output_dir, f'decision_tree_fold_results{suffix}.csv'),
        index=False,
    )
    df_agg = pd.DataFrame(aggregate_rows)
    if not df_agg.empty:
        df_agg = df_agg.sort_values(by=['algoritmo', 'ranking']).reset_index(drop=True)
    df_agg.to_csv(
        os.path.join(aggregate_dir, f'closest_trees_summary{suffix}.csv'),
        index=False,
    )

    print("\n=== RESUMEN FINAL DE ÁRBOLES SELECCIONADOS (CLOSEST TO AVERAGE) ===", flush=True)
    if not df_agg.empty:
        print(
            df_agg[
                ['algoritmo', 'ranking', 'label_column', 'average_of_selected_tree_scores', 'selected_run', 'selected_fold_score', 'top_features']
            ].to_string(index=False),
            flush=True,
        )


if __name__ == '__main__':
    main()
