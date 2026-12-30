import argparse
import os
import re

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats


def benjamini_hochberg(pvalues):
    pvals = np.asarray(pvalues, dtype=float)
    n = len(pvals)
    qvals = np.full(n, np.nan, dtype=float)
    valid_mask = ~np.isnan(pvals)
    valid_p = pvals[valid_mask]
    m = len(valid_p)
    if m == 0:
        return qvals
    order = np.argsort(valid_p)
    ranked_p = valid_p[order]
    adj = ranked_p * m / (np.arange(1, m + 1))
    adj = np.minimum.accumulate(adj[::-1])[::-1]
    adj = np.clip(adj, 0.0, 1.0)
    out = np.empty(m, dtype=float)
    out[order] = adj
    qvals[valid_mask] = out
    return qvals


def cramers_v(table):
    chi2 = stats.chi2_contingency(table, correction=False)[0]
    n = table.values.sum()
    min_dim = min(table.shape) - 1
    if n == 0 or min_dim <= 0:
        return np.nan
    return float(np.sqrt(chi2 / (n * min_dim)))


def load_merged_data(config_dir, clinical_csv, algorithm='AGGLOMERATIVE'):
    labels_path = os.path.join(config_dir, algorithm, f'{algorithm}_TOP_extracted_labels.csv')
    if not os.path.exists(labels_path):
        raise FileNotFoundError(f"No se encontró el archivo de etiquetas: {labels_path}")

    df_labels = pd.read_csv(labels_path, index_col=0)
    df_labels.index = df_labels.index.astype(str).str.strip()
    rank1_col = df_labels.columns[0]

    df_clin = pd.read_csv(clinical_csv)
    df_clin['ID_Muestra'] = df_clin['ID_Muestra'].astype(str).str.strip()

    # Variable derivada usada en el proyecto
    if 'hba1c (%)' in df_clin.columns and 'hba1c status' not in df_clin.columns:
        df_clin['hba1c status'] = np.where(df_clin['hba1c (%)'] < 6.0, 'controlled', 'non-controlled')

    # Variable técnica: número numérico de accesión GSM para descartar sesgo de lote/orden
    df_clin['GSM_accession_num'] = df_clin['ID_Muestra'].map(
        lambda s: int(re.search(r'(\d+)', s).group(1)) if re.search(r'(\d+)', s) else np.nan
    )

    df_cluster = pd.DataFrame({'ID_Muestra': df_labels.index, 'Cluster': df_labels[rank1_col].astype(int).values})
    df_merged = df_cluster.merge(df_clin, on='ID_Muestra', how='inner')

    # Excluir ruido si el algoritmo elegido tuviera -1
    df_merged = df_merged[df_merged['Cluster'] != -1].copy()
    clusters = sorted(df_merged['Cluster'].unique())
    if len(clusters) != 2:
        raise ValueError(f"Se esperaban exactamente 2 clusters, pero se encontraron {clusters}.")

    # Renombrar a etiquetas limpias Cluster 0 (n=...) y Cluster 1 (n=...)
    return df_merged, rank1_col, clusters


def run_statistical_tests(df_merged, clusters):
    c0, c1 = clusters[0], clusters[1]
    skip_cols = {'ID_Muestra', 'Cluster', 'Unnamed: 0'}

    cat_rows = []
    cont_rows = []
    const_cols = []

    for col in df_merged.columns:
        if col in skip_cols:
            continue
        series = df_merged[col]
        valid = df_merged[['Cluster', col]].dropna()
        n_unique = valid[col].nunique()

        if n_unique <= 1:
            const_cols.append((col, str(valid[col].iloc[0]) if len(valid) > 0 else 'All NaN'))
            continue

        is_numeric = pd.api.types.is_numeric_dtype(series)
        if not is_numeric or n_unique <= 5:
            # Variable categórica
            ct = pd.crosstab(valid['Cluster'], valid[col])
            chi2_stat, chi2_p, dof, expected = stats.chi2_contingency(ct)
            min_expected = float(expected.min())

            if ct.shape == (2, 2):
                odds_ratio, fisher_p = stats.fisher_exact(ct)
                primary_test = 'Fisher exact'
                primary_p = float(fisher_p)
                primary_stat = float(odds_ratio)
            else:
                odds_ratio = np.nan
                fisher_p = np.nan
                primary_test = 'Chi-square'
                primary_p = float(chi2_p)
                primary_stat = float(chi2_stat)

            v = cramers_v(ct)

            # Resumen de porcentajes por cluster
            pct = ct.div(ct.sum(axis=1), axis=0) * 100.0
            c0_desc = '; '.join([f"{k}: {ct.loc[c0, k]} ({pct.loc[c0, k]:.1f}%)" for k in ct.columns])
            c1_desc = '; '.join([f"{k}: {ct.loc[c1, k]} ({pct.loc[c1, k]:.1f}%)" for k in ct.columns])

            cat_rows.append({
                'variable': col,
                'type': 'categorical',
                'n_valid': len(valid),
                'n_missing': int(series.isna().sum()),
                'test': primary_test,
                'statistic': primary_stat,
                'p_value': primary_p,
                'chi2_stat': float(chi2_stat),
                'chi2_p_value': float(chi2_p),
                'fisher_p_value': float(fisher_p) if not np.isnan(fisher_p) else np.nan,
                'odds_ratio': float(odds_ratio) if not np.isnan(odds_ratio) else np.nan,
                'cramers_v': v,
                'min_expected_freq': min_expected,
                f'cluster_{c0}_summary': c0_desc,
                f'cluster_{c1}_summary': c1_desc,
            })
        else:
            # Variable continua
            g0 = valid.loc[valid['Cluster'] == c0, col].to_numpy(dtype=float)
            g1 = valid.loc[valid['Cluster'] == c1, col].to_numpy(dtype=float)
            u_stat, p_val = stats.mannwhitneyu(g0, g1, alternative='two-sided')
            # Rank-biserial correlation: r_rb = 1 - 2U / (n0*n1) (or 2U/(n0*n1) - 1)
            r_rb = float((2.0 * u_stat) / (len(g0) * len(g1)) - 1.0)

            q0 = np.percentile(g0, [25, 50, 75])
            q1 = np.percentile(g1, [25, 50, 75])
            c0_desc = f"Med {q0[1]:.2f} [{q0[0]:.2f}-{q0[2]:.2f}] | Mean {np.mean(g0):.2f}±{np.std(g0, ddof=1):.2f}"
            c1_desc = f"Med {q1[1]:.2f} [{q1[0]:.2f}-{q1[2]:.2f}] | Mean {np.mean(g1):.2f}±{np.std(g1, ddof=1):.2f}"

            cont_rows.append({
                'variable': col,
                'type': 'continuous',
                'n_valid': len(valid),
                'n_missing': int(series.isna().sum()),
                'test': 'Mann-Whitney U',
                'statistic': float(u_stat),
                'p_value': float(p_val),
                'effect_size_rank_biserial': r_rb,
                f'cluster_{c0}_median': float(q0[1]),
                f'cluster_{c0}_iqr': f"{q0[0]:.2f}-{q0[2]:.2f}",
                f'cluster_{c0}_mean': float(np.mean(g0)),
                f'cluster_{c0}_sd': float(np.std(g0, ddof=1)),
                f'cluster_{c1}_median': float(q1[1]),
                f'cluster_{c1}_iqr': f"{q1[0]:.2f}-{q1[2]:.2f}",
                f'cluster_{c1}_mean': float(np.mean(g1)),
                f'cluster_{c1}_sd': float(np.std(g1, ddof=1)),
                f'cluster_{c0}_summary': c0_desc,
                f'cluster_{c1}_summary': c1_desc,
            })

    df_cat = pd.DataFrame(cat_rows)
    df_cont = pd.DataFrame(cont_rows)

    # Unificar para aplicar FDR Benjamini-Hochberg global sobre todas las variables evaluadas
    combined_rows = []
    for _, r in df_cat.iterrows():
        combined_rows.append({
            'variable': r['variable'],
            'type': r['type'],
            'n_valid': r['n_valid'],
            'test': r['test'],
            'p_value': r['p_value'],
            'effect_size_label': f"V={r['cramers_v']:.3f}",
            'effect_size': r['cramers_v'],
            f'cluster_{c0}_summary': r[f'cluster_{c0}_summary'],
            f'cluster_{c1}_summary': r[f'cluster_{c1}_summary'],
        })
    for _, r in df_cont.iterrows():
        combined_rows.append({
            'variable': r['variable'],
            'type': r['type'],
            'n_valid': r['n_valid'],
            'test': r['test'],
            'p_value': r['p_value'],
            'effect_size_label': f"r_rb={r['effect_size_rank_biserial']:+.3f}",
            'effect_size': abs(r['effect_size_rank_biserial']),
            f'cluster_{c0}_summary': r[f'cluster_{c0}_summary'],
            f'cluster_{c1}_summary': r[f'cluster_{c1}_summary'],
        })

    df_all = pd.DataFrame(combined_rows)
    df_all['p_adj_fdr'] = benjamini_hochberg(df_all['p_value'].values)
    df_all = df_all.sort_values(by='p_value', ascending=True).reset_index(drop=True)

    fdr_map = dict(zip(df_all['variable'], df_all['p_adj_fdr']))
    if not df_cat.empty:
        df_cat['p_adj_fdr'] = df_cat['variable'].map(fdr_map)
        df_cat = df_cat.sort_values(by='p_value', ascending=True).reset_index(drop=True)
    if not df_cont.empty:
        df_cont['p_adj_fdr'] = df_cont['variable'].map(fdr_map)
        df_cont = df_cont.sort_values(by='p_value', ascending=True).reset_index(drop=True)

    return df_cat, df_cont, df_all, const_cols


def plot_categorical(df_merged, df_cat, clusters, output_path):
    n_vars = len(df_cat)
    if n_vars == 0:
        return
    ncols = 3
    nrows = int(np.ceil(n_vars / ncols))
    sns.set_theme(style='whitegrid', font_scale=0.95)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 5.2, nrows * 4.2))
    axes = np.atleast_1d(axes).flatten()

    c0, c1 = clusters[0], clusters[1]
    n0 = int((df_merged['Cluster'] == c0).sum())
    n1 = int((df_merged['Cluster'] == c1).sum())
    cluster_labels = {c0: f'Cluster {c0}\n(n={n0})', c1: f'Cluster {c1}\n(n={n1})'}

    for idx, (_, row) in enumerate(df_cat.iterrows()):
        ax = axes[idx]
        col = row['variable']
        valid = df_merged[['Cluster', col]].dropna()
        ct = pd.crosstab(valid['Cluster'], valid[col])
        pct = ct.div(ct.sum(axis=1), axis=0) * 100.0
        pct.index = [cluster_labels[c] for c in pct.index]

        colors = sns.color_palette('Set2', n_colors=len(pct.columns))
        pct.plot(kind='bar', stacked=True, ax=ax, color=colors, width=0.58, edgecolor='black', linewidth=0.5)

        # Anotar porcentajes dentro de barras >= 7%
        for container, cat_col in zip(ax.containers, pct.columns):
            for bar_idx, rect in enumerate(container):
                h = rect.get_height()
                if h >= 7.0:
                    raw_c = ct.iloc[bar_idx][cat_col]
                    ax.text(
                        rect.get_x() + rect.get_width() / 2.0,
                        rect.get_y() + h / 2.0,
                        f"{h:.1f}%\n(n={raw_c})",
                        ha='center',
                        va='center',
                        fontsize=8,
                        fontweight='bold',
                        color='#1a1a1a',
                    )

        p_txt = f"p={row['p_value']:.3g}" if row['p_value'] >= 1e-4 else f"p={row['p_value']:.2e}"
        q_txt = f"FDR={row['p_adj_fdr']:.3g}" if row['p_adj_fdr'] >= 1e-4 else f"FDR={row['p_adj_fdr']:.2e}"
        sig_mark = ' *' if row['p_adj_fdr'] < 0.05 else ''
        ax.set_title(f"{col}{sig_mark}\n({row['test']}: {p_txt}, {q_txt}, V={row['cramers_v']:.2f})", fontsize=10, fontweight='bold')
        ax.set_ylabel('Porcentaje (%)')
        ax.set_xlabel('')
        ax.set_ylim(0, 105)
        ax.tick_params(axis='x', rotation=0)
        ax.legend(title='', fontsize=7.8, bbox_to_anchor=(1.01, 1.0), loc='upper left', frameon=True)

    for j in range(n_vars, len(axes)):
        axes[j].axis('off')

    fig.suptitle(
        'Variables Categóricas por Cluster — custom_spearman_correlation_alpha0.9_beta0.1',
        fontsize=14,
        fontweight='bold',
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_continuous(df_merged, df_cont, clusters, output_path):
    n_vars = len(df_cont)
    if n_vars == 0:
        return
    ncols = 4
    nrows = int(np.ceil(n_vars / ncols))
    sns.set_theme(style='whitegrid', font_scale=0.9)
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4.4, nrows * 3.8))
    axes = np.atleast_1d(axes).flatten()

    c0, c1 = clusters[0], clusters[1]
    n0 = int((df_merged['Cluster'] == c0).sum())
    n1 = int((df_merged['Cluster'] == c1).sum())
    plot_df = df_merged.copy()
    plot_df['Cluster_lbl'] = plot_df['Cluster'].map({c0: f'C{c0} (n={n0})', c1: f'C{c1} (n={n1})'})
    order = [f'C{c0} (n={n0})', f'C{c1} (n={n1})']
    palette = {order[0]: '#4C72B0', order[1]: '#DD8452'}

    for idx, (_, row) in enumerate(df_cont.iterrows()):
        ax = axes[idx]
        col = row['variable']
        valid = plot_df[['Cluster_lbl', col]].dropna()

        sns.boxplot(
            data=valid,
            x='Cluster_lbl',
            y=col,
            hue='Cluster_lbl',
            order=order,
            palette=palette,
            width=0.5,
            showfliers=False,
            legend=False,
            ax=ax,
            boxprops={'alpha': 0.75},
        )
        sns.stripplot(
            data=valid,
            x='Cluster_lbl',
            y=col,
            order=order,
            color='#222222',
            size=2.4,
            alpha=0.35,
            jitter=0.18,
            ax=ax,
        )

        p_txt = f"p={row['p_value']:.3g}" if row['p_value'] >= 1e-4 else f"p={row['p_value']:.2e}"
        q_txt = f"FDR={row['p_adj_fdr']:.3g}" if row['p_adj_fdr'] >= 1e-4 else f"FDR={row['p_adj_fdr']:.2e}"
        sig_mark = ' *' if row['p_adj_fdr'] < 0.05 else ''
        ax.set_title(
            f"{col}{sig_mark}\n(MW: {p_txt}, {q_txt}, r={row['effect_size_rank_biserial']:+.2f})",
            fontsize=9.2,
            fontweight='bold',
        )
        ax.set_xlabel('')
        ax.set_ylabel('')

    for j in range(n_vars, len(axes)):
        axes[j].axis('off')

    fig.suptitle(
        'Variables Continuas y Confusores Técnicos por Cluster — custom_spearman_correlation_alpha0.9_beta0.1',
        fontsize=14,
        fontweight='bold',
        y=0.99,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.96])
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def plot_pvalue_summary(df_all, output_path):
    sns.set_theme(style='whitegrid', font_scale=0.95)
    plot_df = df_all.copy()
    plot_df['neg_log10_p'] = -np.log10(np.clip(plot_df['p_value'].values, 1e-300, 1.0))
    plot_df['neg_log10_fdr'] = -np.log10(np.clip(plot_df['p_adj_fdr'].values, 1e-300, 1.0))
    plot_df = plot_df.sort_values(by='neg_log10_p', ascending=True)

    fig, ax = plt.subplots(figsize=(10.5, max(6.0, len(plot_df) * 0.36)))
    colors = ['#D62728' if q < 0.05 else ('#FF7F0E' if p < 0.05 else '#4C72B0') for p, q in zip(plot_df['p_value'], plot_df['p_adj_fdr'])]

    ax.barh(plot_df['variable'], plot_df['neg_log10_p'], color=colors, edgecolor='black', linewidth=0.5, alpha=0.88)
    ax.axvline(-np.log10(0.05), color='#333333', linestyle='--', linewidth=1.2, label='p = 0.05')

    for idx, (_, r) in enumerate(plot_df.iterrows()):
        val = r['neg_log10_p']
        p_txt = f"p={r['p_value']:.3g}" if r['p_value'] >= 1e-4 else f"p={r['p_value']:.2e}"
        q_txt = f"FDR={r['p_adj_fdr']:.3g}" if r['p_adj_fdr'] >= 1e-4 else f"FDR={r['p_adj_fdr']:.2e}"
        ax.text(val + 0.04, idx, f"{p_txt} | {q_txt} | {r['effect_size_label']}", va='center', fontsize=8.2)

    ax.set_xlabel('-log10(p-valor)', fontweight='bold')
    ax.set_title(
        'Asociación de Variables Clínicas y Técnicas con los Clusters [163 vs 168]\n'
        '(Rojo: FDR < 0.05 | Naranja: p < 0.05 sin FDR | Azul: No significativo)',
        fontsize=11.5,
        fontweight='bold',
        pad=12,
    )
    xmax = max(plot_df['neg_log10_p'].max() * 1.48, 2.2)
    ax.set_xlim(0, xmax)
    ax.legend(loc='lower right')
    plt.tight_layout()
    plt.savefig(output_path, dpi=300, bbox_inches='tight')
    plt.close()


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(
        description='Pruebas estadísticas y gráficas para descartar confusores técnicos/demográficos y evaluar variables clínicas.'
    )
    parser.add_argument(
        '--config',
        default='custom_spearman_correlation_alpha0.9_beta0.1',
        help='Configuración del grid search a analizar.',
    )
    parser.add_argument(
        '--algorithm',
        default='AGGLOMERATIVE',
        help='Algoritmo de referencia para la partición consenso [163, 168] (ARI=1.0 entre 7 algoritmos).',
    )
    parser.add_argument(
        '--clinical-csv',
        default=os.path.join(base_dir, 'datos_clinicos_paper_v2.csv'),
        help='Ruta al CSV de datos clínicos.',
    )
    args = parser.parse_args()

    config_dir = os.path.join(base_dir, 'grid_search_results', args.config)
    out_dir = os.path.join(config_dir, 'clinical_analysis')
    os.makedirs(out_dir, exist_ok=True)

    df_merged, rank1_col, clusters = load_merged_data(config_dir, args.clinical_csv, args.algorithm)
    print(f"Configuración: {args.config} | Algoritmo: {args.algorithm} ({rank1_col})")
    print(f"Muestras analizadas: {len(df_merged)} | Conteos: {df_merged['Cluster'].value_counts().sort_index().to_dict()}")

    df_cat, df_cont, df_all, const_cols = run_statistical_tests(df_merged, clusters)

    print(f"\nVariables constantes omitidas de prueba estadística: {const_cols}")

    df_cat.to_csv(os.path.join(out_dir, 'categorical_tests_results.csv'), index=False)
    df_cont.to_csv(os.path.join(out_dir, 'continuous_tests_results.csv'), index=False)
    df_all.to_csv(os.path.join(out_dir, 'all_clinical_tests_summary.csv'), index=False)

    plot_categorical(df_merged, df_cat, clusters, os.path.join(out_dir, '01_categorical_distributions.png'))
    plot_continuous(df_merged, df_cont, clusters, os.path.join(out_dir, '02_continuous_distributions.png'))
    plot_pvalue_summary(df_all, os.path.join(out_dir, '03_pvalue_summary.png'))

    print("\n=== RESUMEN GLOBAL DE PRUEBAS (ORDENADO POR P-VALOR) ===")
    cols_show = ['variable', 'type', 'test', 'p_value', 'p_adj_fdr', 'effect_size_label']
    print(df_all[cols_show].to_string(index=False))

    print("\n=== DETALLE CATEGÓRICAS ===")
    print(df_cat[['variable', 'test', 'p_value', 'p_adj_fdr', 'cramers_v', f'cluster_{clusters[0]}_summary', f'cluster_{clusters[1]}_summary']].to_string(index=False))

    print("\n=== DETALLE CONTINUAS ===")
    print(df_cont[['variable', 'p_value', 'p_adj_fdr', 'effect_size_rank_biserial', f'cluster_{clusters[0]}_summary', f'cluster_{clusters[1]}_summary']].to_string(index=False))

    print(f"\nResultados y gráficas guardados en: {out_dir}")


if __name__ == '__main__':
    main()
