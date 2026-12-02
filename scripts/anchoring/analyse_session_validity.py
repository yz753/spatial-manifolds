"""Assess session-level population coherence against a circular-shift null."""

from spatial_manifolds.common.config import file_path as _configured_file


def block_1():
    """Load cached population labels and configure the session analysis."""
    global ALL_SESSIONS_DIR, ANCH_COLOR, BoundaryNorm, FIGPATH, ListedColormap, M_shift, NONANCH_COLOR, N_SHUFFLES, PCA, TA_CMAP, TA_NORM, _paths, c, circular_shift_null, glob, i, n_cells, n_trials, np, null_vals, os, pc1_explained_var, pca, pd, plt, re, rng, shifts

    from spatial_manifolds.common import paths as _paths
    import glob, os, re
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    from sklearn.decomposition import PCA

    plt.rcParams['font.family'] = 'Arial'

    ALL_SESSIONS_DIR = str(_paths.WORK_ROOT) + _configured_file('all_sessions_rasters')
    FIGPATH = str(_paths.WORK_ROOT) + '/'

    ANCH_COLOR, NONANCH_COLOR = '#9d5391', '#5f9ea0'
    from matplotlib.colors import ListedColormap, BoundaryNorm
    TA_CMAP = ListedColormap([NONANCH_COLOR, ANCH_COLOR])
    TA_NORM = BoundaryNorm([-0.5, 0.5, 1.5], TA_CMAP.N)

    N_SHUFFLES = 1000
    rng = np.random.default_rng(0)


    def pc1_explained_var(M):
        pca = PCA(n_components=1)
        pca.fit(M)
        return pca.explained_variance_ratio_[0]


    def circular_shift_null(M, n_shuffles, rng):
        """Null distribution for PC1 explained variance under 'no shared cross-cell
        timing'. Each cell's label sequence is circularly shifted by an
        independent random offset -- this exactly preserves that cell's own
        run-length/autocorrelation structure (a real anchored/non-anchored state
        persists for many trials; a circular shift keeps that intact) while
        destroying any TRIAL-BY-TRIAL ALIGNMENT between cells. A full random
        permutation of each cell's trials would also destroy each cell's own
        real temporal structure, which is not what's being tested here -- the
        question is specifically whether cells' switching happens to line up in
        time more than chance, not whether any single cell's switching pattern
        is unusual on its own."""
        n_cells, n_trials = M.shape
        null_vals = np.empty(n_shuffles)
        for i in range(n_shuffles):
            shifts = rng.integers(0, n_trials, size=n_cells)
            M_shift = np.array([np.roll(M[c], shifts[c]) for c in range(n_cells)])
            null_vals[i] = pc1_explained_var(M_shift)
        return null_vals


    print(f'{len(glob.glob(os.path.join(ALL_SESSIONS_DIR, _configured_file("cache_npz"))))} cached sessions, '
          f'{N_SHUFFLES} circular-shift shuffles per session')


def block_3():
    """Test session PC1 variance against a circular-shift null."""
    global BONFERRONI_ALPHA, M, _paths, cache_path, d, day, fname, label_matrix, m, mouse, n_cells, n_trials, norm, null_vals, p, real_pc1, rows, t0, time, validity_df, z
    """
    For every session, test whether its real PC1 explained variance exceeds
    what a circular-shift null (same per-cell switching statistics, no
    cross-cell timing) would produce by chance. This directly separates
    sessions where "the population as a whole shares an anchoring state" is a
    statistically supported description from sessions where the observed PC1
    value is exactly what you'd expect from each cell switching independently.
    """

    from spatial_manifolds.common import paths as _paths
    import time
    t0 = time.time()
    rows = []
    for cache_path in sorted(glob.glob(os.path.join(ALL_SESSIONS_DIR, _configured_file('cache_npz')))):
        fname = os.path.basename(cache_path)
        m = re.match(_configured_file('m_d_d_d_cache_npz'), fname)
        mouse, day = int(m.group(1)), int(m.group(2))
        d = np.load(cache_path, allow_pickle=True)
        label_matrix = d['label_matrix']
        M = np.nan_to_num(label_matrix, nan=0.0)
        n_cells, n_trials = M.shape

        real_pc1 = pc1_explained_var(M)
        null_vals = circular_shift_null(M, N_SHUFFLES, rng)
        z = (real_pc1 - null_vals.mean()) / null_vals.std()
        p = max((null_vals >= real_pc1).mean(), 1.0 / (N_SHUFFLES + 1))   # floor at shuffle resolution, not literal 0

        rows.append(dict(mouse=mouse, day=day, n_cells=n_cells, n_trials=n_trials,
                          pc1_var=real_pc1, null_mean=null_vals.mean(), null_std=null_vals.std(),
                          null_95=np.percentile(null_vals, 95), z=z, p=p,
                          excess_over_null95=real_pc1 - np.percentile(null_vals, 95)))

    validity_df = pd.DataFrame(rows)

    # The empirical p-value above is exact but floored at 1/(N_SHUFFLES+1) ~ 0.001 --
    # with 1000 shuffles it simply can't resolve anything smaller, which would make
    # the Bonferroni comparison below look like a measurement-resolution artifact
    # for any session whose true p is far below that floor (several sessions here
    # have z in the hundreds, i.e. real PC1 is hundreds of null-standard-deviations
    # above the null mean -- not a borderline case). A parametric normal-
    # approximation p-value from the z-score has no such floor and is used for the
    # Bonferroni comparison; the empirical p (exact but floor-limited) is kept for
    # the uncorrected comparison, where the floor rarely binds.
    from scipy.stats import norm
    validity_df['p_parametric'] = norm.sf(validity_df['z'])

    BONFERRONI_ALPHA = 0.05 / len(validity_df)
    validity_df['valid_p05'] = validity_df['p'] < 0.05
    validity_df['valid_bonferroni'] = validity_df['p_parametric'] < BONFERRONI_ALPHA

    print(f'done in {time.time()-t0:.0f}s for {len(validity_df)} sessions')
    print(f'sessions with p<0.05 (uncorrected, empirical): {validity_df.valid_p05.sum()}/{len(validity_df)}')
    print(f'sessions with p<{BONFERRONI_ALPHA:.4f} (Bonferroni-corrected for {len(validity_df)} sessions, '
          f'parametric from z to avoid the empirical floor): '
          f'{validity_df.valid_bonferroni.sum()}/{len(validity_df)}')
    print()
    print('sessions that do NOT clear even the uncorrected p<0.05 bar (candidates to exclude from '
          'population-level subsetting):')
    print(validity_df[~validity_df.valid_p05].sort_values('p', ascending=False)[
        ['mouse', 'day', 'n_cells', 'n_trials', 'pc1_var', 'null_95', 'z', 'p']].to_string(index=False))


def block_4():
    """Plot observed PC1 variance against the null threshold."""
    global Line2D, _paths, ax, colors, fig, handles, lims
    """Real PC1 explained variance vs. each session's own null 95th-percentile
    threshold -- points above the diagonal exceed what chance cross-cell
    alignment would produce given that session's own cell count/switching
    statistics; points on or below it don't."""

    from spatial_manifolds.common import paths as _paths
    fig, ax = plt.subplots(figsize=(4.8, 4.5))
    colors = np.where(validity_df['valid_bonferroni'], ANCH_COLOR,
                       np.where(validity_df['valid_p05'], '#c9a0d1', NONANCH_COLOR))
    ax.scatter(validity_df['null_95'], validity_df['pc1_var'], c=colors, s=25, alpha=0.85, edgecolor='none')
    lims = [0, max(validity_df['pc1_var'].max(), validity_df['null_95'].max()) * 1.05]
    ax.plot(lims, lims, color='grey', linestyle='--', linewidth=1, label='real = null 95th pct.')
    ax.set_xlim(lims); ax.set_ylim(lims)
    ax.set_xlabel("session's own null 95th percentile\n(circular-shift chance level)")
    ax.set_ylabel('real PC1 explained variance')
    ax.set_title('Population-wide structure: real vs. chance level, per session', fontsize=9)
    from matplotlib.lines import Line2D
    handles = [Line2D([0], [0], marker='o', color='w', markerfacecolor=ANCH_COLOR, markersize=7, label='Bonferroni-significant'),
               Line2D([0], [0], marker='o', color='w', markerfacecolor='#c9a0d1', markersize=7, label='p<0.05 uncorrected only'),
               Line2D([0], [0], marker='o', color='w', markerfacecolor=NONANCH_COLOR, markersize=7, label='not significant')]
    ax.legend(handles=handles, fontsize=7, loc='upper left', frameon=False)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGPATH, _configured_file("session_validity_real_vs_null95_pdf")), dpi=200, bbox_inches='tight')
    plt.show()


def block_5():
    """Plot label rasters for high- and low-significance sessions."""
    global _paths, ax, axes, best_row, cache_path, d, fig, label_matrix, order, pc1_corrs, row, worst_row
    """
    Do the sessions this test calls 'well described by a population-wide
    state' actually look that way by eye, and do the 'noisy' sessions actually
    look noisy? PC1-sorted rasters for the highest-z and lowest-z sessions,
    side by side, using each session's already-cached label matrix and PC1
    correlations from the saved population analysis -- no recomputation.
    """

    from spatial_manifolds.common import paths as _paths
    best_row = validity_df.loc[validity_df['z'].idxmax()]
    worst_row = validity_df.loc[validity_df['z'].idxmin()]

    fig, axes = plt.subplots(1, 2, figsize=(9, 4.5))
    for ax, row in zip(axes, [best_row, worst_row]):
        cache_path = os.path.join(ALL_SESSIONS_DIR, _configured_file('m_int_row_mouse_d_int_row_day_cache_npz', int_row_mouse=int(row.mouse), int_row_day=int(row.day)))
        d = np.load(cache_path, allow_pickle=True)
        label_matrix = d['label_matrix']
        pc1_corrs = d['pc1_corrs']
        order = np.argsort(-pc1_corrs)
        ax.imshow(label_matrix[order], aspect='auto', cmap=TA_CMAP, norm=TA_NORM, interpolation='nearest')
        ax.set_xlabel('trial number')
        ax.set_ylabel(f'cell (n={label_matrix.shape[0]}, sorted by corr. to PC1)')
        ax.set_title(f'M{int(row.mouse)}D{int(row.day)}: PC1={row.pc1_var:.0%} '
                     f'(null 95th={row.null_95:.0%}), z={row.z:.1f}, p={row.p:.4f}', fontsize=8)
    fig.suptitle('Highest-z (left, "population-structured") vs. lowest-z (right, "noisy") session', fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGPATH, _configured_file("session_validity_best_vs_worst_example_pdf")), dpi=200, bbox_inches='tight')
    plt.show()


def block_7():
    """Check whether significance tracks cell or trial counts."""
    global _paths, ax, axes, col, fig, mannwhitneyu, nonsig, p_cells, p_mw, p_trials, r_cells, r_trials, sig, spearmanr, u, xlabel
    """
    Confound check: is 'significant' just tracking session size (more cells /
    more trials trivially giving more statistical power), rather than something
    biologically meaningful? If so, subsetting on this criterion would just be
    subsetting on session size, not on actual data quality/engagement.
    """

    from spatial_manifolds.common import paths as _paths
    from scipy.stats import spearmanr, mannwhitneyu

    r_cells, p_cells = spearmanr(validity_df['n_cells'], validity_df['z'])
    r_trials, p_trials = spearmanr(validity_df['n_trials'], validity_df['z'])
    print(f'corr(n_cells, z) = {r_cells:.2f} (p={p_cells:.3f})')
    print(f'corr(n_trials, z) = {r_trials:.2f} (p={p_trials:.3f})')

    sig = validity_df[validity_df['valid_p05']]
    nonsig = validity_df[~validity_df['valid_p05']]
    if len(nonsig) > 0:
        u, p_mw = mannwhitneyu(sig['n_cells'], nonsig['n_cells'], alternative='two-sided')
        print(f'\nsignificant sessions: median n_cells={sig.n_cells.median():.0f}, '
              f'n_trials={sig.n_trials.median():.0f}')
        print(f'non-significant sessions: median n_cells={nonsig.n_cells.median():.0f}, '
              f'n_trials={nonsig.n_trials.median():.0f}')
        print(f'Mann-Whitney n_cells (significant vs not): p={p_mw:.3f}')

    fig, axes = plt.subplots(1, 2, figsize=(8, 3.2))
    for ax, col, xlabel in zip(axes, ['n_cells', 'n_trials'], ['n cells', 'n trials']):
        ax.scatter(validity_df[col], validity_df['z'], s=15,
                   color=np.where(validity_df['valid_p05'], ANCH_COLOR, NONANCH_COLOR), alpha=0.7)
        ax.axhline(0, color='grey', linewidth=0.7, linestyle='--')
        ax.set_xlabel(xlabel)
        ax.set_ylabel('z-score (log scale)')
        ax.set_yscale('symlog')
        ax.spines[['top', 'right']].set_visible(False)
    fig.suptitle('Does session size explain population-structure significance?', fontsize=9)
    plt.tight_layout()
    plt.savefig(os.path.join(FIGPATH, _configured_file("session_validity_size_confound_pdf")), dpi=200, bbox_inches='tight')
    plt.show()


def block_8():
    """Save the session-validity summary table."""
    global _paths, out_csv
    """
    Actionable output: a per-session validity table downstream analyses can load to
    subset to sessions where a population-wide anchoring state is statistically
    supported, rather than picking an arbitrary PC1-explained-variance cutoff.
    """

    from spatial_manifolds.common import paths as _paths
    out_csv = os.path.join(ALL_SESSIONS_DIR, _configured_file('session_validity_summary_csv'))
    validity_df.sort_values(['mouse', 'day']).to_csv(out_csv, index=False)
    print(f'Saved -> {out_csv}')
    print(f'\ncolumns: {list(validity_df.columns)}')
    print(f'\nRecommended default subset: valid_p05 == True '
          f'({validity_df.valid_p05.sum()}/{len(validity_df)} sessions) -- standard significance test.')
    print(f'Conservative subset: valid_bonferroni == True '
          f'({validity_df.valid_bonferroni.sum()}/{len(validity_df)} sessions) -- corrected for testing '
          f'all {len(validity_df)} sessions at once, use when false positives are costlier than false negatives.')


def main():
    block_1()
    block_3()
    block_4()
    block_5()
    block_7()
    block_8()

if __name__ == "__main__":
    main()
