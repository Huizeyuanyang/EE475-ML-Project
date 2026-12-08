"""Experiment C: dimensionality reduction and clustering.          Owner: C

Questions
    1. How many dimensions do the features really need? (PCA, 8.3)
    2. Do queries cluster by song without labels? (K-means, 8.5)
    Every hyperparameter (n_components) is picked with K-fold CV (11.10) on the
    training years, grouped by singer. The val/test year is scored once.

Design
    Two inputs (experiment plan v2, Sec. 5.2 C):
        contour  R2: the imputed, key-normalized, standardized contour (250-d)
        hand     R4: HandDesignedFeatures (statistics + polynomial + both histograms)
    Classifier: B's SoftmaxRegression (nearest centroid until it is ready; the
    `classifier` column says which one ran).
    part1_pca:     explained-variance curve; 5-fold grouped CV top-1 (mean +- std) and
                   target top-1 vs n_components; `chosen` marks the smallest n within one
                   fold-SD of the best CV top-1 (one-standard-error rule)
    part2_kmeans:  K-means with k = 48 on the training years: cluster purity vs song labels,
                   next to the purity of a random clustering with the same cluster sizes;
                   plus K-means distances (48-d) as features -> classifier
    pca_2d plot:   training queries projected on the first two principal components,
                   coloured by song for the 8 songs with the most training queries

Output
    results/exp_dimred_part1_pca_{val,test}.csv
    results/exp_dimred_part2_kmeans_{val,test}.csv
    results/exp_dimred_explained_variance_{val,test}.csv
    results/figures/dimred_explained_variance_*.png, dimred_pca_top1_*.png, dimred_pca_2d_*.png

Run
    python -m experiments.exp_dimred [--final]
"""
import numpy as np

from qbsh.evaluation import cross_validate, evaluate, save_results
from qbsh.pipeline import Pipeline
from qbsh.reduction import PCA, KMeans, cluster_purity, random_purity

from .common import load_split, parse_args, results_name, run_or_skip
from .part_c_utils import (contour_steps, default_classifier, fit_transform_steps, hand_steps,
                           plt, save_fig)

N_COMPONENTS = (2, 5, 10, 20, 50, 100)
CV_FOLDS = 5
REPRESENTATIONS = {"contour": contour_steps, "hand": hand_steps}
rows_ev: list[dict] = []          # explained-variance curve rows, filled by part1_pca


def part1_pca(train, target, final):
    clf_name, make_clf = default_classifier()
    rows, curves = [], []
    for rep, make_steps in REPRESENTATIONS.items():
        Z_train, = fit_transform_steps(make_steps(), train.pitch, train.song_id)
        full = PCA().fit(Z_train)
        ratio = full.explained_variance_ratio_
        cum = np.cumsum(ratio)
        curves.append((rep, cum))
        for i, (r, c) in enumerate(zip(ratio, cum), start=1):
            rows_ev.append({"features": rep, "component": i, "ratio": float(r), "cumulative": float(c)})
        need = {p: int(np.searchsorted(cum, p) + 1) for p in (0.80, 0.90, 0.95, 0.99)}
        print(f"  {rep}: {Z_train.shape[1]}-d; components for 80/90/95/99% variance = "
              f"{need[0.80]}/{need[0.90]}/{need[0.95]}/{need[0.99]}")

        settings = [n for n in N_COMPONENTS if n < Z_train.shape[1]] + [None]   # None = no PCA
        rep_rows = []
        for n in settings:
            label = "none" if n is None else n

            def run(n=n, label=label):
                make_model = (lambda: Pipeline(make_steps(), make_clf())) if n is None else \
                             (lambda: Pipeline(make_steps() + [PCA(n)], make_clf()))
                cv = cross_validate(make_model, train.pitch, train.song_id,
                                    k=CV_FOLDS, groups=train.singer_id)
                return {"features": rep, "classifier": clf_name, "n_components": label,
                        "variance_kept": float(cum[n - 1]) if n else 1.0,
                        "cv_top1": cv["top1"], "cv_top1_std": cv["top1_std"], "cv_mrr": cv["mrr"],
                        **evaluate(make_model(), train.pitch, train.song_id, target.pitch, target.song_id)}
            rep_rows += run_or_skip(f"{rep} pca n={label}", run)
        if rep_rows:
            # One-standard-error rule: the smallest n whose CV top-1 is within one fold-SD of the best.
            best = max(rep_rows, key=lambda r: r["cv_top1"])
            ok = [r for r in rep_rows if r["cv_top1"] >= best["cv_top1"] - best["cv_top1_std"]]
            chosen = min(ok, key=lambda r: Z_train.shape[1] if r["n_components"] == "none" else r["n_components"])
            for r in rep_rows:
                r["chosen"] = r is chosen
            print(f"  {rep}: best CV top-1 at n = {best['n_components']}; "
                  f"one-SE rule picks n_components = {chosen['n_components']}")
        rows += rep_rows
    plot_pca(rows, curves, clf_name, final)
    return rows


def plot_pca(rows, curves, clf_name, final):
    p = plt()
    fig, ax = p.subplots(figsize=(5.5, 3.6))
    for rep, cum in curves:
        ax.plot(np.arange(1, len(cum) + 1), cum, label=rep)
    for level in (0.9, 0.95):
        ax.axhline(level, color="0.7", lw=0.8, ls="--")
    ax.set(xscale="log", xlabel="number of principal components", ylabel="cumulative explained variance",
           ylim=(0, 1.01), title="PCA on the training years")
    ax.legend()
    save_fig(fig, "dimred_explained_variance", final)

    if not rows:
        return
    fig, ax = p.subplots(figsize=(5.5, 3.6))
    for rep in REPRESENTATIONS:
        rr = [r for r in rows if r["features"] == rep and r["n_components"] != "none"]
        if not rr:
            continue
        n = [r["n_components"] for r in rr]
        line = ax.errorbar(n, [r["cv_top1"] for r in rr], yerr=[r["cv_top1_std"] for r in rr],
                           marker="o", capsize=3, label=f"{rep}: 5-fold CV (train years)")
        ax.plot(n, [r["top1"] for r in rr], marker="s", ls=":", color=line[0].get_color(),
                label=f"{rep}: {'test' if final else 'validation'} year")
        nopca = [r for r in rows if r["features"] == rep and r["n_components"] == "none"]
        if nopca:
            ax.axhline(nopca[0]["cv_top1"], color=line[0].get_color(), lw=0.8, ls="--")
    ax.set(xscale="log", xlabel="number of principal components", ylabel="top-1 accuracy",
           title=f"Top-1 vs PCA components ({clf_name}; dashed = no PCA)")
    ax.legend(fontsize=7)
    save_fig(fig, "dimred_pca_top1", final)


def plot_pca_2d(train, final, n_songs=8):
    Z_train, = fit_transform_steps(contour_steps(), train.pitch, train.song_id)
    P = PCA(2).fit(Z_train).transform(Z_train)
    songs, counts = np.unique(train.song_id, return_counts=True)
    top = songs[np.argsort(-counts)[:n_songs]]
    p = plt()
    fig, ax = p.subplots(figsize=(5.5, 4.2))
    other = ~np.isin(train.song_id, top)
    ax.scatter(P[other, 0], P[other, 1], s=4, c="0.85", label="other songs")
    for s in top:
        m = train.song_id == s
        ax.scatter(P[m, 0], P[m, 1], s=7, label=f"song {s + 1}")
    ax.set(xlabel="PC 1", ylabel="PC 2", title="Training queries, key-normalized contour (R2)")
    ax.legend(fontsize=6, markerscale=2, ncol=2)
    save_fig(fig, "dimred_pca_2d", final)


def part2_kmeans(train, target, final):
    clf_name, make_clf = default_classifier()
    rows = []
    for rep, make_steps in REPRESENTATIONS.items():
        def run(rep=rep, make_steps=make_steps):
            Z_train, Z_target = fit_transform_steps(make_steps(), train.pitch, train.song_id, target.pitch)
            km = KMeans(n_clusters=48).fit(Z_train)
            sizes = np.bincount(km.labels_, minlength=48)
            # Purity of the target year: assign its queries to the clusters learned on train.
            row = {"features": rep, "k": 48,
                   "purity_train": cluster_purity(km.labels_, train.song_id),
                   "purity_random": random_purity(sizes, train.song_id),
                   "purity_target": cluster_purity(km.predict(Z_target), target.song_id),
                   "inertia": float(km.inertia_), "iterations": int(km.n_iter_),
                   "smallest_cluster": int(sizes.min()), "largest_cluster": int(sizes.max())}
            # Optional (plan v2): distances to the 48 centroids as features -> classifier.
            dist_model = _DistanceFeatures(km)
            report = evaluate(make_clf(), dist_model.transform(Z_train), train.song_id,
                              dist_model.transform(Z_target), target.song_id)
            row.update({"distance_features_classifier": clf_name,
                        **{f"distance_features_{k}": v for k, v in report.items()}})
            return row
        rows += run_or_skip(f"kmeans {rep}", run)
    return rows


class _DistanceFeatures:
    """K-means distances, standardized with the training statistics."""

    def __init__(self, km):
        self.km = km
        self.mean_ = self.std_ = None

    def transform(self, Z):
        D = self.km.transform(Z)
        if self.mean_ is None:                       # first call = training rows
            self.mean_, self.std_ = D.mean(0), np.where(D.std(0) > 0, D.std(0), 1.0)
        return (D - self.mean_) / self.std_


def main():
    args = parse_args(__doc__)
    train, target = load_split(args.final)
    for part in (part1_pca, part2_kmeans):
        print(part.__name__)
        rows = part(train, target, args.final)
        if rows:
            print(save_results(rows, results_name(f"exp_dimred_{part.__name__}", args.final)))
    if rows_ev:
        print(save_results(rows_ev, results_name("exp_dimred_explained_variance", args.final)))
    plot_pca_2d(train, args.final)


if __name__ == "__main__":
    main()
