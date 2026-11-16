"""Task 3 ablation driver: A / B / C1 / C2 / C3 on the Task 2 split.

    python -m src.ablation --task2-root <path to a checkout of branch javier-headline-modelling>

Writes everything under task3_review/outputs/. No Git operations, no changes outside task3_review/.
"""
from __future__ import annotations

import argparse
import contextlib
import importlib
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from . import evaluation as ev
from . import early_fusion as ef
from .finbert_embeddings import embed_headlines
from .lda_topics import representative_headlines, top_words, validation_perplexity
from .lda_topics import fit_lda

HERE = Path(__file__).resolve().parents[1]  # task3_review/
SEED = 42
VARIANTS_MAIN = ["A", "B", "C1", "C2", "C3"]


# ------------------------------------------------------------------ Task 2 loader
def load_task2(root: Path):
    """Import Task 2's `src.modeling.*` without clashing with this package's own `src` name."""
    root = str(Path(root).resolve())
    own = {k: v for k, v in sys.modules.items() if k == "src" or k.startswith("src.")}
    for k in own:
        del sys.modules[k]
    sys.path.insert(0, root)
    try:
        dataset = importlib.import_module("src.modeling.dataset")
        train = importlib.import_module("src.modeling.train")
    finally:
        sys.path.remove(root)
        for k in [k for k in sys.modules if k == "src" or k.startswith("src.")]:
            del sys.modules[k]
        sys.modules.update(own)
    return dataset, train


@contextlib.contextmanager
def cwd(path):
    old = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(old)


# ------------------------------------------------------------------ split verification
def verify_splits(table, splits, task2_root: Path, out_split_dir: Path) -> dict:
    out_split_dir.mkdir(parents=True, exist_ok=True)
    summary = json.loads((task2_root / "data/splits/split_summary.json").read_text())
    report = {}
    for name, key in [("train", "train_idx"), ("validation", "val_idx"), ("test", "test_idx")]:
        f = task2_root / "data/splits" / f"{name}.csv"
        committed = pd.read_csv(f, parse_dates=["date"])
        mine = table.iloc[splits[key]]
        assert len(committed) == len(mine) == summary["splits"][name]["rows"], f"{name}: row count mismatch"
        assert (committed["date"].to_numpy() == mine["date"].to_numpy()).all(), f"{name}: dates differ"
        assert (committed["y"].to_numpy() == mine["y"].to_numpy()).all(), f"{name}: target differs"
        assert committed["date"].is_unique, f"{name}: duplicate dates"
        assert str(committed["date"].min().date()) == summary["splits"][name]["start_date"]
        assert str(committed["date"].max().date()) == summary["splits"][name]["end_date"]
        shutil.copyfile(f, out_split_dir / f.name)
        report[name] = {"rows": len(committed), "start": str(committed.date.min().date()),
                        "end": str(committed.date.max().date()), "share_y1": float(committed.y.mean()),
                        "tie_days_labelled_0": int((committed.next_return_pct == 0).sum())}
    tr, va, te = (set(pd.read_csv(out_split_dir / f"{n}.csv").date) for n in ("train", "validation", "test"))
    assert not (tr & va) and not (va & te) and not (tr & te), "date appears in more than one split"
    assert max(tr) < min(va) and max(va) < min(te)
    report["no_overlap"] = True
    report["purged_dates"] = summary["purged_boundary_dates"]
    return report


# ------------------------------------------------------------------ helpers
def _assemble(table, price_cols, block, cols):
    parts = [table[price_cols].reset_index(drop=True)]
    extra = [c for c in cols if c not in price_cols]
    parts.append(block[extra].reset_index(drop=True))
    return pd.concat(parts, axis=1)[cols]


def run(task2_root: Path, out_dir: Path, *, batch_size: int = 16, device: str | None = None,
        n_topics: int = 6, n_pca: int = 16, log=print) -> dict:
    task2_root = Path(task2_root).resolve()
    out_dir = Path(out_dir)
    for sub in ("metrics", "figures", "examples"):
        (out_dir / sub).mkdir(parents=True, exist_ok=True)
    dataset, t2train = load_task2(task2_root)

    # ---- Task 2 table, split, headlines -------------------------------------------------
    with cwd(task2_root):
        table, splits, config = dataset.build_modeling_table(task2_root / "config/task2.yaml")
        arts = pd.read_csv("data/interim/features/cnbc_headline_features.csv", parse_dates=["effective_trade_date"])
        cal_df = pd.read_csv("data/processed/cnbc_jisdor_daily.csv", parse_dates=["date"])
        t2_ref_pred = pd.read_csv("data/processed/task2_test_predictions.csv", parse_dates=["date"])
        t2_results = json.loads(Path("reports/task2_results.json").read_text())
    split_report = verify_splits(table, splits, task2_root, HERE / "data/splits")
    log("split verification OK:", json.dumps({k: v for k, v in split_report.items() if k in ("train", "validation", "test")}))

    y = table["y"].to_numpy()
    assert (y == (table["next_return_pct"] > 0).astype(int).to_numpy()).all(), "target != sign(next return)"
    tr, va, te = splits["train_idx"], splits["val_idx"], splits["test_idx"]
    trva = np.concatenate([tr, va])
    tune_end = table["date"].iloc[tr].max()
    final_end = table["date"].iloc[trva].max()
    assert tune_end < table["date"].iloc[va].min() and final_end < table["date"].iloc[te].min()
    price_cols = dataset.price_feature_columns(config)
    calendar = pd.DatetimeIndex(cal_df["date"])

    arts = arts.sort_values(["effective_trade_date", "article_id"]).reset_index(drop=True)
    texts = arts["normalized_title"].fillna("").astype(str)
    log(f"{len(arts)} headlines; embedding with FinBERT (cached after first run)")
    emb, emb_meta = embed_headlines(texts.tolist(), HERE / "cache/finbert_headlines", batch_size=batch_size, device=device)
    log("embedding meta:", json.dumps(emb_meta))
    (out_dir / "metrics/finbert_meta.json").write_text(json.dumps(emb_meta, indent=2))

    common = dict(dates=table["date"], news_count=table["news_count"], calendar=calendar,
                  hl_dates=arts["effective_trade_date"], hl_texts=texts, emb=emb, n_pca=n_pca)
    cache = {}

    def block(fit_end, K=n_topics, window=1):
        key = (str(fit_end.date()), K, window)
        if key not in cache:
            cache[key] = ef.build_text_block(fit_end_date=fit_end, n_topics=K, window=window, **common)
        return cache[key]

    # ---- B (Task 2 M4 features, svd_k fixed to Task 2's selected value) ------------------
    svd_k = int(t2_results["best_configs"]["M4"]["svd_k"])
    with cwd(task2_root):
        B_tune_tbl, _, _ = t2train.attach_tfidf_svd(table, arts, tune_end, config, svd_k)
        B_final_tbl, _, _ = t2train.attach_tfidf_svd(table, arts, final_end, config, svd_k)
    B_cols = t2train.model_feature_columns("M4", config, svd_k)

    def features(variant, fit_end, window=1, K=n_topics):
        if variant == "A":
            return table[price_cols].reset_index(drop=True)
        if variant == "B":
            src = B_tune_tbl if fit_end == tune_end else B_final_tbl
            return src[B_cols].reset_index(drop=True)
        blk, _ = block(fit_end, K, window)
        return _assemble(table, price_cols, blk, ef.variant_columns(variant, price_cols, K, n_pca))

    # ---- run all variants ------------------------------------------------------------------
    def run_variant(name, variant, window=1, K=n_topics):
        Xt, Xf = features(variant, tune_end, window, K), features(variant, final_end, window, K)
        best, recs = ef.tune_C(Xt, y, tr, va)
        _, vpred, vproba = ef.fit_predict(Xt, y, tr, va, best["C"])
        pipe, tpred, tproba = ef.fit_predict(Xf, y, trva, te, best["C"])
        return {"name": name, "variant": variant, "window": window, "K": K, "best": best, "grid": recs,
                "val_pred": vpred, "val_proba": vproba, "test_pred": tpred, "test_proba": tproba,
                "pipe": pipe, "cols": list(Xf.columns), "n_features": Xf.shape[1]}

    R = {}
    for v in VARIANTS_MAIN:
        R[v] = run_variant(v, v)
        log(f"{v}: C={R[v]['best']['C']} val_acc={R[v]['best']['val_accuracy']:.3f} "
            f"test_acc={np.mean(R[v]['test_pred'] == y[te]):.3f} n_features={R[v]['n_features']}")
    # sensitivity: trailing 3-day mean (reported, not used for selection)
    for v in ("C1", "C2", "C3"):
        R[f"{v}_w3"] = run_variant(f"{v}_w3", v, window=3)
    # sensitivity: topic count, VALIDATION ONLY
    topic_sens = []
    for K in (4, 6, 8):
        Xt = features("C1", tune_end, 1, K)
        best, _ = ef.tune_C(Xt, y, tr, va)
        vec, lda = fit_lda(texts, (arts["effective_trade_date"] <= tune_end).to_numpy(), K, seed=SEED)
        val_mask = ((arts["effective_trade_date"] >= table["date"].iloc[va].min()) &
                    (arts["effective_trade_date"] <= table["date"].iloc[va].max())).to_numpy()
        topic_sens.append({"n_topics": K, "val_accuracy_C1": best["val_accuracy"], "val_macro_f1_C1": best["val_macro_f1"],
                           "best_C": best["C"], "val_perplexity": validation_perplexity(vec, lda, texts, val_mask)})
    log("topic-count sensitivity (validation only):", topic_sens)

    # ---- Task 2 reproduction check ---------------------------------------------------------
    repro = {}
    with cwd(task2_root):
        for t2id, mine in (("B2", "A"), ("M4", "B")):
            out = t2train.refit_and_predict_test(t2id, table, arts, splits, config, t2_results["best_configs"][t2id])
            ref = t2_ref_pred[f"{t2id}_pred"].to_numpy()
            repro[t2id] = {"predictions_identical_to_committed_task2": bool((out["test_pred"] == ref).all()),
                           "test_accuracy_recomputed": float(np.mean(out["test_pred"] == y[te])),
                           "n_disagreements": int((out["test_pred"] != ref).sum())}
    log("Task 2 reproduction:", repro)
    assert (t2_ref_pred["date"].to_numpy() == table["date"].iloc[te].to_numpy()).all()
    assert (t2_ref_pred["y_true"].to_numpy() == y[te]).all()

    # ---- metrics ---------------------------------------------------------------------------
    y_te, y_va = y[te], y[va]
    test_metrics = {k: ev.classification_metrics(y_te, r["test_pred"]) for k, r in R.items()}
    val_metrics = {k: ev.classification_metrics(y_va, r["val_pred"]) for k, r in R.items()}
    task2_ref = {m: ev.classification_metrics(y_te, t2_ref_pred[f"{m}_pred"].to_numpy()) for m in ("B0", "B1", "B2", "M3", "M4")}
    preds_main = {k: R[k]["test_pred"] for k in VARIANTS_MAIN}
    comparisons = ev.compare_to_references(y_te, preds_main)
    comparisons_sens = ev.compare_to_references(y_te, {**{k: R[k]["test_pred"] for k in ("A", "B")},
                                                       **{k: R[k]["test_pred"] for k in R if k.endswith("_w3")}})
    pd.DataFrame(comparisons).to_csv(out_dir / "metrics/paired_comparisons.csv", index=False)
    pd.DataFrame(comparisons_sens).to_csv(out_dir / "metrics/paired_comparisons_window3_sensitivity.csv", index=False)

    rows = []
    for k in R:
        m, vm = test_metrics[k], val_metrics[k]
        rows.append({"model": k, "n_features": R[k]["n_features"], "C": R[k]["best"]["C"], "val_acc": vm["accuracy"],
                     "val_macro_f1": vm["macro_f1"], **{f"test_{q}": m[q] for q in
                     ("accuracy", "macro_f1", "precision_up", "recall_up", "balanced_accuracy", "mcc")},
                     "test_confusion[[TN,FP],[FN,TP]]": json.dumps(m["confusion_matrix"])})
    mat = pd.DataFrame(rows)
    mat.to_csv(out_dir / "metrics/ablation_matrix.csv", index=False)

    # ---- predictions file ----------------------------------------------------------------------
    pred_df = pd.DataFrame({"date": table["date"].iloc[te].to_numpy(), "y_true": y_te})
    for k, r in R.items():
        pred_df[f"{k}_pred"], pred_df[f"{k}_proba"] = r["test_pred"], r["test_proba"]
    pred_df.to_csv(out_dir / "metrics/task3_test_predictions.csv", index=False)

    # ---- interpretation (final fit = train+val; nothing from test used in any fit) -------------
    blk, art = block(final_end)
    lda_final, vec_final = art["lda"], art["vec"]
    words = top_words(vec_final, lda_final, 10)
    fit_mask = art["fit_mask"]
    probs_final = art["headline_probs"]
    rep = representative_headlines(np.where(fit_mask[:, None], probs_final, -1), texts, arts["effective_trade_date"], 3)
    prevalence_share = probs_final[fit_mask].mean(axis=0)
    topics_out = {str(k): {"top_words": words[k], "representative_headlines": rep[k],
                           "mean_prob_fit_window": float(prevalence_share[k]),
                           "post_hoc_label": None} for k in words}
    (out_dir / "metrics/lda_topics.json").write_text(json.dumps(topics_out, indent=2, ensure_ascii=False))
    ev.plot_topic_prevalence(art["daily_lda"], out_dir / "figures/lda_topic_prevalence.png")

    # embedding visualisation (descriptive; 2-D PCA fitted on TRAIN-period headlines)
    from sklearn.decomposition import PCA
    abs_ret = cal_df.set_index("date")["return_pct"].abs()
    thr = float(table.iloc[tr]["return_pct"].abs().quantile(0.75))   # threshold from training rows only
    day_move = arts["effective_trade_date"].map(abs_ret)
    train_h = (arts["effective_trade_date"] <= tune_end).to_numpy()
    test_h = (arts["effective_trade_date"] >= table["date"].iloc[te].min()).to_numpy()
    p2 = PCA(2, random_state=SEED).fit(emb[train_h])
    e2 = p2.transform(emb)
    label = np.where(train_h, "train-period headlines", np.where(test_h, "test-period headlines", "other"))
    keep = (label != "other") & day_move.notna().to_numpy()
    ev.plot_embedding_pca(e2[keep], (day_move[keep] >= thr).astype(int).to_numpy(), label[keep],
                          out_dir / "figures/finbert_embedding_pca.png", thr)
    viz = {"high_vol_threshold_abs_return_pct_train_q3": thr, "pca2_explained_variance": p2.explained_variance_ratio_.tolist()}

    # coefficients
    coef_tables = {k: ef.standardized_coefficients(R[k]["pipe"], R[k]["cols"]) for k in ("A", "B", "C1", "C2", "C3")}
    ev.plot_coefficients({k: coef_tables[k] for k in ("C1", "C2", "C3")}, out_dir / "figures/coefficients_C.png")
    coef_json = {k: {"top_positive": t[t.coef > 0].head(5).to_dict("records"),
                     "top_negative": t[t.coef < 0].head(5).to_dict("records"),
                     "text_features_ranked": t[t.feature.str.startswith(("lda_", "finbert_", "has_news", "log_news", "svd_"))]
                     .head(8).to_dict("records")} for k, t in coef_tables.items()}
    (out_dir / "metrics/coefficients.json").write_text(json.dumps(coef_json, indent=2))
    ev.plot_metric_bars({k: test_metrics[k] for k in VARIANTS_MAIN}, out_dir / "figures/ablation_test_metrics.png")

    # error analysis
    dom = pd.Series(np.where(blk["has_news"].to_numpy() == 1,
                             blk[ef.lda_cols(n_topics)].to_numpy().argmax(1).astype(str), "none"), index=table["date"])
    head_by_day = arts.groupby("effective_trade_date")["title"].apply(list)
    fin_cols = ["ret_lag_0", "momentum_5", "volatility_20", "ma_distance_20"]
    disc = []
    for v in ("C1", "C2", "C3"):
        for i, d in enumerate(table["date"].iloc[te]):
            a_ok, c_ok = R["A"]["test_pred"][i] == y_te[i], R[v]["test_pred"][i] == y_te[i]
            if a_ok != c_ok:
                disc.append({"model": v, "date": str(d.date()), "case": "A wrong, model right" if c_ok else "A right, model wrong",
                             "y_true": int(y_te[i]), "p_A": float(R["A"]["test_proba"][i]), "p_model": float(R[v]["test_proba"][i]),
                             "dominant_lda_topic": dom.loc[d], **{c: float(table[c].iloc[te[i]]) for c in fin_cols},
                             "headlines": " | ".join(head_by_day.get(d, [])[:3])})
    pd.DataFrame(disc).to_csv(out_dir / "examples/discordant_dates.csv", index=False)

    results = {"split_report": split_report, "task2_reproduction": repro, "test_metrics": test_metrics,
               "val_metrics": val_metrics, "task2_reference_test_metrics": task2_ref,
               "comparisons": comparisons, "comparisons_window3_sensitivity": comparisons_sens,
               "topic_count_sensitivity_validation_only": topic_sens, "viz": viz,
               "selected_C": {k: r["best"]["C"] for k, r in R.items()},
               "tuning_grids": {k: r["grid"] for k, r in R.items()},
               "n_pca_used": art["n_pca_used"], "svd_k_for_B": svd_k,
               "no_news_days_in_table": int((table["news_count"] == 0).sum()),
               "discordant_counts": {f"{m}|{c}": int(n) for (m, c), n in pd.DataFrame(disc).groupby(["model", "case"]).size().items()} if disc else {}}
    (out_dir / "metrics/results.json").write_text(json.dumps(results, indent=2, default=str))
    log("done; wrote", out_dir)
    return results


def main():
    ap = argparse.ArgumentParser()
    inside_repo = HERE.parent if (HERE.parent / "config/task2.yaml").exists() else None  # task3_review/ placed in the Task 2 repo
    default_root = os.environ.get("TASK2_ROOT") or (str(inside_repo) if inside_repo else None)
    ap.add_argument("--task2-root", default=default_root, required=default_root is None,
                    help="root of a checkout of branch javier-headline-modelling (default: parent folder if it is that repo)")
    ap.add_argument("--out", default=str(HERE / "outputs"))
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--device", default=None, help="cpu (default if no GPU) or cuda")
    a = ap.parse_args()
    run(Path(a.task2_root), Path(a.out), batch_size=a.batch_size, device=a.device)


if __name__ == "__main__":
    main()
