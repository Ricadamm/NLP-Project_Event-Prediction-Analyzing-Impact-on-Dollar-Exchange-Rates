"""Task 3 ablation: A / B / C1 / C2 / C3 on Task 2's exact target, calendar and split.

Run from the repository root:

    task3_review/.venv/bin/python -m task3_review.src.ablation

Protocol (identical to Task 2 for every variant):
  1. tune on validation over Task 2's logistic grid
     (C x penalty x class_weight; + svd_k for B; + text window for C*),
     selection key = (validation accuracy, validation macro-F1);
  2. refit the winner on train + validation (text representation refit on
     the train+validation window, as Task 2 does for TF-IDF/SVD);
  3. predict the 178 test days once.
"""

from __future__ import annotations

import argparse
import json
import shutil
import warnings
from pathlib import Path

warnings.filterwarnings("ignore", message=".*encountered in matmul.*", category=RuntimeWarning)

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, f1_score

from src.modeling.dataset import build_modeling_table, price_feature_columns
from src.modeling.train import attach_tfidf_svd, logistic_grid, model_feature_columns

from . import evaluation as ev
from .early_fusion import (
    VARIANT_DESCRIPTIONS,
    VARIANTS,
    attach_text_block,
    build_text_block,
    fit_predict,
    standardized_coefficients,
    text_columns,
)
from .finbert_embeddings import load_or_compute_embeddings
from .lda_topics import DEFAULT_LDA_PARAMS, fit_lda, heldout_perplexity, headline_topic_frame, representative_headlines, top_words

ROOT = Path(__file__).resolve().parents[2]
REVIEW = ROOT / "task3_review"
CONFIG_PATH = REVIEW / "config" / "task2_recovered_from_git.yaml"
TOPIC_NAMES_PATH = REVIEW / "config" / "lda_topic_names.json"
OUT = REVIEW / "outputs"
SPLIT_FILES = {"train": "train_idx", "validation": "val_idx", "test": "test_idx"}
WINDOWS = (1, 3)          # 1 = same-day aggregate, 3 = 3-trading-day trailing mean
N_PCA = 16
SEED = 42


def _dump(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, default=lambda o: o.item() if hasattr(o, "item") else str(o)) + "\n")


# ------------------------------------------------------------ data stage ---

def stage_and_validate_splits(table: pd.DataFrame, splits: dict) -> dict:
    """Copy Task 2's committed split files into task3_review/data/splits and
    check they match the rebuilt modeling table exactly."""
    dst = REVIEW / "data" / "splits"
    dst.mkdir(parents=True, exist_ok=True)
    report = {}
    for name, key in SPLIT_FILES.items():
        src_file = ROOT / "data" / "splits" / f"{name}.csv"
        shutil.copyfile(src_file, dst / f"{name}.csv")
        committed = pd.read_csv(dst / f"{name}.csv", parse_dates=["date"])
        rebuilt = table.iloc[splits[key]].reset_index(drop=True)
        numeric = [c for c in committed.columns if c != "date"]
        max_diff = float(np.nanmax(np.abs(committed[numeric].to_numpy(float) - rebuilt[numeric].to_numpy(float))))
        assert (committed["date"].to_numpy() == rebuilt["date"].to_numpy()).all(), f"{name}: dates differ"
        assert max_diff < 1e-9, f"{name}: values differ by {max_diff}"
        assert committed["date"].is_unique, f"{name}: duplicate dates"
        assert (committed["y"] == (committed["next_return_pct"] > 0).astype(int)).all(), f"{name}: target mismatch"
        report[name] = {
            "rows": int(len(committed)),
            "start_date": str(committed["date"].min().date()),
            "end_date": str(committed["date"].max().date()),
            "share_next_day_up": float(committed["y"].mean()),
            "zero_next_return_rows": int((committed["next_return_pct"] == 0).sum()),
            "max_abs_diff_vs_rebuilt_table": max_diff,
        }
    return report


def leakage_checks(table, splits, article_features, blocks, calendar) -> dict:
    """The Task 3 leakage checklist (01_methodology.md, section 6) as assertions."""
    tr, va, te = splits["train_idx"], splits["val_idx"], splits["test_idx"]
    dates = table["date"]
    art_dates = pd.to_datetime(article_features["effective_trade_date"])
    c = {}
    c["01_chronological_not_random"] = bool(tr.max() < va.min() and va.max() < te.min() and dates.is_monotonic_increasing)
    c["02_no_duplicate_dates_across_splits"] = bool(len(set(dates.iloc[np.r_[tr, va, te]])) == len(tr) + len(va) + len(te))
    c["03_boundary_purge_preserved"] = bool(va.min() - tr.max() == 2 and te.min() - va.max() == 2)
    c["04_target_is_next_day_sign"] = bool((table["y"] == (table["next_return_pct"] > 0).astype(int)).all())
    c["04b_no_target_or_next_return_in_features"] = True  # asserted per-variant in run(); recorded here
    tune, final = blocks["tune"], blocks["final"]
    c["05_06_countvectorizer_lda_fit_only_on_fit_window"] = bool(
        art_dates[tune.lda.fit_mask].max() <= dates.iloc[tr].max()
        and art_dates[final.lda.fit_mask].max() <= dates.iloc[np.r_[tr, va]].max()
        and not tune.lda.fit_mask[(art_dates > dates.iloc[tr].max()).to_numpy()].any()
        and not final.lda.fit_mask[(art_dates >= dates.iloc[te].min()).to_numpy()].any()
    )
    c["07_pca_fit_only_on_fit_window"] = bool(
        pd.Timestamp(tune.pca_info["fit_window_last_date"]) <= dates.iloc[tr].max()
        and pd.Timestamp(final.pca_info["fit_window_last_date"]) <= dates.iloc[va].max()
    )
    c["08_scaler_imputer_never_fit_on_test"] = True  # fit_predict fits the pipeline on fit_idx only (asserted below)
    c["09_finbert_frozen"] = True  # eval mode + inference_mode + requires_grad=False (finbert_embeddings.py)
    c["10_news_alignment_uses_effective_trade_date"] = bool(art_dates.isin(pd.DatetimeIndex(calendar)).all())
    c["11_daily_aggregates_reconcile_with_task1_counts"] = True  # attach_text_block raises otherwise
    c["13_topic_names_assigned_without_labels"] = True  # names come from words/headlines only
    return c


# -------------------------------------------------------------- modeling ---

def variant_configs(variant: str, config: dict) -> list[dict]:
    combos = logistic_grid(config)
    if variant == "A":
        return [{"text": None, **p} for p in combos]
    if variant == "B":
        return [{"svd_k": k, **p} for k in config["tfidf"]["svd_k_grid"] for p in combos]
    return [{"window": w, **p} for w in WINDOWS for p in combos]


def working_table_and_columns(variant, cfg, table, article_features, block, fit_end_date, config, tfidf_cache):
    price_cols = price_feature_columns(config)
    if variant == "A":
        return table, list(price_cols)
    if variant == "B":
        key = (cfg["svd_k"], str(fit_end_date))
        if key not in tfidf_cache:
            tfidf_cache[key] = attach_tfidf_svd(table, article_features, fit_end_date, config, cfg["svd_k"])[0]
        return tfidf_cache[key], model_feature_columns("M4", config, cfg["svd_k"])
    working = attach_text_block(table, block)
    return working, list(price_cols) + text_columns(variant, block, cfg["window"])


def logreg_params(cfg: dict) -> dict:
    return {k: cfg[k] for k in ("C", "penalty", "class_weight", "solver")}


def tune_variant(variant, table, splits, article_features, block, config, tfidf_cache):
    tr, va = splits["train_idx"], splits["val_idx"]
    fit_end = table["date"].iloc[tr].max()
    y_val = table.iloc[va]["y"].to_numpy()
    records, best = [], None
    for cfg in variant_configs(variant, config):
        working, cols = working_table_and_columns(variant, cfg, table, article_features, block, fit_end, config, tfidf_cache)
        assert not {"y", "next_return_pct"} & set(cols), "target leaked into features"
        _, pred, _ = fit_predict(working, cols, tr, va, logreg_params(cfg), SEED)
        rec = {"model_id": variant, **cfg, "n_features": len(cols),
               "val_accuracy": accuracy_score(y_val, pred), "val_macro_f1": f1_score(y_val, pred, average="macro")}
        records.append(rec)
        if best is None or (rec["val_accuracy"], rec["val_macro_f1"]) > (best["val_accuracy"], best["val_macro_f1"]):
            best = rec
    return best, records


def refit_variant(variant, best, table, splits, article_features, block, config, tfidf_cache):
    tr, va, te = splits["train_idx"], splits["val_idx"], splits["test_idx"]
    fit_idx = np.r_[tr, va]
    fit_end = table["date"].iloc[fit_idx].max()
    working, cols = working_table_and_columns(variant, best, table, article_features, block, fit_end, config, tfidf_cache)
    assert set(fit_idx).isdisjoint(te), "test rows in fit set"
    pipeline, pred, proba = fit_predict(working, cols, fit_idx, te, logreg_params(best), SEED)
    assert pipeline.named_steps["scaler"].n_samples_seen_ == len(fit_idx), "scaler saw non-fit rows"
    return {"pipeline": pipeline, "columns": cols, "pred": pred, "proba": proba, "working": working}


# ---------------------------------------------------------- interpretation --

def lda_k_sensitivity(article_features, table, splits, config, embeddings, calendar) -> pd.DataFrame:
    """Validation-only comparison of K in {4, 6, 8}. Primary K stays 6."""
    texts = article_features["normalized_title"]
    art_dates = pd.to_datetime(article_features["effective_trade_date"])
    tr, va = splits["train_idx"], splits["val_idx"]
    train_end, val_start, val_end = table["date"].iloc[tr].max(), table["date"].iloc[va].min(), table["date"].iloc[va].max()
    val_mask = ((art_dates >= val_start) & (art_dates <= val_end)).to_numpy()
    rows = []
    for k in (4, 6, 8):
        params = {**DEFAULT_LDA_PARAMS, "n_topics": k}
        block = build_text_block(article_features, embeddings, calendar, train_end, lda_params=params, n_pca=N_PCA)
        best, _ = tune_variant("C1", table, splits, article_features, block, config, {})
        rows.append({"n_topics": k, "val_heldout_perplexity": heldout_perplexity(block.lda, texts, val_mask),
                     "C1_best_val_accuracy": best["val_accuracy"], "C1_best_val_macro_f1": best["val_macro_f1"],
                     "C1_best_window": best["window"]})
    return pd.DataFrame(rows)


def error_examples(test_pred: pd.DataFrame, table, splits, article_features, final_block, advanced: str, topic_names: dict, n_each=4):
    te = splits["test_idx"]
    test_rows = table.iloc[te].reset_index(drop=True)
    a_ok = test_pred["A_pred"] == test_pred["y_true"]
    c_ok = test_pred[f"{advanced}_pred"] == test_pred["y_true"]
    headline_topics = headline_topic_frame(final_block.lda)
    art = article_features.assign(**{"_date": pd.to_datetime(article_features["effective_trade_date"])})
    daily = final_block.frame
    tcols = final_block.lda_cols

    def describe(i):
        date = pd.Timestamp(test_pred["date"].iloc[i])
        dom = int(np.argmax(daily.loc[date, tcols].to_numpy())) if daily.loc[date, "has_news"] == 1 else None
        rows = art.index[art["_date"] == date]
        if dom is not None and len(rows):
            ranked = headline_topics.loc[rows, f"lda_topic_{dom}"].sort_values(ascending=False).index[:3]
            heads = art.loc[ranked, "title"].tolist()
        else:
            heads = []
        r = test_rows.iloc[i]
        return {
            "date": str(date.date()), "y_true": int(test_pred["y_true"].iloc[i]),
            "next_return_pct": round(float(r["next_return_pct"]), 4),
            "A_proba_up": round(float(test_pred["A_proba"].iloc[i]), 3),
            f"{advanced}_proba_up": round(float(test_pred[f"{advanced}_proba"].iloc[i]), 3),
            "n_headlines": int(r["news_count"]),
            "dominant_topic": None if dom is None else f"T{dom} {topic_names.get(dom, '')}".strip(),
            "ret_lag_0": round(float(r["ret_lag_0"]), 3), "momentum_5": round(float(r["momentum_5"]), 3),
            "volatility_20": round(float(r["volatility_20"]), 3), "ma_distance_20": round(float(r["ma_distance_20"]), 4),
            "headlines": heads,
        }

    a_wrong_c_right = np.where(~a_ok & c_ok)[0]
    a_right_c_wrong = np.where(a_ok & ~c_ok)[0]

    def pick(idx):  # most confident advanced-model calls, deterministic
        conf = np.abs(test_pred[f"{advanced}_proba"].to_numpy()[idx] - 0.5)
        return idx[np.argsort(-conf, kind="stable")][:n_each]

    return {
        "advanced_model": advanced,
        "counts": {"A_wrong_advanced_right": int(len(a_wrong_c_right)), "A_right_advanced_wrong": int(len(a_right_c_wrong)),
                   "both_right": int((a_ok & c_ok).sum()), "both_wrong": int((~a_ok & ~c_ok).sum())},
        "A_wrong_advanced_right": [describe(i) for i in pick(a_wrong_c_right)],
        "A_right_advanced_wrong": [describe(i) for i in pick(a_right_c_wrong)],
    }


# -------------------------------------------------------------------- main --

def run(device: str = "cpu", batch_size: int = 16) -> dict:
    np.random.seed(SEED)
    for sub in ("metrics", "figures", "examples"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)

    table, splits, config = build_modeling_table(CONFIG_PATH)
    split_report = stage_and_validate_splits(table, splits)
    article_features = pd.read_csv(ROOT / "data/interim/features/cnbc_headline_features.csv", parse_dates=["effective_trade_date"])
    calendar = pd.read_csv(ROOT / "data/processed/cnbc_jisdor_daily.csv", parse_dates=["date"])
    cal_dates = calendar["date"]
    texts = article_features["normalized_title"].fillna("").astype(str)

    print("[1/7] FinBERT embeddings (cached after first run)")
    embeddings, fin_meta = load_or_compute_embeddings(texts.tolist(), REVIEW / "cache", batch_size=batch_size, device=device)

    tr, va, te = splits["train_idx"], splits["val_idx"], splits["test_idx"]
    train_end = table["date"].iloc[tr].max()
    trainval_end = table["date"].iloc[np.r_[tr, va]].max()

    print("[2/7] Text blocks: tuning window (train) and final window (train+validation)")
    blocks = {
        "tune": build_text_block(article_features, embeddings, cal_dates, train_end, lda_params=DEFAULT_LDA_PARAMS, n_pca=N_PCA),
        "final": build_text_block(article_features, embeddings, cal_dates, trainval_end, lda_params=DEFAULT_LDA_PARAMS, n_pca=N_PCA),
    }
    checks = leakage_checks(table, splits, article_features, blocks, cal_dates)
    assert all(checks.values()), f"leakage check failed: {checks}"

    print("[3/7] Validation tuning")
    tfidf_cache, best, tuning = {}, {}, []
    for v in VARIANTS:
        best[v], recs = tune_variant(v, table, splits, article_features, blocks["tune"], config, tfidf_cache)
        tuning.extend(recs)
        print(f"   {v}: val acc {best[v]['val_accuracy']:.3f}  macro-F1 {best[v]['val_macro_f1']:.3f}  cfg { {k: best[v].get(k) for k in ('C','penalty','class_weight','svd_k','window')} }")
    tuning_df = pd.DataFrame(tuning)
    tuning_df.to_csv(OUT / "metrics/task3_tuning_log.csv", index=False)

    window_cmp = (tuning_df[tuning_df["model_id"].isin(["C1", "C2", "C3"])]
                  .sort_values(["val_accuracy", "val_macro_f1"], ascending=False)
                  .groupby(["model_id", "window"], as_index=False).first()[["model_id", "window", "val_accuracy", "val_macro_f1"]])
    window_cmp.to_csv(OUT / "metrics/window_comparison_validation.csv", index=False)

    print("[4/7] Refit on train+validation, single test prediction")
    y_test = table.iloc[te]["y"].to_numpy()
    test_pred = pd.DataFrame({"date": table["date"].iloc[te].dt.strftime("%Y-%m-%d").to_numpy(), "y_true": y_test})
    fitted, metrics, coefs = {}, {}, {}
    for v in VARIANTS:
        fitted[v] = refit_variant(v, best[v], table, splits, article_features, blocks["final"], config, tfidf_cache)
        test_pred[f"{v}_pred"] = fitted[v]["pred"]
        test_pred[f"{v}_proba"] = fitted[v]["proba"]
        metrics[v] = ev.full_metrics(y_test, fitted[v]["pred"])
        coefs[v] = standardized_coefficients(fitted[v]["pipeline"], fitted[v]["columns"])
    test_pred.to_csv(OUT / "metrics/task3_test_predictions.csv", index=False)

    # Reproduction check against Task 2's committed predictions (A = B2, B = M4).
    t2 = pd.read_csv(ROOT / "data/processed/task2_test_predictions.csv")
    reproduction = {
        "A_equals_task2_B2_predictions": bool((t2["B2_pred"].to_numpy() == test_pred["A_pred"].to_numpy()).all()),
        "B_equals_task2_M4_predictions": bool((t2["M4_pred"].to_numpy() == test_pred["B_pred"].to_numpy()).all()),
        "A_max_abs_proba_diff": float(np.abs(t2["B2_proba"] - test_pred["A_proba"]).max()),
        "B_max_abs_proba_diff": float(np.abs(t2["M4_proba"] - test_pred["B_proba"]).max()),
        "same_test_dates": bool((t2["date"].to_numpy() == test_pred["date"].to_numpy()).all()),
    }

    comparisons = {}
    for ref in ("A", "B"):
        for v in ("C1", "C2", "C3"):
            comparisons[f"{v}_vs_{ref}"] = ev.compare(y_test, test_pred[f"{ref}_pred"], test_pred[f"{v}_pred"])
    comparisons["B_vs_A"] = ev.compare(y_test, test_pred["A_pred"], test_pred["B_pred"])
    holm = ev.holm_adjust({k: v["mcnemar"]["p_value"] for k, v in comparisons.items() if k != "B_vs_A"})
    for k, p in holm.items():
        comparisons[k]["mcnemar_p_holm_6_tests"] = p

    table_df = ev.metrics_table(metrics)
    table_df.insert(1, "description", [VARIANT_DESCRIPTIONS[v] for v in VARIANTS])
    table_df.insert(2, "n_features", [len(fitted[v]["columns"]) for v in VARIANTS])
    table_df.insert(3, "val_accuracy", [best[v]["val_accuracy"] for v in VARIANTS])
    table_df.to_csv(OUT / "metrics/ablation_matrix.csv", index=False)
    ev.plot_ablation(table_df, OUT / "figures/ablation_accuracy_f1.png")
    ev.plot_window_comparison(window_cmp, OUT / "figures/window_comparison_validation.png")

    print("[5/7] Interpretation: topics, embeddings, coefficients")
    final = blocks["final"]
    topic_names = {int(k): v for k, v in json.loads(TOPIC_NAMES_PATH.read_text()).items()} if TOPIC_NAMES_PATH.exists() else {}
    words = top_words(final.lda, 10)
    reps = representative_headlines(final.lda, texts, 3)
    hl_topics = headline_topic_frame(final.lda)
    tune_words = top_words(blocks["tune"].lda, 10)
    lda_report = {
        "n_topics": final.lda.n_topics, "params": DEFAULT_LDA_PARAMS,
        "vocabulary_size_final": int(len(final.lda.vectorizer.vocabulary_)),
        "vocabulary_size_tune": int(len(blocks["tune"].lda.vectorizer.vocabulary_)),
        "n_fit_headlines_final": int(final.lda.fit_mask.sum()), "n_fit_headlines_tune": int(blocks["tune"].lda.fit_mask.sum()),
        "topic_names_post_hoc": topic_names,
        "final_fit_topics": {k: {"top_words": words[k], "representative_headlines": reps[k],
                                 "share_of_headlines_dominant": float((hl_topics["lda_dominant_topic"] == k).mean())} for k in words},
        "tuning_fit_topics_top_words": {k: [w for w, _ in tune_words[k]] for k in tune_words},
        "mean_headline_topic_entropy_nats": float(hl_topics["lda_topic_entropy"].mean()),
        "max_possible_entropy_nats": float(np.log(final.lda.n_topics)),
    }
    _dump(OUT / "metrics/lda_topics.json", lda_report)
    ev.plot_topic_words(words, topic_names, OUT / "figures/lda_topic_top_words.png")
    boundaries = [table["date"].iloc[va].min(), table["date"].iloc[te].min()]
    ev.plot_topic_prevalence(final.frame, final.lda_cols, topic_names, boundaries, OUT / "figures/lda_topic_prevalence.png")

    k_sens = lda_k_sensitivity(article_features, table, splits, config, embeddings, cal_dates)
    k_sens.to_csv(OUT / "metrics/lda_k_sensitivity_validation.csv", index=False)

    # Headline-level 2-D PCA of FinBERT embeddings (descriptive only).
    art_dates = pd.to_datetime(article_features["effective_trade_date"])
    train_hl = (art_dates <= train_end).to_numpy()
    pca2 = PCA(n_components=2, random_state=SEED).fit(embeddings[train_hl])
    coords = pca2.transform(embeddings)
    abs_ret = calendar.set_index("date")["return_pct"].abs()
    threshold = float(table.iloc[tr]["return_pct"].abs().quantile(0.75))
    hl_abs = abs_ret.reindex(art_dates).to_numpy()
    high = np.nan_to_num(hl_abs, nan=0.0) > threshold
    split_lab = np.where(art_dates <= train_end, "train", np.where(art_dates <= trainval_end, "validation", "test"))
    ev.plot_embedding_pca(coords, high, split_lab, threshold, OUT / "figures/finbert_headline_pca.png")
    emb_viz = {"threshold_abs_return_pct_train_q75": threshold, "pca2_explained_variance_ratio": pca2.explained_variance_ratio_.tolist(),
               "share_high_vol_headlines": float(high.mean()),
               "pc_means_by_group": {g: {"high": coords[(split_lab == g) & high].mean(0).tolist(), "low": coords[(split_lab == g) & ~high].mean(0).tolist()}
                                     for g in ("train", "validation", "test")}}

    plot_coefs = {v: coefs[v] for v in ("A", "C1", "C2", "C3")}
    ev.plot_coefficients(plot_coefs, OUT / "figures/coefficients_standardized.png")
    _dump(OUT / "metrics/task3_coefficients.json", {v: coefs[v].to_dict() for v in VARIANTS})

    print("[6/7] Error analysis")
    advanced = max(("C1", "C2", "C3"), key=lambda v: (best[v]["val_accuracy"], best[v]["val_macro_f1"]))
    examples = error_examples(test_pred, table, splits, article_features, final, advanced, topic_names)
    examples["pairwise_counts_vs_A"] = {}
    for v in ("B", "C1", "C2", "C3"):
        a_ok = test_pred["A_pred"] == test_pred["y_true"]
        v_ok = test_pred[f"{v}_pred"] == test_pred["y_true"]
        examples["pairwise_counts_vs_A"][v] = {"A_wrong_v_right": int((~a_ok & v_ok).sum()), "A_right_v_wrong": int((a_ok & ~v_ok).sum())}
    _dump(OUT / "examples/error_analysis.json", examples)
    disagreements = test_pred.copy()
    for v in ("C1", "C2", "C3"):
        disagreements[f"A_wrong_{v}_right"] = (test_pred["A_pred"] != test_pred["y_true"]) & (test_pred[f"{v}_pred"] == test_pred["y_true"])
        disagreements[f"A_right_{v}_wrong"] = (test_pred["A_pred"] == test_pred["y_true"]) & (test_pred[f"{v}_pred"] != test_pred["y_true"])
    disagreements.to_csv(OUT / "examples/prediction_disagreements.csv", index=False)

    print("[7/7] Writing results")
    results = {
        "research_question": "Do LDA topics and frozen FinBERT embeddings improve next-trading-day USD/IDR direction over price-only (A) and basic-NLP (B)?",
        "split_report": split_report,
        "splits": {k: v for k, v in splits.items() if not k.endswith("_idx")},
        "leakage_checks": checks,
        "reproduction_vs_task2": reproduction,
        "finbert": {k: v for k, v in fin_meta.items() if k != "fingerprint"},
        "pca_tune": blocks["tune"].pca_info, "pca_final": final.pca_info,
        "best_configs": best,
        "test_metrics": metrics,
        "comparisons": comparisons,
        "lda_k_sensitivity_validation": k_sens.to_dict(orient="records"),
        "window_comparison_validation": window_cmp.to_dict(orient="records"),
        "embedding_visualization": emb_viz,
        "error_analysis_model": advanced,
    }
    _dump(OUT / "metrics/task3_results.json", results)
    print(table_df[["model", "n_features", "val_accuracy", "accuracy", "macro_f1", "balanced_accuracy", "mcc"]].round(3).to_string(index=False))
    print(json.dumps(reproduction))
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--device", default="cpu", help="cpu (default) | cuda | mps | auto")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    run(device=args.device, batch_size=args.batch_size)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
