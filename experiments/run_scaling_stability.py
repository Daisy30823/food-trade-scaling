"""宏观规模—波动标度与微观同步结构的稳健性分析。

本脚本只读取上一轮实验已经核验的 FAOSTAT 压缩包与矩阵构造代码，并把
新的结果写入 ``进一步标度稳健性实验``。它不修改 ``新增稳健性实验``。

点估计使用普通最小二乘；HC3 只作为参考标准误。正式区间使用与上一轮
一致的 4 年循环移动区块 × 国家有放回重抽样：先对已经一阶去趋势的边残差
施加共同时间区块，再从有效国家中有放回抽样，最后估计四个标度斜率。
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
ROOT = REPO_ROOT / "work" / "scaling_stability"
ROB_ROOT = REPO_ROOT / "work" / "robustness_experiments"
sys.path.insert(0, str(SCRIPT_DIR))

# Reuse the validated raw-data, matrix, activity, and detrending implementation.
import run_robustness_experiments as rob  # noqa: E402


OUT = ROOT

SOURCES = (5910, 5610)
CROPS = ("Wheat", "Rice", "Maize", "Soybeans")
TAUS = (0.0, 0.5, 2 / 3)
N_BOOT = rob.N_BOOT
YEARS_N = len(rob.YEARS)

np.seterr(all="ignore")


def finite_ci(values: np.ndarray) -> tuple[float, float, int]:
    x = np.asarray(values, float)
    x = x[np.isfinite(x)]
    if x.size == 0:
        return np.nan, np.nan, 0
    return float(np.quantile(x, 0.025)), float(np.quantile(x, 0.975)), int(x.size)


def fit_ols(x: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """OLS point estimate with HC3 reference standard error."""
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    mask = np.isfinite(x) & np.isfinite(y) & (x > -np.inf) & (y > -np.inf)
    if int(mask.sum()) < 4 or np.unique(x[mask]).size < 2:
        return {"slope": np.nan, "intercept": np.nan, "hc3_se": np.nan, "hc3_p": np.nan, "n": int(mask.sum())}
    model = sm.OLS(y[mask], sm.add_constant(x[mask])).fit(cov_type="HC3")
    return {
        "slope": float(model.params[1]),
        "intercept": float(model.params[0]),
        "hc3_se": float(model.bse[1]),
        "hc3_p": float(model.pvalues[1]),
        "n": int(mask.sum()),
    }


def fit_slope_draws(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Fit one slope per bootstrap draw after country resampling.

    ``y`` is country × draw. The country draw is deliberately performed after
    the time-block draw, as in the supplied two-stage specification.
    """
    x = np.asarray(x, float)
    y = np.asarray(y, float)
    n, b = y.shape
    if n < 4:
        return np.full(b, np.nan)
    rng = np.random.default_rng(rob.stable_seed(f"scaling-country-{n}-{b}-{float(np.nanmean(x)):.12g}"))
    idx = rng.integers(0, n, size=(b, n))
    xs = x[idx]
    ys = y[idx, np.arange(b)[:, None]]
    valid = np.isfinite(xs) & np.isfinite(ys)
    nv = valid.sum(axis=1)
    xsum = np.where(valid, xs, 0.0).sum(axis=1)
    ysum = np.where(valid, ys, 0.0).sum(axis=1)
    xb = np.divide(xsum, nv, out=np.full(b, np.nan), where=nv > 0)
    yb = np.divide(ysum, nv, out=np.full(b, np.nan), where=nv > 0)
    xc = np.where(valid, xs - xb[:, None], 0.0)
    yc = np.where(valid, ys - yb[:, None], 0.0)
    den = (xc * xc).sum(axis=1)
    num = (xc * yc).sum(axis=1)
    out = np.divide(num, den, out=np.full(b, np.nan), where=(nv >= 4) & (den > 0))
    return out


def panel_metric_draws(panel, flat_weights: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return V and D draws using the validated residual-block operator."""
    residual = rob.detrend_residuals(np.asarray(panel.values, float), degree=1)
    total = residual.sum(axis=0)
    outer = np.outer(total, total).ravel()
    gram = (residual.T @ residual).ravel()
    v = outer @ flat_weights / (YEARS_N - 1)
    d = gram @ flat_weights / (YEARS_N - 1)
    return np.asarray(v, float), np.asarray(d, float)


def summarize_point(metrics: pd.DataFrame, direction: str, codes: set[int] | None) -> dict[str, float]:
    g = metrics[metrics["direction"].eq(direction)].copy()
    if codes is not None:
        g = g[g["country_code"].isin(codes)]
    g = g[g["mu"].gt(0) & g["V"].gt(0) & g["D"].gt(0) & g["phi"].gt(0)]
    x = np.log(g["mu"].to_numpy(float))
    av = fit_ols(x, np.log(g["V"].to_numpy(float)))
    ad = fit_ols(x, np.log(g["D"].to_numpy(float)))
    bp = fit_ols(x, np.log(g["phi"].to_numpy(float)))
    return {
        "n": int(len(g)),
        "alphaV": av["slope"],
        "alphaV_intercept": av["intercept"],
        "alphaV_hc3_se": av["hc3_se"],
        "alphaV_hc3_p": av["hc3_p"],
        "alphaD": ad["slope"],
        "alphaD_hc3_se": ad["hc3_se"],
        "alphaD_hc3_p": ad["hc3_p"],
        "beta_phi": bp["slope"],
        "beta_phi_hc3_se": bp["hc3_se"],
        "beta_phi_hc3_p": bp["hc3_p"],
    }


def make_metric_maps(panels: dict, metrics: pd.DataFrame, direction: str, flat_weights: np.ndarray):
    g = metrics[metrics["direction"].eq(direction)].copy().set_index("country_code")
    v_map: dict[int, np.ndarray] = {}
    d_map: dict[int, np.ndarray] = {}
    mu_map: dict[int, float] = {}
    for code in g.index.astype(int):
        panel = panels.get((str(g.loc[code, "crop"]), direction, int(code)))
        if panel is None:
            continue
        v, d = panel_metric_draws(panel, flat_weights)
        v_map[int(code)] = v
        d_map[int(code)] = d
        mu_map[int(code)] = float(g.loc[code, "mu"])
    return g, v_map, d_map, mu_map


def slope_bundle(codes: set[int], g: pd.DataFrame, v_map: dict[int, np.ndarray], d_map: dict[int, np.ndarray], mu_map: dict[int, float]):
    ordered = [int(c) for c in sorted(codes) if int(c) in v_map and int(c) in d_map and mu_map.get(int(c), 0) > 0]
    b = N_BOOT
    if len(ordered) < 4:
        return {"alphaV_primary": np.full(b, np.nan), "alphaV_common": np.full(b, np.nan), "alphaD": np.full(b, np.nan), "beta_phi": np.full(b, np.nan)}
    x = np.log(np.array([mu_map[c] for c in ordered], float))
    v = np.vstack([v_map[c] for c in ordered])
    d = np.vstack([d_map[c] for c in ordered])
    return {
        "alphaV_primary": fit_slope_draws(x, np.log(np.where(v > 0, v, np.nan))),
        "alphaV_common": fit_slope_draws(x, np.log(np.where(v > 0, v, np.nan))),
        "alphaD": fit_slope_draws(x, np.log(np.where(d > 0, d, np.nan))),
        "beta_phi": fit_slope_draws(x, np.log(np.where((v > 0) & (d > 0), v / d, np.nan))),
    }


def build_fixed_sets(metrics_store: dict) -> dict[tuple[int, str, str], set[int]]:
    fixed: dict[tuple[int, str, str], set[int]] = {}
    for source in SOURCES:
        for crop in CROPS:
            for direction in ("Import", "Export"):
                sets = []
                for tau in TAUS:
                    m = metrics_store[(source, crop, tau)]
                    sets.append(set(m.loc[m["direction"].eq(direction) & m["eligible_covariance"], "country_code"].astype(int)))
                fixed[(source, crop, direction)] = set.intersection(*sets) if sets else set()
    return fixed


def row_with_ci(source: int, crop: str, tau: float, direction: str, point_primary: dict, point_common: dict, dynamic_draws: dict, fixed_codes: set[int], fixed_point: dict, fixed_draws: dict) -> dict:
    lo, hi, nboot = finite_ci(dynamic_draws["alphaV_primary"])
    c_lo, c_hi, _ = finite_ci(dynamic_draws["alphaV_common"])
    d_lo, d_hi, _ = finite_ci(dynamic_draws["alphaD"])
    b_lo, b_hi, _ = finite_ci(dynamic_draws["beta_phi"])
    return {
        "matrix_source": source,
        "matrix_label": f"{source}统一矩阵",
        "crop": crop,
        "direction": direction,
        "activity_threshold": tau,
        "sample_type": "dynamic",
        "n": point_primary["n"],
        "n_common": point_common["n"],
        "n_fixed": len(fixed_codes),
        "alphaV_primary": point_primary["alphaV"],
        "alphaV_primary_ci_low": lo,
        "alphaV_primary_ci_high": hi,
        "alphaV_primary_bootstrap_n": nboot,
        "alphaV_common": point_common["alphaV"],
        "alphaV_common_ci_low": c_lo,
        "alphaV_common_ci_high": c_hi,
        "alphaD": point_common["alphaD"],
        "alphaD_ci_low": d_lo,
        "alphaD_ci_high": d_hi,
        "beta_phi": point_common["beta_phi"],
        "beta_phi_ci_low": b_lo,
        "beta_phi_ci_high": b_hi,
        "decomposition_error": point_common["alphaV"] - point_common["alphaD"] - point_common["beta_phi"],
        "delta_alphaV": point_primary["alphaV"] - 2 if np.isfinite(point_primary["alphaV"]) else np.nan,
        "cv_exponent": point_primary["alphaV"] / 2 - 1 if np.isfinite(point_primary["alphaV"]) else np.nan,
        "alphaV_primary_hc3_se": point_primary["alphaV_hc3_se"],
        "alphaV_primary_hc3_p": point_primary["alphaV_hc3_p"],
        "alphaV_common_hc3_se": point_common["alphaV_hc3_se"],
        "alphaD_hc3_se": point_common["alphaD_hc3_se"],
        "beta_phi_hc3_se": point_common["beta_phi_hc3_se"],
        "positive_ci_upper_below_2": bool(np.isfinite(hi) and hi < 2),
    }


def fixed_row(source: int, crop: str, tau: float, direction: str, fixed_codes: set[int], point: dict, draws: dict) -> dict:
    lo, hi, nb = finite_ci(draws["alphaV_primary"])
    c_lo, c_hi, _ = finite_ci(draws["alphaV_common"])
    d_lo, d_hi, _ = finite_ci(draws["alphaD"])
    b_lo, b_hi, _ = finite_ci(draws["beta_phi"])
    return {
        "matrix_source": source,
        "matrix_label": f"{source}统一矩阵",
        "crop": crop,
        "direction": direction,
        "activity_threshold": tau,
        "sample_type": "fixed",
        "n": point["n"],
        "n_common": point["n"],
        "n_fixed": len(fixed_codes),
        "alphaV_primary": point["alphaV"],
        "alphaV_primary_ci_low": lo,
        "alphaV_primary_ci_high": hi,
        "alphaV_primary_bootstrap_n": nb,
        "alphaV_common": point["alphaV"],
        "alphaV_common_ci_low": c_lo,
        "alphaV_common_ci_high": c_hi,
        "alphaD": point["alphaD"],
        "alphaD_ci_low": d_lo,
        "alphaD_ci_high": d_hi,
        "beta_phi": point["beta_phi"],
        "beta_phi_ci_low": b_lo,
        "beta_phi_ci_high": b_hi,
        "decomposition_error": point["alphaV"] - point["alphaD"] - point["beta_phi"],
        "delta_alphaV": point["alphaV"] - 2 if np.isfinite(point["alphaV"]) else np.nan,
        "cv_exponent": point["alphaV"] / 2 - 1 if np.isfinite(point["alphaV"]) else np.nan,
        "alphaV_primary_hc3_se": point["alphaV_hc3_se"],
        "alphaV_primary_hc3_p": point["alphaV_hc3_p"],
        "alphaV_common_hc3_se": point["alphaV_hc3_se"],
        "alphaD_hc3_se": point["alphaD_hc3_se"],
        "beta_phi_hc3_se": point["beta_phi_hc3_se"],
        "positive_ci_upper_below_2": bool(np.isfinite(hi) and hi < 2),
    }


def ci_diff(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    x = np.asarray(a, float) - np.asarray(b, float)
    lo, hi, _ = finite_ci(x)
    return lo, hi


def make_report_view_comparison(all_results: pd.DataFrame, boots: pd.DataFrame) -> pd.DataFrame:
    rows = []
    dyn = all_results[all_results["sample_type"].eq("dynamic")]
    for crop in CROPS:
        for direction in ("Import", "Export"):
            for tau in TAUS:
                a = dyn[(dyn.matrix_source == 5910) & dyn.crop.eq(crop) & dyn.direction.eq(direction) & np.isclose(dyn.activity_threshold, tau)]
                b = dyn[(dyn.matrix_source == 5610) & dyn.crop.eq(crop) & dyn.direction.eq(direction) & np.isclose(dyn.activity_threshold, tau)]
                if len(a) != 1 or len(b) != 1:
                    continue
                ba = boots[(boots.matrix_source == 5910) & boots.crop.eq(crop) & boots.direction.eq(direction) & np.isclose(boots.activity_threshold, tau) & boots.sample_type.eq("dynamic")]
                bb = boots[(boots.matrix_source == 5610) & boots.crop.eq(crop) & boots.direction.eq(direction) & np.isclose(boots.activity_threshold, tau) & boots.sample_type.eq("dynamic")]
                merged = ba.merge(bb, on="draw", suffixes=("_5910", "_5610"))
                lo, hi = ci_diff(merged.alphaV_primary_5910.to_numpy(float), merged.alphaV_primary_5610.to_numpy(float))
                ad_lo, ad_hi = ci_diff(merged.alphaD_5910.to_numpy(float), merged.alphaD_5610.to_numpy(float))
                bp_lo, bp_hi = ci_diff(merged.beta_phi_5910.to_numpy(float), merged.beta_phi_5610.to_numpy(float))
                av = float(a.alphaV_primary.iloc[0] - b.alphaV_primary.iloc[0])
                rows.append({"crop": crop, "direction": direction, "activity_threshold": tau, "alphaV_5910": float(a.alphaV_primary.iloc[0]), "alphaV_5610": float(b.alphaV_primary.iloc[0]), "delta_alphaV_report": av, "delta_alphaV_report_ci_low": lo, "delta_alphaV_report_ci_high": hi, "abs_delta_alphaV_report": abs(av), "delta_alphaD_report": float(a.alphaD.iloc[0] - b.alphaD.iloc[0]), "delta_alphaD_report_ci_low": ad_lo, "delta_alphaD_report_ci_high": ad_hi, "delta_beta_phi_report": float(a.beta_phi.iloc[0] - b.beta_phi.iloc[0]), "delta_beta_phi_report_ci_low": bp_lo, "delta_beta_phi_report_ci_high": bp_hi, "n_5910": int(a.n.iloc[0]), "n_5610": int(b.n.iloc[0])})
    return pd.DataFrame(rows)


def make_activity_comparison(all_results: pd.DataFrame, boots: pd.DataFrame) -> pd.DataFrame:
    rows = []
    dyn = all_results[all_results["sample_type"].eq("dynamic")]
    for source in SOURCES:
        for crop in CROPS:
            for direction in ("Import", "Export"):
                base = dyn[(dyn.matrix_source == source) & dyn.crop.eq(crop) & dyn.direction.eq(direction) & np.isclose(dyn.activity_threshold, 0.0)]
                if len(base) != 1:
                    continue
                for tau in (0.5, 2 / 3):
                    cur = dyn[(dyn.matrix_source == source) & dyn.crop.eq(crop) & dyn.direction.eq(direction) & np.isclose(dyn.activity_threshold, tau)]
                    if len(cur) != 1:
                        continue
                    b0 = boots[(boots.matrix_source == source) & boots.crop.eq(crop) & boots.direction.eq(direction) & np.isclose(boots.activity_threshold, 0.0) & boots.sample_type.eq("dynamic")]
                    bt = boots[(boots.matrix_source == source) & boots.crop.eq(crop) & boots.direction.eq(direction) & np.isclose(boots.activity_threshold, tau) & boots.sample_type.eq("dynamic")]
                    m = b0.merge(bt, on="draw", suffixes=("_0", "_tau"))
                    av_lo, av_hi = ci_diff(m.alphaV_primary_tau.to_numpy(float), m.alphaV_primary_0.to_numpy(float))
                    ad_lo, ad_hi = ci_diff(m.alphaD_tau.to_numpy(float), m.alphaD_0.to_numpy(float))
                    bp_lo, bp_hi = ci_diff(m.beta_phi_tau.to_numpy(float), m.beta_phi_0.to_numpy(float))
                    rows.append({"matrix_source": source, "crop": crop, "direction": direction, "tau_from": 0.0, "tau_to": tau, "delta_alphaV_0_to": float(cur.alphaV_primary.iloc[0] - base.alphaV_primary.iloc[0]), "delta_alphaV_ci_low": av_lo, "delta_alphaV_ci_high": av_hi, "delta_alphaD_0_to": float(cur.alphaD.iloc[0] - base.alphaD.iloc[0]), "delta_alphaD_ci_low": ad_lo, "delta_alphaD_ci_high": ad_hi, "delta_beta_phi_0_to": float(cur.beta_phi.iloc[0] - base.beta_phi.iloc[0]), "delta_beta_phi_ci_low": bp_lo, "delta_beta_phi_ci_high": bp_hi, "n_base": int(base.n.iloc[0]), "n_target": int(cur.n.iloc[0]), "n_common_base": int(base.n_common.iloc[0]), "n_common_target": int(cur.n_common.iloc[0])})
    return pd.DataFrame(rows)


def make_sample_composition(metrics_store: dict, fixed_sets: dict) -> pd.DataFrame:
    rows = []
    for source in SOURCES:
        for crop in CROPS:
            for direction in ("Import", "Export"):
                fixed_n = len(fixed_sets[(source, crop, direction)])
                for tau in TAUS:
                    m = metrics_store[(source, crop, tau)]
                    g = m[m.direction.eq(direction)]
                    rows.append({"matrix_source": source, "crop": crop, "direction": direction, "activity_threshold": tau, "n_all_panels": len(g), "n_primary_dynamic": int(g.eligible_base.sum()), "n_common_dynamic": int(g.eligible_covariance.sum()), "n_fixed_common": fixed_n, "fixed_share_of_dynamic_common": fixed_n / int(g.eligible_covariance.sum()) if int(g.eligible_covariance.sum()) else np.nan, "high_threshold_sample_flag": bool(int(g.eligible_covariance.sum()) < 20)})
    return pd.DataFrame(rows)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    print("Loading validated raw bundle and rebuilding only scaling panels...")
    bundle = rob.load_raw_bundle()
    edges_store: dict[tuple[int, str], pd.DataFrame] = {}
    metrics_store: dict[tuple[int, str, float], pd.DataFrame] = {}
    for source in SOURCES:
        for crop_code, crop in rob.CROPS.items():
            edges = rob.standardized_edges(bundle, source, crop_code)
            edges_store[(source, crop)] = edges
            for tau in TAUS:
                panels, _ = rob.build_panels(edges, crop, float(tau))
                metrics_store[(source, crop, float(tau))] = rob.compute_metrics(panels)
    fixed_sets = build_fixed_sets(metrics_store)
    sample_comp = make_sample_composition(metrics_store, fixed_sets)

    weights, _ = rob.block_weights()
    flat_weights = weights.T
    point_rows: list[dict] = []
    fixed_rows: list[dict] = []
    boot_rows: list[pd.DataFrame] = []
    for source in SOURCES:
        for crop in CROPS:
            edges = edges_store[(source, crop)]
            for tau in TAUS:
                panels, _ = rob.build_panels(edges, crop, float(tau))
                metrics = metrics_store[(source, crop, float(tau))]
                for direction in ("Import", "Export"):
                    g, v_map, d_map, mu_map = make_metric_maps(panels, metrics, direction, flat_weights)
                    primary_codes = set(g.index[g["eligible_base"]].astype(int))
                    common_codes = set(g.index[g["eligible_covariance"]].astype(int))
                    fixed_codes = fixed_sets[(source, crop, direction)]
                    point_primary = summarize_point(metrics, direction, primary_codes)
                    point_common = summarize_point(metrics, direction, common_codes)
                    primary_draws = slope_bundle(primary_codes, g, v_map, d_map, mu_map)
                    common_draws = slope_bundle(common_codes, g, v_map, d_map, mu_map)
                    dyn_draws = {
                        "alphaV_primary": primary_draws["alphaV_primary"],
                        "alphaV_common": common_draws["alphaV_common"],
                        "alphaD": common_draws["alphaD"],
                        "beta_phi": common_draws["beta_phi"],
                    }
                    fixed_point = summarize_point(metrics, direction, fixed_codes)
                    fix_draws = slope_bundle(fixed_codes, g, v_map, d_map, mu_map)
                    point_rows.append(row_with_ci(source, crop, float(tau), direction, point_primary, point_common, dyn_draws, fixed_codes, fixed_point, fix_draws))
                    fixed_rows.append(fixed_row(source, crop, float(tau), direction, fixed_codes, fixed_point, fix_draws))
                    # Store all four slopes for every bootstrap draw and sample type.
                    for sample_type, draws in (("dynamic", dyn_draws), ("fixed", fix_draws)):
                        boot_rows.append(pd.DataFrame({"matrix_source": source, "crop": crop, "direction": direction, "activity_threshold": float(tau), "sample_type": sample_type, "draw": np.arange(N_BOOT), "alphaV_primary": draws["alphaV_primary"], "alphaV_common": draws["alphaV_common"], "alphaD": draws["alphaD"], "beta_phi": draws["beta_phi"]}))

    all_results = pd.DataFrame(point_rows)
    fixed_results = pd.DataFrame(fixed_rows)
    boots = pd.concat(boot_rows, ignore_index=True)
    report_cmp = make_report_view_comparison(all_results, boots)
    activity_cmp = make_activity_comparison(all_results, boots)
    sync = pd.read_csv(ROB_ROOT / "activity_threshold_summary.csv")
    sync = sync[sync.tau.isin(TAUS)].copy()
    sync["sync_direction_significant"] = (sync.time_block_two_stage_ci_low_R > 1) | (sync.time_block_two_stage_ci_high_R < 1)
    sync["alphaV_placeholder"] = np.nan
    # Merge directional alphaV and sample flags into the macro–micro table.
    macro_rows = []
    for source in SOURCES:
        for crop in CROPS:
            for tau in TAUS:
                ri = all_results[(all_results.matrix_source == source) & all_results.crop.eq(crop) & all_results.direction.eq("Import") & np.isclose(all_results.activity_threshold, tau) & all_results.sample_type.eq("dynamic")]
                re = all_results[(all_results.matrix_source == source) & all_results.crop.eq(crop) & all_results.direction.eq("Export") & np.isclose(all_results.activity_threshold, tau) & all_results.sample_type.eq("dynamic")]
                sr = sync[(sync.source_element == source) & sync.crop.eq(crop) & np.isclose(sync.tau, tau)]
                if len(ri) != 1 or len(re) != 1 or len(sr) != 1: continue
                ri = ri.iloc[0]; re = re.iloc[0]; sr = sr.iloc[0]
                macro_rows.append({"matrix_source": source, "crop": crop, "activity_threshold": tau, "alphaV_import": ri.alphaV_primary, "alphaV_import_ci_low": ri.alphaV_primary_ci_low, "alphaV_import_ci_high": ri.alphaV_primary_ci_high, "alphaV_export": re.alphaV_primary, "alphaV_export_ci_low": re.alphaV_primary_ci_low, "alphaV_export_ci_high": re.alphaV_primary_ci_high, "alphaV_import_ci_upper_below_2": bool(ri.positive_ci_upper_below_2), "alphaV_export_ci_upper_below_2": bool(re.positive_ci_upper_below_2), "alphaV_both_ci_upper_below_2": bool(ri.positive_ci_upper_below_2 and re.positive_ci_upper_below_2), "R_phi": sr.R_phi, "R_phi_ci_low": sr.time_block_two_stage_ci_low_R, "R_phi_ci_high": sr.time_block_two_stage_ci_high_R, "R_phi_direction_significant": bool(sr.sync_direction_significant), "n_import": ri.n, "n_export": re.n, "n_common_phi": sr.n_common})
    macro = pd.DataFrame(macro_rows)
    # Machine-precision identity audit.
    check = all_results.copy()
    check["decomposition_error_abs"] = check.decomposition_error.abs()
    checks = check[["decomposition_error_abs"]]

    all_results.to_csv(OUT / "scaling_all_results.csv", index=False, encoding="utf-8-sig")
    fixed_results.to_csv(OUT / "scaling_fixed_sample_results.csv", index=False, encoding="utf-8-sig")
    report_cmp.to_csv(OUT / "scaling_report_view_comparison.csv", index=False, encoding="utf-8-sig")
    activity_cmp.to_csv(OUT / "scaling_activity_comparison.csv", index=False, encoding="utf-8-sig")
    macro.to_csv(OUT / "macro_micro_stability_summary.csv", index=False, encoding="utf-8-sig")
    boots.to_csv(OUT / "bootstrap_scaling_results.csv", index=False, encoding="utf-8-sig")
    sample_comp.to_csv(OUT / "sample_composition.csv", index=False, encoding="utf-8-sig")
    checks.to_csv(OUT / "identity_checks_scaling.csv", index=False, encoding="utf-8-sig")
    dyn = all_results[all_results.sample_type.eq("dynamic")].copy()
    ans = dyn[["matrix_source", "crop", "direction", "activity_threshold", "n", "alphaV_primary", "alphaV_primary_ci_low", "alphaV_primary_ci_high", "positive_ci_upper_below_2", "alphaD", "beta_phi", "decomposition_error"]].copy()
    ans.to_csv(OUT / "scaling_answer_table.csv", index=False, encoding="utf-8-sig")
    print(f"Completed: {len(all_results)} dynamic rows, {len(fixed_results)} fixed rows, {len(boots)} bootstrap rows")


if __name__ == "__main__":
    main()
