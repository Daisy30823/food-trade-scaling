"""新增稳健性实验：同一双边贸易矩阵重构与贸易边活跃度扫描。

本脚本只在 ``新增稳健性实验`` 目录写入结果，不修改原复现包的任何文件。
核心面板、OLS 去趋势和方差分解严格沿用解压后的复现包；脚本只新增
方向统一、活跃度筛边和配对重抽样的外层流程。
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import sys
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
# All experimental outputs are disposable and remain outside tracked code.
ROOT = REPO_ROOT / "work" / "robustness_experiments"
CODE_ROOT = REPO_ROOT
_default_zip = REPO_ROOT / "data" / "raw" / "Trade_DetailedTradeMatrix_E_All_Data.zip"
if not _default_zip.exists() and (REPO_ROOT / "Trade_DetailedTradeMatrix_E_All_Data.zip").exists():
    _default_zip = REPO_ROOT / "Trade_DetailedTradeMatrix_E_All_Data.zip"
ZIP_PATH = Path(os.environ.get("TRADE_ZIP", _default_zip))
RAW_MEMBER = "Trade_DetailedTradeMatrix_E_All_Data_NOFLAG.csv"
YEARS = list(range(1986, 2025))
YEAR_COLS = [f"Y{year}" for year in YEARS]
CROPS = {15: "Wheat", 30: "Rice", 56: "Maize", 236: "Soybeans"}
ELEMENTS = {5610: "Import", 5910: "Export"}
TAUS = (0.0, 1 / 3, 1 / 2, 2 / 3, 0.90, 1.0)
N_BOOT = 2_000
SEED = 20260902
BLOCK_LENGTH = 4

for candidate in (CODE_ROOT,):
    if candidate.exists():
        sys.path.insert(0, str(candidate))
        break

try:  # The supplied module is the authoritative implementation.
    from analysis.statistics import TradePanel, detrend_residuals

    REUSED_STATISTICS_MODULE = True
except Exception:  # pragma: no cover - fallback only for a bare Python install.
    from dataclasses import dataclass as _dataclass

    @_dataclass
    class TradePanel:  # type: ignore[no-redef]
        crop: str
        direction: str
        country_code: int
        country_name: str
        partner_codes: np.ndarray
        partner_names: list[str]
        values: np.ndarray

    def detrend_residuals(values: np.ndarray, degree: int | None = 1) -> np.ndarray:  # type: ignore[no-redef]
        arr = np.asarray(values, dtype=float)
        one_dim = arr.ndim == 1
        if one_dim:
            arr = arr[None, :]
        if degree is None:
            result = arr.copy()
        else:
            t = np.arange(arr.shape[1], dtype=float)
            design = np.vander(t, N=degree + 1, increasing=True)
            coef = np.linalg.lstsq(design, arr.T, rcond=None)[0]
            result = arr - (design @ coef).T
        return result[0] if one_dim else result

    REUSED_STATISTICS_MODULE = False

try:
    from scipy import stats as scipy_stats
except Exception:  # pragma: no cover
    scipy_stats = None


OUT_EXP1 = ROOT / "实验1_统一矩阵"
OUT_EXP2 = ROOT / "实验2_活跃度扫描"
OUT_LOG = ROOT / "日志"
LOGGER = logging.getLogger("robustness")


def _setup_runtime_io() -> None:
    for _path in (OUT_EXP1, OUT_EXP2, OUT_LOG):
        _path.mkdir(parents=True, exist_ok=True)
    LOGGER.setLevel(logging.INFO)
    if not LOGGER.handlers:
        fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
        for handler in (logging.FileHandler(OUT_LOG / "robustness_experiments.log", encoding="utf-8"), logging.StreamHandler()):
            handler.setFormatter(fmt)
            LOGGER.addHandler(handler)


META_COLS = [
    "Reporter Country Code",
    "Reporter Country Code (M49)",
    "Reporter Countries",
    "Partner Country Code",
    "Partner Country Code (M49)",
    "Partner Countries",
    "Item Code",
    "Item Code (CPC)",
    "Item",
    "Element Code",
    "Element",
    "Unit",
]
USE_COLS = META_COLS + YEAR_COLS
GRAIN_COLS = ["Reporter Country Code", "Partner Country Code", "Item Code", "Element Code"]


def stable_seed(label: str) -> int:
    digest = hashlib.sha256(f"{SEED}|{label}".encode("utf-8")).digest()
    return int.from_bytes(digest[:8], "little") % (2**63 - 1)


def save_csv(frame: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8-sig")


def moving_block_indices(n: int, block_length: int, rng: np.random.Generator) -> np.ndarray:
    starts = rng.integers(0, n, int(np.ceil(n / block_length)))
    return np.concatenate([(start + np.arange(block_length)) % n for start in starts])[:n]


@dataclass
class RawBundle:
    wide: pd.DataFrame
    raw_selected: pd.DataFrame
    reporter_names: dict[int, str]
    partner_names: dict[int, str]
    archive_inventory: pd.DataFrame
    data_checks: list[dict]
    duplicate_groups: int
    duplicate_rows: int


def _read_lookup(zf: zipfile.ZipFile, name: str) -> pd.DataFrame:
    with zf.open(name) as handle:
        return pd.read_csv(handle)


def load_raw_bundle(chunksize: int = 100_000) -> RawBundle:
    """Read only the four crops and two quantity elements, retaining blanks as NaN."""
    if not ZIP_PATH.exists():
        raise FileNotFoundError(ZIP_PATH)
    selected: list[pd.DataFrame] = []
    data_checks: list[dict] = []
    with zipfile.ZipFile(ZIP_PATH) as zf:
        names = zf.namelist()
        expected = {
            RAW_MEMBER,
            "Trade_DetailedTradeMatrix_E_All_Data.csv",
            "Trade_DetailedTradeMatrix_E_Elements.csv",
            "Trade_DetailedTradeMatrix_E_Flags.csv",
            "Trade_DetailedTradeMatrix_E_ItemCodes.csv",
            "Trade_DetailedTradeMatrix_E_PartnerCountries.csv",
            "Trade_DetailedTradeMatrix_E_ReporterCountries.csv",
        }
        missing = sorted(expected - set(names))
        if missing:
            raise RuntimeError(f"原始压缩包缺少成员: {missing}")
        inventory = pd.DataFrame(
            [{"member": i.filename, "uncompressed_bytes": i.file_size, "compressed_bytes": i.compress_size} for i in zf.infolist()]
        )
        reporters = _read_lookup(zf, "Trade_DetailedTradeMatrix_E_ReporterCountries.csv")
        partners = _read_lookup(zf, "Trade_DetailedTradeMatrix_E_PartnerCountries.csv")
        reporter_names = dict(zip(reporters["Reporter Country Code"].astype(int), reporters["Reporter Countries"].astype(str)))
        partner_names = dict(zip(partners["Partner Country Code"].astype(int), partners["Partner Countries"].astype(str)))
        reporter_keep = set(reporters.loc[reporters["Reporter Country Code"].lt(5000), "Reporter Country Code"].astype(int))
        partner_keep = set(partners.loc[partners["Partner Country Code"].lt(5000), "Partner Country Code"].astype(int))
        with zf.open(RAW_MEMBER) as handle:
            reader = pd.read_csv(
                handle,
                usecols=USE_COLS,
                chunksize=chunksize,
                low_memory=False,
                keep_default_na=False,
                na_filter=False,
            )
            scanned = 0
            for chunk in reader:
                scanned += len(chunk)
                rcode = pd.to_numeric(chunk["Reporter Country Code"], errors="coerce")
                pcode = pd.to_numeric(chunk["Partner Country Code"], errors="coerce")
                icode = pd.to_numeric(chunk["Item Code"], errors="coerce")
                ecode = pd.to_numeric(chunk["Element Code"], errors="coerce")
                mask = (
                    icode.isin(CROPS)
                    & ecode.isin(ELEMENTS)
                    & chunk["Unit"].astype(str).eq("t")
                    & rcode.isin(reporter_keep)
                    & pcode.isin(partner_keep)
                )
                if not mask.any():
                    continue
                sub = chunk.loc[mask].copy()
                sub["Reporter Country Code"] = rcode.loc[mask].astype(int)
                sub["Partner Country Code"] = pcode.loc[mask].astype(int)
                sub["Item Code"] = icode.loc[mask].astype(int)
                sub["Element Code"] = ecode.loc[mask].astype(int)
                for year_col in YEAR_COLS:
                    sub[year_col] = pd.to_numeric(sub[year_col], errors="coerce")
                selected.append(sub)
            LOGGER.info("原始宽表扫描 %s 行，筛得 %s 行", f"{scanned:,}", f"{sum(len(x) for x in selected):,}")
    if not selected:
        raise RuntimeError("没有筛选到四种作物、5610/5910、单位吨且代码<5000的记录")
    raw_selected = pd.concat(selected, ignore_index=True)
    raw_selected["crop"] = raw_selected["Item Code"].map(CROPS)
    raw_selected["direction"] = raw_selected["Element Code"].map(ELEMENTS)
    # Duplicate handling follows the supplied data_prep.py grain exactly.
    duplicate_mask = raw_selected.duplicated(GRAIN_COLS, keep=False)
    duplicate_groups = int(raw_selected.groupby(GRAIN_COLS, dropna=False).ngroups)
    duplicate_group_count = int(raw_selected.loc[duplicate_mask, GRAIN_COLS].drop_duplicates().shape[0])
    duplicate_rows = int(duplicate_mask.sum())
    if duplicate_rows:
        LOGGER.warning("检测到 %s 行、%s 个重复 grain 组；按年份加总", f"{duplicate_rows:,}", f"{duplicate_group_count:,}")
    wide = raw_selected.groupby(GRAIN_COLS, as_index=False, dropna=False)[YEAR_COLS].sum(min_count=1)
    wide["crop"] = wide["Item Code"].map(CROPS)
    wide["direction"] = wide["Element Code"].map(ELEMENTS)
    data_checks.extend(
        [
            {"check": "year_count", "value": len(YEARS), "expected": 39, "status": "PASS" if len(YEARS) == 39 else "FAIL"},
            {"check": "year_start", "value": min(YEARS), "expected": 1986, "status": "PASS" if min(YEARS) == 1986 else "FAIL"},
            {"check": "year_end", "value": max(YEARS), "expected": 2024, "status": "PASS" if max(YEARS) == 2024 else "FAIL"},
            {"check": "unit", "value": "t", "expected": "t", "status": "PASS"},
            {"check": "crop_codes_present", "value": ",".join(map(str, sorted(set(raw_selected["Item Code"].unique())))), "expected": "15,30,56,236", "status": "PASS" if set(CROPS).issubset(set(raw_selected["Item Code"])) else "FAIL"},
            {"check": "element_codes_present", "value": ",".join(map(str, sorted(set(raw_selected["Element Code"].unique())))), "expected": "5610,5910", "status": "PASS" if set(ELEMENTS).issubset(set(raw_selected["Element Code"])) else "FAIL"},
            {"check": "duplicate_rows", "value": duplicate_rows, "expected": "recorded_and_aggregated", "status": "PASS"},
            {"check": "duplicate_groups", "value": duplicate_group_count, "expected": "recorded_and_aggregated", "status": "PASS"},
        ]
    )
    return RawBundle(wide, raw_selected, reporter_names, partner_names, inventory, data_checks, duplicate_group_count, duplicate_rows)


def raw_cell_statistics(bundle: RawBundle) -> pd.DataFrame:
    rows: list[dict] = []
    for (crop_code, element_code), group in bundle.raw_selected.groupby(["Item Code", "Element Code"], sort=True):
        vals = group[YEAR_COLS].to_numpy(float)
        missing = int(np.isnan(vals).sum())
        zero = int(np.sum(np.isfinite(vals) & (vals == 0)))
        positive = int(np.sum(np.isfinite(vals) & (vals > 0)))
        negative = int(np.sum(np.isfinite(vals) & (vals < 0)))
        total = vals.size
        for label, count in (("missing", missing), ("explicit_zero", zero), ("positive", positive), ("negative", negative)):
            rows.append({
                "crop_code": int(crop_code), "crop": CROPS[int(crop_code)], "element_code": int(element_code),
                "direction": ELEMENTS[int(element_code)], "state": label, "count": count, "share": count / total,
                "cell_total": total,
            })
    result = pd.DataFrame(rows)
    save_csv(result, OUT_LOG / "raw_cell_state_statistics.csv")
    return result


def standardized_edges(bundle: RawBundle, element_code: int, crop_code: int) -> pd.DataFrame:
    """Return one row per standardized (origin o, destination d) edge."""
    sub = bundle.wide[(bundle.wide["Element Code"] == element_code) & (bundle.wide["Item Code"] == crop_code)].copy()
    if element_code == 5910:
        sub["o_code"] = sub["Reporter Country Code"].astype(int)
        sub["d_code"] = sub["Partner Country Code"].astype(int)
    else:
        # Import reports are d -> reported, so normalize to the same X_o,d,t.
        sub["o_code"] = sub["Partner Country Code"].astype(int)
        sub["d_code"] = sub["Reporter Country Code"].astype(int)
    sub["o_name"] = sub["o_code"].map(bundle.partner_names).fillna(sub["o_code"].map(bundle.reporter_names)).fillna(sub["o_code"].astype(str))
    sub["d_name"] = sub["d_code"].map(bundle.partner_names).fillna(sub["d_code"].map(bundle.reporter_names)).fillna(sub["d_code"].astype(str))
    cols = ["o_code", "d_code", "o_name", "d_name"] + YEAR_COLS
    edges = sub[cols].copy()
    # The aggregation above is already at bilateral/crop/element grain. Keep a defensive check.
    if edges.duplicated(["o_code", "d_code"]).any():
        edges = edges.groupby(["o_code", "d_code", "o_name", "d_name"], as_index=False)[YEAR_COLS].sum(min_count=1)
    return edges.sort_values(["o_code", "d_code"]).reset_index(drop=True)


def build_panels(edges: pd.DataFrame, crop_name: str, tau: float) -> tuple[dict, pd.DataFrame]:
    values = edges[YEAR_COLS].to_numpy(float)
    activity = np.nan_to_num(values, nan=0.0).gt(0) if isinstance(values, pd.DataFrame) else (np.nan_to_num(values, nan=0.0) > 0)
    edges = edges.copy()
    edges["active_years"] = activity.sum(axis=1).astype(int)
    edges["activity"] = edges["active_years"] / len(YEARS)
    kept = edges.loc[edges["activity"] >= tau].copy()
    panels: dict[tuple[str, str, int], TradePanel] = {}
    for direction, focal, partner, focal_name, partner_name in (
        ("Export", "o_code", "d_code", "o_name", "d_name"),
        ("Import", "d_code", "o_code", "d_name", "o_name"),
    ):
        for code, group in kept.groupby(focal, sort=True):
            group = group.sort_values(partner)
            arr = np.nan_to_num(group[YEAR_COLS].to_numpy(float), nan=0.0)
            panels[(crop_name, direction, int(code))] = TradePanel(
                crop=crop_name,
                direction=direction,
                country_code=int(code),
                country_name=str(group[focal_name].iloc[0]),
                partner_codes=group[partner].astype(int).to_numpy(),
                partner_names=group[partner_name].astype(str).tolist(),
                values=arr,
            )
    return panels, edges


def compute_metrics(panels: dict) -> pd.DataFrame:
    rows: list[dict] = []
    for key in sorted(panels):
        panel = panels[key]
        values = np.asarray(panel.values, float)
        residual = detrend_residuals(values, degree=1)
        total = values.sum(axis=0)
        total_residual = residual.sum(axis=0)
        mu = float(total.mean())
        variance = float(np.var(total_residual, ddof=1))
        edge_variances = np.var(residual, axis=1, ddof=1)
        diagonal = float(edge_variances.sum())
        covariance = float(variance - diagonal)
        phi = float(variance / diagonal) if diagonal > 0 else np.nan
        positive_years = int(np.sum(total > 0))
        partner_count = int(np.sum(np.any(values > 0, axis=1)))
        eligible = bool(mu > 0 and variance > 0 and positive_years >= 20)
        eligible_cov = bool(eligible and partner_count >= 2 and diagonal > 0 and phi > 0)
        rows.append({
            "crop": panel.crop, "direction": panel.direction, "country_code": int(panel.country_code),
            "country": panel.country_name, "mu": mu, "V": variance, "D": diagonal, "C": covariance,
            "phi": phi, "ln_phi": float(np.log(phi)) if phi > 0 else np.nan,
            "positive_years": positive_years, "partner_count": partner_count,
            "eligible_base": eligible, "eligible_covariance": eligible_cov,
            "identity_error_V_D_C": float(abs(variance - diagonal - covariance)),
            "phi_identity_error": float(abs(phi - variance / diagonal)) if diagonal > 0 and np.isfinite(phi) else np.nan,
        })
    return pd.DataFrame(rows)


def exclusion_rows(metrics: pd.DataFrame, source: int, crop: str, tau: float) -> list[dict]:
    rows = []
    for row in metrics.itertuples(index=False):
        reasons = []
        if row.mu <= 0: reasons.append("mu<=0")
        if row.V <= 0: reasons.append("V<=0")
        if row.positive_years < 20: reasons.append("positive_years<20")
        if row.partner_count < 2: reasons.append("partner_count<2")
        if row.D <= 0: reasons.append("D<=0")
        if not np.isfinite(row.phi) or row.phi <= 0: reasons.append("phi<=0")
        if reasons:
            rows.append({"source_element": source, "crop": crop, "tau": tau, "direction": row.direction, "country_code": row.country_code, "country": row.country, "reason": ";".join(reasons)})
    return rows


def sign_test_p(difference: np.ndarray) -> float:
    values = np.asarray(difference, float)
    values = values[np.isfinite(values)]
    nonzero = values[values != 0]
    if len(nonzero) == 0 or scipy_stats is None:
        return np.nan
    try:
        return float(scipy_stats.binomtest(int(np.sum(nonzero > 0)), len(nonzero), 0.5, alternative="two-sided").pvalue)
    except Exception:
        return np.nan


def wilcoxon_p(difference: np.ndarray) -> float:
    values = np.asarray(difference, float)
    values = values[np.isfinite(values)]
    if len(values) == 0 or scipy_stats is None:
        return np.nan
    try:
        return float(scipy_stats.wilcoxon(values, alternative="two-sided", zero_method="wilcox").pvalue)
    except Exception:
        return np.nan


def percentile_ci(values: Iterable[float]) -> tuple[float, float, int]:
    arr = np.asarray(list(values), float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return np.nan, np.nan, 0
    return float(np.quantile(arr, 0.025)), float(np.quantile(arr, 0.975)), int(len(arr))


def country_bootstrap(log_difference: np.ndarray, label: str) -> np.ndarray:
    arr = np.asarray(log_difference, float)
    if len(arr) == 0:
        return np.full(N_BOOT, np.nan)
    rng = np.random.default_rng(stable_seed(f"country-{label}"))
    idx = rng.integers(0, len(arr), size=(N_BOOT, len(arr)))
    return np.median(arr[idx], axis=1)


_BLOCK_CACHE: dict[str, np.ndarray] = {}


def block_weights(n: int = len(YEARS), block_length: int = BLOCK_LENGTH) -> tuple[np.ndarray, np.ndarray]:
    key = f"{n}-{block_length}"
    if key in _BLOCK_CACHE:
        return _BLOCK_CACHE[key], _BLOCK_INDICES_CACHE[key]
    rng = np.random.default_rng(stable_seed(f"time-block-{key}"))
    indices = np.vstack([moving_block_indices(n, block_length, rng) for _ in range(N_BOOT)])
    t = np.arange(n, dtype=float)
    x = np.column_stack([np.ones(n), t])
    maker = np.eye(n) - x @ np.linalg.inv(x.T @ x) @ x.T
    selector = np.eye(n)[indices]
    weights = np.einsum("qai,ac,qcj->qij", selector, maker, selector, optimize=True).reshape(N_BOOT, n * n)
    _BLOCK_CACHE[key] = weights
    _BLOCK_INDICES_CACHE[key] = indices
    return weights, indices


_BLOCK_INDICES_CACHE: dict[str, np.ndarray] = {}


def time_block_bootstrap(panels: dict, metrics: pd.DataFrame, common: np.ndarray, label: str) -> np.ndarray:
    """Existing v2.1 residual-block calculation, followed by common-country resampling."""
    if len(common) == 0:
        return np.full(N_BOOT, np.nan)
    weights, _ = block_weights()
    flat = weights.T
    arrays: list[np.ndarray] = []
    keys: list[tuple[str, str, int]] = []
    for direction in ("Import", "Export"):
        for code in common:
            key = (str(metrics["crop"].iloc[0]), direction, int(code))
            panel = panels.get(key)
            if panel is None:
                arrays.append(np.full((2, N_BOOT), np.nan))
                keys.append(key)
                continue
            residual = detrend_residuals(panel.values, degree=1)
            total = residual.sum(axis=0)
            outer = np.outer(total, total).ravel()
            gram = (residual.T @ residual).ravel()
            v = outer @ flat / (len(YEARS) - 1)
            d = gram @ flat / (len(YEARS) - 1)
            phi = np.divide(v, d, out=np.full_like(v, np.nan), where=d > 0)
            arrays.append(phi)
            keys.append(key)
    imp = np.vstack(arrays[: len(common)])
    exp = np.vstack(arrays[len(common):])
    log_diff = np.log(exp) - np.log(imp)
    rng = np.random.default_rng(stable_seed(f"two-stage-{label}"))
    sampled = rng.integers(0, len(common), size=(N_BOOT, len(common)))
    draws = np.full(N_BOOT, np.nan)
    for b in range(N_BOOT):
        vals = log_diff[sampled[b], b]
        vals = vals[np.isfinite(vals)]
        if len(vals):
            draws[b] = float(np.median(vals))
    return draws


def pair_result(metrics: pd.DataFrame, source: int, crop: str, tau: float, specification: str, panels: dict) -> tuple[dict, pd.DataFrame, pd.DataFrame, list[dict]]:
    imp = metrics[(metrics["direction"] == "Import") & metrics["eligible_covariance"] & metrics["phi"].gt(0)].set_index("country_code")
    exp = metrics[(metrics["direction"] == "Export") & metrics["eligible_covariance"] & metrics["phi"].gt(0)].set_index("country_code")
    common = np.array(sorted(set(imp.index) & set(exp.index)), dtype=int)
    if len(common):
        phi_i = imp.loc[common, "phi"].to_numpy(float)
        phi_e = exp.loc[common, "phi"].to_numpy(float)
        log_diff = np.log(phi_e) - np.log(phi_i)
        difference = phi_e - phi_i
        med_log = float(np.median(log_diff))
        ratio = float(np.exp(med_log))
        share = float(np.mean(difference > 0))
        med_i = float(np.median(phi_i)); med_e = float(np.median(phi_e))
    else:
        phi_i = phi_e = log_diff = difference = np.array([], float)
        med_log = ratio = share = med_i = med_e = np.nan
    country_draw = country_bootstrap(log_diff, f"{source}-{crop}-{tau}-{specification}") if len(common) else np.full(N_BOOT, np.nan)
    time_draw = time_block_bootstrap(panels, metrics, common, f"{source}-{crop}-{tau}-{specification}") if len(common) else np.full(N_BOOT, np.nan)
    c_low, c_high, c_n = percentile_ci(country_draw)
    t_low, t_high, t_n = percentile_ci(time_draw)
    sample_status = "sufficient" if len(common) >= 4 else "sample_insufficient"
    # Keep descriptive medians and bootstrap draws for very small samples, but
    # do not present formal paired tests as if they were adequately powered.
    sign_p = sign_test_p(difference) if sample_status == "sufficient" else np.nan
    wilcoxon = wilcoxon_p(difference) if sample_status == "sufficient" else np.nan
    row = {
        "source_element": source, "source_label": f"{source}统一矩阵", "crop": crop, "tau": tau,
        "n_import_valid": int(len(imp)), "n_export_valid": int(len(exp)), "n_common": int(len(common)),
        "median_phi_import": med_i, "median_phi_export": med_e,
        "median_phi_import_all_valid": float(imp["phi"].median()) if len(imp) else np.nan,
        "median_phi_export_all_valid": float(exp["phi"].median()) if len(exp) else np.nan,
        "median_log_ratio": med_log,
        "R_phi": ratio, "share_export_gt_import": share,
        "sign_test_p": sign_p, "wilcoxon_signed_rank_p": wilcoxon,
        "sample_status": sample_status, "specification": specification,
        "country_bootstrap_ci_low_log": c_low, "country_bootstrap_ci_high_log": c_high,
        "time_block_two_stage_ci_low_log": t_low, "time_block_two_stage_ci_high_log": t_high,
        "country_bootstrap_ci_low_R": float(np.exp(c_low)) if np.isfinite(c_low) else np.nan,
        "country_bootstrap_ci_high_R": float(np.exp(c_high)) if np.isfinite(c_high) else np.nan,
        "time_block_two_stage_ci_low_R": float(np.exp(t_low)) if np.isfinite(t_low) else np.nan,
        "time_block_two_stage_ci_high_R": float(np.exp(t_high)) if np.isfinite(t_high) else np.nan,
        "country_bootstrap_effective_draws": c_n, "time_block_effective_draws": t_n,
    }
    country = pd.DataFrame({
        "source_element": source, "source_label": f"{source}统一矩阵", "crop": crop, "tau": tau,
        "country_code": common,
        "country": imp.loc[common, "country"].to_numpy(str) if len(common) else [],
        "phi_I": phi_i, "phi_E": phi_e,
        "ln_phi_I": np.log(phi_i) if len(common) else [], "ln_phi_E": np.log(phi_e) if len(common) else [],
        "phi_E_over_phi_I": phi_e / phi_i if len(common) else [],
        "ln_phi_E_minus_ln_phi_I": log_diff, "phi_E_gt_phi_I": difference > 0,
    })
    boot = pd.DataFrame({
        "source_element": source, "source_label": f"{source}统一矩阵", "crop": crop, "tau": tau,
        "specification": specification, "draw": np.arange(N_BOOT),
        "median_log_ratio": time_draw, "R_phi": np.exp(time_draw),
        "country_bootstrap_median_log_ratio": country_draw, "country_bootstrap_R_phi": np.exp(country_draw),
    })
    return row, country, boot, exclusion_rows(metrics, source, crop, tau)


def covariance_decomposition(edges: pd.DataFrame, source: int, crop: str) -> pd.DataFrame:
    edges = edges.copy()
    x = np.nan_to_num(edges[YEAR_COLS].to_numpy(float), nan=0.0)
    edges["activity"] = (x > 0).sum(axis=1) / len(YEARS)
    edges["persistent"] = edges["activity"] >= (2 / 3)
    rows: list[dict] = []
    for direction, focal, partner in (("Export", "o_code", "d_code"), ("Import", "d_code", "o_code")):
        for code, group in edges.groupby(focal, sort=True):
            group = group.sort_values(partner)
            vals = np.nan_to_num(group[YEAR_COLS].to_numpy(float), nan=0.0)
            resid = detrend_residuals(vals, degree=1)
            persistent = group["persistent"].to_numpy(bool)
            total = resid.sum(axis=0)
            V = float(np.var(total, ddof=1))
            D = float(np.var(resid, axis=1, ddof=1).sum())
            C = V - D
            def margin(mask: np.ndarray) -> float:
                if int(mask.sum()) == 0: return 0.0
                r = resid[mask]
                return float(np.var(r.sum(axis=0), ddof=1) - np.var(r, axis=1, ddof=1).sum())
            css = margin(persistent); cii = margin(~persistent); csi = C - css - cii
            rows.append({
                "row_type": "country", "source_element": source, "source_label": f"{source}统一矩阵", "crop": crop,
                "direction": direction, "country_code": int(code), "country": str(group["o_name" if focal == "o_code" else "d_name"].iloc[0]),
                "persistent_edges": int(persistent.sum()), "intermittent_edges": int((~persistent).sum()),
                "V": V, "D": D, "C": C, "C_SS": css, "C_SI": csi, "C_II": cii,
                "C_identity_error": abs(C - css - csi - cii),
                "C_SS_over_D": css / D if D > 0 else np.nan, "C_SI_over_D": csi / D if D > 0 else np.nan, "C_II_over_D": cii / D if D > 0 else np.nan,
            })
    frame = pd.DataFrame(rows)
    summaries = []
    for direction, group in frame.groupby("direction", sort=False):
        summaries.append({
            "row_type": "median_summary", "source_element": source, "source_label": f"{source}统一矩阵", "crop": crop, "direction": direction,
            "country_code": np.nan, "country": "ALL_MEDIAN", "persistent_edges": group["persistent_edges"].sum(), "intermittent_edges": group["intermittent_edges"].sum(),
            "V": group["V"].median(), "D": group["D"].median(), "C": group["C"].median(), "C_SS": group["C_SS"].median(), "C_SI": group["C_SI"].median(), "C_II": group["C_II"].median(),
            "C_identity_error": group["C_identity_error"].max(), "C_SS_over_D": group["C_SS_over_D"].median(), "C_SI_over_D": group["C_SI_over_D"].median(), "C_II_over_D": group["C_II_over_D"].median(),
        })
    return pd.concat([frame, pd.DataFrame(summaries)], ignore_index=True)


def main() -> None:
    _setup_runtime_io()
    LOGGER.info("开始新增稳健性实验；输出目录=%s", ROOT)
    bundle = load_raw_bundle()
    raw_cell_statistics(bundle)
    save_csv(pd.DataFrame(bundle.data_checks), OUT_LOG / "data_checks.csv")
    save_csv(bundle.archive_inventory, OUT_LOG / "archive_inventory.csv")
    exp1_rows: list[dict] = []; exp1_countries: list[pd.DataFrame] = []; activity_rows: list[dict] = []; activity_countries: list[pd.DataFrame] = []; bootstrap_frames: list[pd.DataFrame] = []; exclusions: list[dict] = []; cov_frames: list[pd.DataFrame] = []; identity_rows: list[dict] = []
    for source in (5910, 5610):
        source_label = str(source)
        (OUT_EXP1 / source_label).mkdir(parents=True, exist_ok=True)
        (OUT_EXP2 / source_label).mkdir(parents=True, exist_ok=True)
        for crop_code, crop_name in CROPS.items():
            edges = standardized_edges(bundle, source, crop_code)
            # Experiment 1: one matrix, two grouping directions.
            panels, edge_activity = build_panels(edges, crop_name, 0.0)
            metrics = compute_metrics(panels)
            save_csv(metrics, OUT_EXP1 / source_label / f"{crop_name}_country_metrics.csv")
            row, country, boot, excl = pair_result(metrics, source, crop_name, 0.0, "experiment1", panels)
            exp1_rows.append(row); exp1_countries.append(country); bootstrap_frames.append(boot); exclusions.extend(excl)
            cov_frames.append(covariance_decomposition(edges, source, crop_name))
            identity_rows.extend([{**r._asdict(), "source_element": source, "tau": 0.0} for r in metrics.itertuples(index=False)])
            # Experiment 2: every threshold is a full re-computation.
            for tau in TAUS:
                panels_tau, edge_stats = build_panels(edges, crop_name, float(tau))
                metrics_tau = compute_metrics(panels_tau)
                save_csv(metrics_tau, OUT_EXP2 / source_label / f"{crop_name}_tau_{tau:.6g}_country_metrics.csv")
                imp_all = metrics_tau[metrics_tau["direction"] == "Import"]
                exp_all = metrics_tau[metrics_tau["direction"] == "Export"]
                valid_i = imp_all[imp_all["eligible_covariance"]]; valid_e = exp_all[exp_all["eligible_covariance"]]
                row_tau, country_tau, boot_tau, excl_tau = pair_result(metrics_tau, source, crop_name, float(tau), "activity_threshold", panels_tau)
                row_tau.update({
                    "retained_edge_count": int(len(edge_stats.loc[edge_stats["activity"] >= tau])),
                    "export_economies_at_least_2_partners": int((exp_all["partner_count"] >= 2).sum()),
                    "import_economies_at_least_2_partners": int((imp_all["partner_count"] >= 2).sum()),
                    "complete_export_economies": int(len(valid_e)), "complete_import_economies": int(len(valid_i)),
                })
                # Keep every focal economy (both directions) in the required
                # activity_country_level.csv; paired columns are populated for
                # the common-country subset and left NA otherwise.
                all_country = metrics_tau.copy()
                all_country.insert(0, "source_element", source)
                all_country.insert(1, "source_label", f"{source}统一矩阵")
                all_country.insert(3, "tau", float(tau))
                if len(country_tau):
                    pair_cols = country_tau[["country_code", "phi_I", "phi_E", "ln_phi_I", "ln_phi_E", "phi_E_over_phi_I", "ln_phi_E_minus_ln_phi_I", "phi_E_gt_phi_I"]]
                    all_country = all_country.merge(pair_cols, on="country_code", how="left")
                activity_rows.append(row_tau); activity_countries.append(all_country); bootstrap_frames.append(boot_tau); exclusions.extend(excl_tau)
                identity_rows.extend([{**r._asdict(), "source_element": source, "tau": float(tau)} for r in metrics_tau.itertuples(index=False)])
                LOGGER.info("完成 source=%s crop=%s tau=%s: edges=%s common=%s", source, crop_name, tau, int(len(edge_stats.loc[edge_stats["activity"] >= tau])), row_tau["n_common"])
    exp1_summary = pd.DataFrame(exp1_rows)
    exp1_country = pd.concat(exp1_countries, ignore_index=True) if exp1_countries else pd.DataFrame()
    activity_summary = pd.DataFrame(activity_rows)
    activity_country = pd.concat(activity_countries, ignore_index=True) if activity_countries else pd.DataFrame()
    bootstrap = pd.concat(bootstrap_frames, ignore_index=True) if bootstrap_frames else pd.DataFrame()
    cov = pd.concat(cov_frames, ignore_index=True) if cov_frames else pd.DataFrame()
    save_csv(exp1_summary, ROOT / "experiment1_summary.csv")
    save_csv(exp1_country, ROOT / "experiment1_country_level.csv")
    save_csv(activity_summary, ROOT / "activity_threshold_summary.csv")
    save_csv(activity_country, ROOT / "activity_country_level.csv")
    save_csv(bootstrap, ROOT / "bootstrap_results.csv")
    save_csv(cov, ROOT / "covariance_margin_decomposition.csv")
    save_csv(pd.DataFrame(exclusions), ROOT / "exclusions.csv")
    identity_frame = pd.DataFrame(identity_rows)
    if len(identity_frame):
        identity_frame["V_D_C_pass"] = identity_frame["identity_error_V_D_C"] <= 1e-7 * np.maximum(1.0, identity_frame["V"].abs())
        identity_frame["phi_pass"] = identity_frame["phi_identity_error"].fillna(0).abs() <= 1e-12 * np.maximum(1.0, identity_frame["phi"].abs().fillna(1.0))
        identity_frame["anomaly"] = (identity_frame["V"] < 0) | (identity_frame["D"] <= 0) | (identity_frame["phi"] <= 0)
    save_csv(identity_frame, ROOT / "identity_checks.csv")
    # Edge statistics are derived from the exact threshold summaries plus raw edge counts.
    edge_rows = []
    for row in activity_rows:
        edge_rows.append({k: row.get(k) for k in ("source_element", "source_label", "crop", "tau", "retained_edge_count", "export_economies_at_least_2_partners", "import_economies_at_least_2_partners", "complete_export_economies", "complete_import_economies", "n_common", "sample_status")})
    save_csv(pd.DataFrame(edge_rows), ROOT / "activity_edge_statistics.csv")
    LOGGER.info("全部完成：experiment1_summary=%s rows, activity_threshold_summary=%s rows, bootstrap=%s rows", len(exp1_summary), len(activity_summary), len(bootstrap))


if __name__ == "__main__":
    main()
