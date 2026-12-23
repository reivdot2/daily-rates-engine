#!/usr/bin/env python3
"""
ust_yield_forecast_engine.py
미국 국채 수익률 곡선 하이브리드 예측 엔진 (v1.1)
- Layer 1A: Rolling 60M FADNS (Diebold-Li DNS + Macro PCA + VAR(1))
- Layer 1B: Macro Regime-Switching Weighting (High-Rate vs ZLB)
- Layer 1C: Direct Multi-Output Random Forest (Lagged Macro + Policy Spreads)
- Layer 1D: Distributionally Robust Forecast Combination (DRO: Ridge-MV + Tail ES)
- Layer 1E: Structural Overlay (Duration Supply Offset + Auto SEP Staleness)

필요 패키지: pip install numpy pandas scikit-learn scipy requests
"""

from __future__ import annotations
import io
import warnings
from datetime import datetime, timedelta, timezone
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd
import requests
from scipy.optimize import minimize
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")

# =============================================================================
# 1. 설정 (만기, FRED 시계열, 하이퍼파라미터)
# =============================================================================
YIELD_SERIES: Dict[str, Tuple[str, float]] = {
    "3M": ("DGS3MO", 3.0),
    "6M": ("DGS6MO", 6.0),
    "1Y": ("DGS1", 12.0),
    "2Y": ("DGS2", 24.0),
    "3Y": ("DGS3", 36.0),
    "5Y": ("DGS5", 60.0),
    "7Y": ("DGS7", 84.0),
    "10Y": ("DGS10", 120.0),
    "20Y": ("DGS20", 240.0),
    "30Y": ("DGS30", 360.0),
}

# 핵심 거시 변수 (학습용)
MACRO_SERIES: Dict[str, str] = {
    "FFR": "FEDFUNDS",       # 월평균 연방기금금리 (학습/정권 판별용)
    "CPI": "CPIAUCSL",       # 소비자물가지수
    "CORE_PCE": "PCEPILFE",  # 근원 PCE 물가지수
    "INDPRO": "INDPRO",      # 산업생산지수
    "TCU": "TCU",            # 제조업 가동률
    "UNRATE": "UNRATE",      # 실업률
    "PAYEMS": "PAYEMS",      # 비농업 고용
    "BAA10Y": "BAA10Y",      # Baa 신용 스프레드
    "NFCI": "NFCI",          # 시카고연준 금융여건지수
    "TIPS10Y": "DFII10",     # 10년 TIPS 실질금리
    "BEI10Y": "T10YIE",      # 10년 기대인플레이션
}

NS_LAMBDA = 0.0609           # Diebold-Li(2006) 표준 월간 감쇠 계수 (30개월 곡률 정점)
ROLLING_WINDOW = 60          # FADNS / RF 롤링 추정 윈도우 (60개월)
DRO_LOOKBACK = 24            # DRO 앙상블 오차 평가 윈도우 (24개월)
HORIZONS = [1, 3, 6, 12]     # 예측 시계 (개월)
MACRO_PUB_LAG = 2            # 발표 시차 방지 보수적 래그 (개월)

# 구조적 오프셋 파라미터 (분기 1회 FOMC SEP 발표 직후 아래 4개 값만 수동 갱신)
STRUCTURAL_CONFIG = {
    "last_sep_date": "2026-12-09",      # 마지막 FOMC SEP 발표일 (YYYY-MM-DD)
    "expected_debt_gdp_delta_pp": 1.5,  # 향후 1년 GDP 대비 부채 증가 가정치(%p)
    "cbo_tp_bp_per_pp": 2.8,            # CBO(2026): 부채/GDP +1%p당 10Y TP +2.8bp
    "sep_dot_median_1y": 4.60,          # 최신 FOMC SEP 1Y 후 점도표 중간값(%)
    "market_implied_1y": 4.35,          # 시장 내재(선물/FedWatch) 1Y 후 참고값(%)
}


# =============================================================================
# 2. FRED 데이터 로더 (API 키 불필요)
# =============================================================================
def fetch_fred_series(series_id: str, start: str = "1995-01-01") -> pd.Series:
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    resp = requests.get(url, timeout=20)
    resp.raise_for_status()
    df = pd.read_csv(io.StringIO(resp.text))
    date_col, val_col = df.columns[0], df.columns[1]
    df[date_col] = pd.to_datetime(df[date_col])
    df[val_col] = pd.to_numeric(df[val_col], errors="coerce")
    s = df.set_index(date_col)[val_col].dropna()
    return s[s.index >= start]


def fetch_fred_latest_obs(series_id: str) -> Optional[Tuple[str, float]]:
    """시차 없는 단일 시계열 최신 관측치(날짜, 값) 조회 (헤더 표시용)"""
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    try:
        resp = requests.get(url, timeout=15)
        if resp.status_code != 200:
            return None
        lines = resp.text.strip().splitlines()
        for line in reversed(lines[1:]):
            parts = line.split(",")
            if len(parts) >= 2 and parts[1].strip() not in ("", "."):
                return parts[0].strip(), float(parts[1].strip())
    except Exception:
        return None
    return None


def calc_weeks_since_sep(last_sep_date_str: str) -> Tuple[int, float]:
    """KST 기준 마지막 FOMC SEP 발표일 이후 경과 일수·주수 자동 계산"""
    sep_dt = datetime.strptime(last_sep_date_str, "%Y-%m-%d").date()
    today_kst = (datetime.now(timezone.utc) + timedelta(hours=9)).date()
    days = max(0, (today_kst - sep_dt).days)
    return days, round(days / 7.0, 1)


def load_market_dataset() -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    print("[1/5] FRED 수익률 곡선 및 거시 지표 수집 중...")
    daily_yields = {}
    for label, (sid, _) in YIELD_SERIES.items():
        daily_yields[label] = fetch_fred_series(sid)
    y_daily = pd.DataFrame(daily_yields).sort_index().ffill().dropna()

    macro_raw = {}
    for label, sid in MACRO_SERIES.items():
        macro_raw[label] = fetch_fred_series(sid)
    m_raw = pd.DataFrame(macro_raw).sort_index().ffill()

    # 월말 기준 리샘플링
    y_monthly = y_daily.resample("ME").last().dropna()
    m_monthly = m_raw.resample("ME").last().ffill()

    # 정상성 변환 (물가·생산·고용은 YoY %, 금리·스프레드·가동률은 레벨 유지)
    m_feat = pd.DataFrame(index=m_monthly.index)
    m_feat["FFR"] = m_monthly["FFR"]
    m_feat["CPI_YOY"] = m_monthly["CPI"].pct_change(12) * 100.0
    m_feat["PCE_YOY"] = m_monthly["CORE_PCE"].pct_change(12) * 100.0
    m_feat["INDPRO_YOY"] = m_monthly["INDPRO"].pct_change(12) * 100.0
    m_feat["TCU"] = m_monthly["TCU"]
    m_feat["UNRATE"] = m_monthly["UNRATE"]
    m_feat["UNRATE_CHG3M"] = m_monthly["UNRATE"].diff(3)
    m_feat["PAYEMS_YOY"] = m_monthly["PAYEMS"].pct_change(12) * 100.0
    m_feat["BAA10Y"] = m_monthly["BAA10Y"]
    m_feat["NFCI"] = m_monthly["NFCI"]
    m_feat["TIPS10Y"] = m_monthly["TIPS10Y"]
    m_feat["BEI10Y"] = m_monthly["BEI10Y"]

    # 발표 시차 적용 (미래 정보 유출 차단)
    m_feat = m_feat.shift(MACRO_PUB_LAG)

    # 정책금리 대비 국채 스프레드 추가 (단기·기울기 핵심 예측 변수)
    aligned_idx = y_monthly.index.intersection(m_feat.dropna().index)
    y_monthly = y_monthly.loc[aligned_idx]
    m_feat = m_feat.loc[aligned_idx]
    ffr_now = m_monthly["FFR"].reindex(aligned_idx).ffill()
    for tenor in ["6M", "1Y", "5Y", "10Y"]:
        m_feat[f"SPREAD_{tenor}_FFR"] = y_monthly[tenor] - ffr_now

    return y_daily, y_monthly, m_raw, m_feat.dropna()


# =============================================================================
# 3. 동적 넬슨-시겔(DNS) & 거시 정권 전환 FADNS 모델
# =============================================================================
def nelson_siegel_loadings(maturities: np.ndarray, lam: float = NS_LAMBDA) -> np.ndarray:
    l1 = np.ones_like(maturities, dtype=float)
    l2 = (1.0 - np.exp(-lam * maturities)) / (lam * maturities)
    l3 = l2 - np.exp(-lam * maturities)
    return np.column_stack([l1, l2, l3])


def extract_dns_factors(y_df: pd.DataFrame, lam: float = NS_LAMBDA) -> pd.DataFrame:
    mats = np.array([YIELD_SERIES[c][1] for c in y_df.columns])
    L = nelson_siegel_loadings(mats, lam)
    pinv_L = np.linalg.pinv(L)
    betas = y_df.values @ pinv_L.T
    return pd.DataFrame(betas, index=y_df.index, columns=["Level", "Slope", "Curvature"])


def detect_rate_regime(ffr_value: float) -> Tuple[str, float]:
    """
    Bie, Diebold, He & Li (2024/2025) 정권 전환 반영:
    - 고금리 정권(FFR >= 2.5%): 거시 변수 예측력 극대화 (가중치 1.0)
    - 전환 정권(1.0% <= FFR < 2.5%): 중간 가중치 (0.5)
    - 저금리/ZLB 정권(FFR < 1.0%): 거시 스패닝 단절 반영 (가중치 0.15)
    """
    if ffr_value >= 2.5:
        return "고금리 정권 (거시 민감도 높음)", 1.0
    if ffr_value >= 1.0:
        return "중립·전환 정권", 0.5
    return "저금리/ZLB 정권 (거시 스패닝 약화)", 0.15


def forecast_fadns_var(
    y_hist: pd.DataFrame,
    m_hist: pd.DataFrame,
    horizon: int,
    n_macro_pcs: int = 2,
    regime_macro_weight: float = 1.0,
) -> np.ndarray:
    """롤링 60개월 FADNS VAR(1) + Ridge 안정화 다단계 예측"""
    betas = extract_dns_factors(y_hist)
    scaler = StandardScaler()
    m_scaled = scaler.fit_transform(m_hist.values)
    pca = PCA(n_components=n_macro_pcs)
    pcs = pca.fit_transform(m_scaled) * regime_macro_weight

    X = np.hstack([betas.values, pcs])
    X_lag = X[:-1]
    X_cur = X[1:]
    Z = np.column_stack([np.ones(len(X_lag)), X_lag])
    reg = np.eye(Z.shape[1]) * 1e-2
    reg[0, 0] = 0.0
    B = np.linalg.solve(Z.T @ Z + reg, Z.T @ X_cur)
    c = B[0]
    Phi = B[1:].T

    state = X[-1].copy()
    for _ in range(horizon):
        state = c + Phi @ state

    mats = np.array([YIELD_SERIES[col][1] for col in y_hist.columns])
    L = nelson_siegel_loadings(mats)
    return L @ state[:3]


# =============================================================================
# 4. 다중출력 랜덤포레스트 (Direct-RF-X)
# =============================================================================
def forecast_direct_rf(
    y_hist: pd.DataFrame,
    m_hist: pd.DataFrame,
    horizon: int,
    seed: int = 42,
) -> Tuple[np.ndarray, pd.Series]:
    """비선형 거시+금리 특성 기반 직접 예측 랜덤포레스트"""
    feat = pd.concat([y_hist, m_hist], axis=1)
    target_diff = y_hist.shift(-horizon) - y_hist
    valid = target_diff.dropna().index
    X_train = feat.loc[valid].values
    Y_train = target_diff.loc[valid].values

    rf = RandomForestRegressor(
        n_estimators=150,
        max_depth=6,
        min_samples_leaf=4,
        max_features="sqrt",
        random_state=seed,
        n_jobs=-1,
    )
    rf.fit(X_train, Y_train)
    pred_diff = rf.predict(feat.iloc[[-1]].values)[0]
    pred_yield = y_hist.iloc[-1].values + pred_diff
    importances = pd.Series(rf.feature_importances_, index=feat.columns).sort_values(ascending=False)
    return pred_yield, importances


# =============================================================================
# 5. 분포 강건 앙상블 (DRO: Ridge Mean-Variance + Expected Shortfall)
# =============================================================================
def solve_dro_weights(errors: np.ndarray, ridge: float = 0.05, tail_alpha: float = 0.25) -> np.ndarray:
    """최근 W개월 오차 기준 꼬리손실(Expected Shortfall)과 정규화 분산 동시 최소화"""
    n_models = errors.shape[1]
    cov = np.cov(errors.T) + ridge * np.eye(n_models)

    def objective(w: np.ndarray) -> float:
        comb_err = errors @ w
        mse_term = float(w.T @ cov @ w + np.mean(comb_err) ** 2)
        abs_err = np.sort(np.abs(comb_err))
        k_tail = max(1, int(np.ceil(len(abs_err) * tail_alpha)))
        es_term = float(np.mean(abs_err[-k_tail:]) ** 2)
        return 0.6 * mse_term + 0.4 * es_term

    w0 = np.ones(n_models) / n_models
    bounds = [(0.0, 1.0)] * n_models
    cons = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    res = minimize(objective, w0, method="SLSQP", bounds=bounds, constraints=cons)
    return res.x if res.success else w0


def run_backtest_and_forecast(
    y_monthly: pd.DataFrame,
    m_feat: pd.DataFrame,
    current_policy_rate: float,
) -> Tuple[Dict[int, Dict], pd.Series, pd.Series]:
    """최근 24개월 롤링 백테스트로 DRO 최적 가중치 계산 및 최종 예측"""
    results: Dict[int, Dict] = {}
    top_features_all = pd.Series(dtype=float)
    top_macro_features = pd.Series(dtype=float)

    regime_name, regime_w = detect_rate_regime(current_policy_rate)
    print(f"[2/5] 현재 금리 정권 판정: {regime_name} (현재 정책금리={current_policy_rate:.2f}%, 거시가중={regime_w})")

    yield_cols = set(y_monthly.columns)

    for h in HORIZONS:
        print(f"[3/5] 예측 시계 h={h}M 롤링 백테스트 및 DRO 가중치 계산 중...")
        err_rw, err_fadns, err_rf = [], [], []
        n_total = len(y_monthly)
        start_idx = max(ROLLING_WINDOW + h + 2, n_total - DRO_LOOKBACK - h)

        idx_10y = list(y_monthly.columns).index("10Y")
        for t in range(start_idx, n_total - h):
            y_win = y_monthly.iloc[t - ROLLING_WINDOW : t + 1]
            m_win = m_feat.iloc[t - ROLLING_WINDOW : t + 1]
            actual_10y = y_monthly.iloc[t + h, idx_10y]

            p_rw = y_win.iloc[-1].values[idx_10y]
            _, r_w = detect_rate_regime(float(m_win["FFR"].iloc[-1]))
            p_fadns = forecast_fadns_var(y_win, m_win, h, regime_macro_weight=r_w)[idx_10y]
            p_rf, _ = forecast_direct_rf(y_win, m_win, h)
            p_rf_10y = p_rf[idx_10y]

            err_rw.append(actual_10y - p_rw)
            err_fadns.append(actual_10y - p_fadns)
            err_rf.append(actual_10y - p_rf_10y)

        err_mat = np.column_stack([err_rw, err_fadns, err_rf])
        weights = solve_dro_weights(err_mat)

        y_now = y_monthly.iloc[-ROLLING_WINDOW:]
        m_now = m_feat.iloc[-ROLLING_WINDOW:]
        pred_rw = y_now.iloc[-1].values
        pred_fadns = forecast_fadns_var(y_now, m_now, h, regime_macro_weight=regime_w)
        pred_rf, feat_imp = forecast_direct_rf(y_now, m_now, h)
        if h == 3:
            top_features_all = feat_imp.head(8)
            macro_only = feat_imp.drop(labels=[c for c in feat_imp.index if c in yield_cols])
            top_macro_features = macro_only.head(3)

        pred_dro = weights[0] * pred_rw + weights[1] * pred_fadns + weights[2] * pred_rf
        rmse_bps = np.sqrt(np.mean(err_mat ** 2, axis=0)) * 100.0
        dro_rmse = float(np.sqrt(np.mean((err_mat @ weights) ** 2)) * 100.0)

        results[h] = {
            "weights": {"RW": weights[0], "FADNS": weights[1], "RF": weights[2]},
            "rmse_10y_bps": {"RW": rmse_bps[0], "FADNS": rmse_bps[1], "RF": rmse_bps[2], "DRO": dro_rmse},
            "pred_rw": pd.Series(pred_rw, index=y_monthly.columns),
            "pred_fadns": pd.Series(pred_fadns, index=y_monthly.columns),
            "pred_rf": pd.Series(pred_rf, index=y_monthly.columns),
            "pred_dro": pd.Series(pred_dro, index=y_monthly.columns),
        }

    return results, top_features_all, top_macro_features


# =============================================================================
# 6. 구조적 오프셋(듀레이션 공급 + 점도표 앵커링 자동 경과주수) 및 리포트 생성
# =============================================================================
def compute_structural_overlays(horizon_months: int, weeks_since_sep: float) -> Tuple[float, float]:
    supply_bp = (
        STRUCTURAL_CONFIG["expected_debt_gdp_delta_pp"]
        * STRUCTURAL_CONFIG["cbo_tp_bp_per_pp"]
        * min(1.0, horizon_months / 12.0)
    )
    sep_gap = STRUCTURAL_CONFIG["market_implied_1y"] - STRUCTURAL_CONFIG["sep_dot_median_1y"]
    staleness = min(1.0, weeks_since_sep / 12.0)
    anchor_adj_pct = 0.25 * staleness * sep_gap if horizon_months in (3, 6, 12) else 0.0
    return supply_bp / 100.0, anchor_adj_pct


def generate_markdown_report(
    y_daily: pd.DataFrame,
    m_raw: pd.DataFrame,
    m_feat: pd.DataFrame,
    results: Dict[int, Dict],
    top_features: pd.Series,
    top_macro_features: pd.Series,
    effr_obs: Optional[Tuple[str, float]],
    tips_obs: Optional[Tuple[str, float]],
    bei_obs: Optional[Tuple[str, float]],
    sep_days: int,
    sep_weeks: float,
) -> str:
    latest_date = y_daily.index[-1].strftime("%Y-%m-%d")
    cur = y_daily.iloc[-1]
    prev = y_daily.iloc[-2]
    chg_bp = (cur - prev) * 100.0

    # 래그 없는 최신 일간 정책금리(EFFR) 우선 표시 (실패 시 m_raw 월평균 fallback)
    if effr_obs:
        effr_dt, effr_val = effr_obs
        policy_label = f"EFFR **{effr_val:.2f}%** (기준일: {effr_dt})"
        regime_name, _ = detect_rate_regime(effr_val)
    else:
        ffr_s = m_raw["FFR"].dropna()
        effr_val = float(ffr_s.iloc[-1])
        policy_label = f"월평균 FEDFUNDS **{effr_val:.2f}%** (기준일: {ffr_s.index[-1].strftime('%Y-%m-%d')})"
        regime_name, _ = detect_rate_regime(effr_val)

    lagged_ffr = float(m_feat["FFR"].iloc[-1])
    lagged_dt = m_feat.index[-1].strftime("%Y-%m")

    tips_text = (
        f"**{tips_obs[1]:.2f}%** (기준일: {tips_obs[0]})"
        if tips_obs else "조회 불가"
    )
    bei_text = (
        f"**{bei_obs[1]:.2f}%** (기준일: {bei_obs[0]})"
        if bei_obs else "조회 불가"
    )

    lines = [
        f"# [Python 계량·ML 금리 예측 리포트] 미국채 기준일: {latest_date}",
        f"- **금리 정권 판정:** {regime_name} ({policy_label} | ML 학습용 2M 래그 FEDFUNDS: {lagged_ffr:.2f}%, 기준: {lagged_dt})",
        f"- **현재 미국채 주요 금리 (전일비, 기준일: {latest_date}):** "
        f"2Y **{cur['2Y']:.2f}%** ({chg_bp['2Y']:+.1f}bp) | "
        f"5Y **{cur['5Y']:.2f}%** ({chg_bp['5Y']:+.1f}bp) | "
        f"10Y **{cur['10Y']:.2f}%** ({chg_bp['10Y']:+.1f}bp) | "
        f"30Y **{cur['30Y']:.2f}%** ({chg_bp['30Y']:+.1f}bp)",
        f"- **커브 스프레드 (기준일: {latest_date}):** 10Y-2Y **{(cur['10Y']-cur['2Y'])*100:+.1f}bp** | "
        f"10Y-3M **{(cur['10Y']-cur['3M'])*100:+.1f}bp**",
        f"- **10Y 실질/기대인플레 (래그 없는 일간 실측):** TIPS(DFII10) {tips_text} / BEI(T10YIE) {bei_text}",
        "",
        "## 1. 시계별 DRO 하이브리드 예측표 (구조적 오프셋 반영)",
        "| 예측 시계 | 2Y 예측 (현재비) | 10Y 예측 (현재비) | 30Y 예측 | 10Y-2Y 예상 | DRO 가중치 (RW/FADNS/RF) | 최근 24M 10Y RMSE (DRO) |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]

    for h in HORIZONS:
        r = results[h]
        sup_adj, anc_adj = compute_structural_overlays(h, sep_weeks)
        p2 = r["pred_dro"]["2Y"] + anc_adj
        p10 = r["pred_dro"]["10Y"] + sup_adj
        p30 = r["pred_dro"]["30Y"] + sup_adj * 1.25
        d2 = (p2 - cur["2Y"]) * 100.0
        d10 = (p10 - cur["10Y"]) * 100.0
        w = r["weights"]
        lines.append(
            f"| **{h}M** | {p2:.2f}% ({d2:+.0f}bp) | **{p10:.2f}% ({d10:+.0f}bp)** | "
            f"{p30:.2f}% | {(p10-p2)*100:+.0f}bp | "
            f"{w['RW']:.2f} / {w['FADNS']:.2f} / {w['RF']:.2f} | "
            f"{r['rmse_10y_bps']['DRO']:.1f}bp |"
        )

    lines += [
        "",
        "## 2. 핵심 예측 변수 중요도 (3M Direct-RF 기준)",
    ]
    for feat_name, score in top_features.items():
        lines.append(f"- `{feat_name}`: {score * 100:.1f}%")

    if not top_macro_features.empty:
        macro_str = ", ".join(f"`{k}`({v*100:.1f}%)" for k, v in top_macro_features.items())
        lines.append(f"- *(금리 만기 제외 거시 변수만 TOP 3: {macro_str})*")

    supply_12m_bp = (
        STRUCTURAL_CONFIG["expected_debt_gdp_delta_pp"]
        * STRUCTURAL_CONFIG["cbo_tp_bp_per_pp"]
    )
    lines += [
        "",
        "## 3. 구조적 오프셋 적용 메모 (수동 설정값·자동 경과일 구분)",
        f"- **듀레이션 공급 오프셋(수동 가정치):** GDP 대비 부채 +{STRUCTURAL_CONFIG['expected_debt_gdp_delta_pp']:.1f}%p 가정 시 "
        f"12M 10Y TP에 +{supply_12m_bp:.1f}bp 가산",
        f"- **점도표 앵커링 보정(코드 내 수동 설정값 — 실시간 조회 아님):** "
        f"SEP 1Y 중간값({STRUCTURAL_CONFIG['sep_dot_median_1y']:.2f}%) vs 시장 참고값({STRUCTURAL_CONFIG['market_implied_1y']:.2f}%), "
        f"마지막 SEP({STRUCTURAL_CONFIG['last_sep_date']}) 이후 자동 계산 경과: **{sep_days}일({sep_weeks:.1f}주)**",
        "",
        "> *※ 본 계량 모델 출력은 과거 데이터 기반 통계적 추정치이며, 최종 투자 판단의 책임은 투자자 본인에게 있습니다.*",
    ]
    return "\n".join(lines)


def main() -> None:
    y_daily, y_monthly, m_raw, m_feat = load_market_dataset()
    effr_obs = fetch_fred_latest_obs("EFFR")
    tips_obs = fetch_fred_latest_obs("DFII10")
    bei_obs = fetch_fred_latest_obs("T10YIE")
    current_policy_rate = effr_obs[1] if effr_obs else float(m_raw["FFR"].dropna().iloc[-1])

    sep_days, sep_weeks = calc_weeks_since_sep(STRUCTURAL_CONFIG["last_sep_date"])
    results, top_features, top_macro_features = run_backtest_and_forecast(
        y_monthly, m_feat, current_policy_rate
    )

    print("[4/5] 마크다운 예측 리포트 생성 중...")
    report = generate_markdown_report(
        y_daily,
        m_raw,
        m_feat,
        results,
        top_features,
        top_macro_features,
        effr_obs,
        tips_obs,
        bei_obs,
        sep_days,
        sep_weeks,
    )
    kst_date = (datetime.now(timezone.utc) + timedelta(hours=9)).strftime("%Y-%m-%d")
    out_file = f"daily_rate_forecast_{kst_date}.md"
    with open(out_file, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"[5/5] 완료! 저장 파일: {out_file}\n")
    print(report)


if __name__ == "__main__":
    main()
