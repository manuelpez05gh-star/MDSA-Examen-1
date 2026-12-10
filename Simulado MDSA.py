import streamlit as st
import numpy as np
import pandas as pd
import scipy.stats as stats
import matplotlib.pyplot as plt
import yfinance as yf
import warnings
import io

# ==============================================================================
# 0. CONFIGURACIÓN INICIAL, FUNCIONES AUXILIARES Y ESTILOS CSS
# ==============================================================================
st.set_page_config(
    page_title="Plataforma de Simulación Actuarial",
    page_icon="🧊",
    layout="wide",
    initial_sidebar_state="expanded"
)

@st.cache_data(ttl=3600, show_spinner=False)
def descargar_datos_financieros(ticker, anios):
    """
    Descarga el historial de precios de cierre desde Yahoo Finance para el
    horizonte seleccionado (1 a 5 años) y devuelve la serie de precios,
    la serie de rendimientos diarios (%), el precio spot y las fechas.
    """
    tkr = yf.Ticker(ticker.strip().upper())
    df_mkt = tkr.history(period=f"{int(anios)}y")
    if df_mkt is None or df_mkt.empty or 'Close' not in df_mkt.columns:
        return None, None, None, None, None
    
    precios_s = df_mkt['Close'].dropna()
    if len(precios_s) < 2:
        return None, None, None, None, None
        
    rendimientos_s = precios_s.pct_change().dropna() * 100.0
    precio_spot = float(precios_s.iloc[-1])
    fecha_inicio = precios_s.index[0].strftime('%Y-%m-%d')
    fecha_fin = precios_s.index[-1].strftime('%Y-%m-%d')
    return precios_s, rendimientos_s, precio_spot, fecha_inicio, fecha_fin

def construir_multinomial_1d(n_trials, probs):
    """
    Construye una variable aleatoria discreta compatible con SciPy (pmf, cdf, ppf, rvs)
    a partir de una distribución Multinomial(n, p) proyectada sobre el índice de sus categorías.
    """
    probs = np.array(probs, dtype=float)
    probs = np.maximum(probs, 1e-6)
    probs = probs / probs.sum()
    
    poly = np.array([1.0])
    for _ in range(max(int(n_trials), 1)):
        poly = np.convolve(poly, probs)
        
    xk = np.arange(len(poly), dtype=int)
    pk = poly / poly.sum()
    return stats.rv_discrete(name='multinomial_1d', values=(xk, pk)), probsimport streamlit as st
import numpy as np
import pandas as pd
import scipy.stats as stats
import matplotlib.pyplot as plt
import yfinance as yf
import warnings
import io

# ==============================================================================
# 0. CONFIGURACIÓN INICIAL, ESTILOS Y FUNCIONES BASE
# ==============================================================================
st.set_page_config(page_title="Plataforma Cuantitativa & Futuros Perpetuos", page_icon="⚡", layout="wide", initial_sidebar_state="expanded")

MAPA_TF = {
    "5 Minutos (Scalping)":    {"int": "5m",  "p": ["5d", "15d", "30d", "60d"],       "dp": 2, "va": 105120, "hv": 5/60, "lbl": "velas 5m"},
    "15 Minutos (Intradía)":   {"int": "15m", "p": ["15d", "30d", "60d"],             "dp": 2, "va": 35040,  "hv": 0.25, "lbl": "velas 15m"},
    "30 Minutos (Intradía)":   {"int": "30m", "p": ["15d", "30d", "60d"],             "dp": 2, "va": 17520,  "hv": 0.50, "lbl": "velas 30m"},
    "1 Hora (Intradía/Swing)": {"int": "1h",  "p": ["1mo", "3mo", "6mo", "1y", "2y"], "dp": 2, "va": 8760,   "hv": 1.0,  "lbl": "velas 1h"},
    "4 Horas (Swing Futuros)": {"int": "4h",  "p": ["3mo", "6mo", "1y", "2y"],        "dp": 1, "va": 2190,   "hv": 4.0,  "lbl": "velas 4h"},
    "1 Día (Posicional)":      {"int": "1d",  "p": ["6mo", "1y", "2y", "3y", "5y"],   "dp": 3, "va": 252,    "hv": 24.0, "lbl": "días"}
}

@st.cache_data(ttl=900, show_spinner=False)
def descargar_datos_financieros(ticker, periodo="1y", intervalo="1d"):
    tkr = yf.Ticker(ticker.strip().upper())
    df_mkt = tkr.history(period=periodo, interval="1h" if intervalo == "4h" else intervalo)
    if df_mkt is None or df_mkt.empty or 'Close' not in df_mkt.columns:
        return None, None, None, None, None, None
    if isinstance(df_mkt.columns, pd.MultiIndex):
        df_mkt.columns = df_mkt.columns.get_level_values(0)
    cols = [c for c in ['Open', 'High', 'Low', 'Close', 'Volume'] if c in df_mkt.columns]
    df_ohlcv = df_mkt[cols].dropna(subset=['Close']).copy()
    if intervalo == "4h":
        agg = {'Close': 'last'}
        for k, fn in [('Open', 'first'), ('High', 'max'), ('Low', 'min'), ('Volume', 'sum')]:
            if k in df_ohlcv.columns:
                agg[k] = fn
        df_ohlcv = df_ohlcv.resample('4h').agg(agg).dropna(subset=['Close'])
    if len(df_ohlcv) < 2:
        return None, None, None, None, None, None
    for c in ['Open', 'High', 'Low']:
        if c not in df_ohlcv.columns:
            df_ohlcv[c] = df_ohlcv['Close']
    if 'Volume' not in df_ohlcv.columns:
        df_ohlcv['Volume'] = 0.0
    precios_s = df_ohlcv['Close'].dropna()
    rend_s = precios_s.pct_change().dropna() * 100.0
    fmt = '%Y-%m-%d %H:%M' if intervalo != '1d' else '%Y-%m-%d'
    return df_ohlcv, precios_s, rend_s, float(precios_s.iloc[-1]), precios_s.index[0].strftime(fmt), precios_s.index[-1].strftime(fmt)

def construir_multinomial_1d(n_trials, probs):
    probs = np.maximum(np.array(probs, dtype=float), 1e-6)
    probs = probs / probs.sum()
    poly = np.array([1.0])
    for _ in range(max(int(n_trials), 1)):
        poly = np.convolve(poly, probs)
    return stats.rv_discrete(name='multinomial_1d', values=(np.arange(len(poly), dtype=int), poly / poly.sum())), probs

def calcular_bondad_chi2(data, cdf_func, num_params_estimados=0, n_bins=12, alpha=0.05):
    n = len(data)
    f_obs_raw, bin_edges = np.histogram(data, bins=n_bins)
    cdf_vals = cdf_func(bin_edges)
    probs = np.zeros(len(f_obs_raw), dtype=float)
    probs[0] = max(0.0, cdf_vals[1])
    for i in range(1, len(f_obs_raw) - 1):
        probs[i] = max(0.0, cdf_vals[i+1] - cdf_vals[i])
    probs[-1] = max(0.0, 1.0 - cdf_vals[-2])
    probs = np.ones_like(probs) / len(probs) if np.sum(probs) <= 1e-12 else probs / np.sum(probs)
    f_exp_raw = n * probs
    f_obs_l, f_exp_l, lbl_l = [], [], []
    obs_a, exp_a, left_e = 0, 0.0, bin_edges[0]
    for i, (o, e) in enumerate(zip(f_obs_raw, f_exp_raw)):
        obs_a += o
        exp_a += e
        right_e = bin_edges[i+1]
        if exp_a >= 5.0:
            f_obs_l.append(obs_a)
            f_exp_l.append(exp_a)
            lbl_l.append(f"[{left_e:.2f}, {right_e:.2f}]")
            obs_a, exp_a, left_e = 0, 0.0, right_e
    if exp_a > 0 or obs_a > 0:
        if f_exp_l:
            f_obs_l[-1] += obs_a
            f_exp_l[-1] += exp_a
            lbl_l[-1] = f"{lbl_l[-1].split(',')[0]}, {bin_edges[-1]:.2f}]"
        else:
            f_obs_l.append(obs_a)
            f_exp_l.append(max(exp_a, 1e-6))
            lbl_l.append(f"[{bin_edges[0]:.2f}, {bin_edges[-1]:.2f}]")
    f_obs, f_exp = np.array(f_obs_l, dtype=float), np.array(f_exp_l, dtype=float)
    f_exp *= (np.sum(f_obs) / np.sum(f_exp))
    k_clases = len(f_obs)
    gl = max(1, k_clases - 1 - num_params_estimados)
    aportes = ((f_obs - f_exp) ** 2) / np.maximum(f_exp, 1e-9)
    chi2_stat = float(np.sum(aportes))
    chi2_pval = float(1.0 - stats.chi2.cdf(chi2_stat, df=gl))
    chi2_crit = float(stats.chi2.ppf(1.0 - alpha, df=gl))
    df_t = pd.DataFrame({
        "Intervalo / Clase": lbl_l,
        "Frec. Observada (Oi)": f_obs.astype(int),
        "Frec. Esperada (Ei)": np.round(f_exp, 2),
        "Estadístico (Oi-Ei)²/Ei": np.round(aportes, 4)
    })
    return chi2_stat, chi2_pval, chi2_crit, gl, k_clases, f_obs, f_exp, lbl_l, df_t

def calcular_anderson_darling(data, cdf_func):
    x_ord = np.sort(data)
    n = len(x_ord)
    u = np.clip(cdf_func(x_ord), 1e-12, 1.0 - 1e-12)
    i = np.arange(1, n + 1)
    A2 = float(max(0.0, -n - np.sum(((2.0 * i - 1.0) / n) * (np.log(u) + np.log(1.0 - u[::-1])))))
    if A2 < 2.0:
        pval = 1.0 - np.exp(-1.2337141 / max(A2, 1e-8)) / np.sqrt(max(A2, 1e-8)) * (
            2.00012 + (0.247105 - (0.0649821 - (0.0347962 - (0.011672 - 0.00168691 * A2) * A2) * A2) * A2) * A2
        )
    else:
        pval = 1.0 - np.exp(-np.exp(1.0776 - (2.30695 - (0.43424 - (0.082433 - (0.008056 - 0.0003146 * A2) * A2) * A2) * A2) * A2))
    return A2, float(np.clip(pval, 0.0, 1.0))

def test_christoffersen(data, var_limit, alpha=0.05):
    hits = (data < var_limit).astype(int)
    n = len(hits)
    if n < 2:
        return 0.0, 1.0, 0.0, 1.0, (0, 0, 0, 0)
    hp, hc = hits[:-1], hits[1:]
    n00, n01 = int(np.sum((hp == 0) & (hc == 0))), int(np.sum((hp == 0) & (hc == 1)))
    n10, n11 = int(np.sum((hp == 1) & (hc == 0))), int(np.sum((hp == 1) & (hc == 1)))
    pi0, pi1 = n01 / max(n00 + n01, 1), n11 / max(n10 + n11, 1)
    pi_all = (n01 + n11) / max(n00 + n01 + n10 + n11, 1)
    def sll(c0, c1, p):
        p = np.clip(p, 1e-12, 1.0 - 1e-12)
        return c0 * np.log(1.0 - p) + c1 * np.log(p)
    lr_ind = float(max(0.0, -2.0 * (sll(n00 + n10, n01 + n11, pi_all) - (sll(n00, n01, pi0) + sll(n10, n11, pi1)))))
    x = int(np.sum(hits))
    lr_uc = float(max(0.0, -2.0 * (sll(n - x, x, alpha) - sll(n - x, x, x / max(n, 1)))))
    lr_cc = lr_uc + lr_ind
    return lr_ind, float(1.0 - stats.chi2.cdf(lr_ind, df=1)), lr_cc, float(1.0 - stats.chi2.cdf(lr_cc, df=2)), (n00, n01, n10, n11)

def ejecutar_bootstrap_completo(data, dist_obj, cdf_evaluar, ks_obs, alpha=0.05, n_boot=1000, seed=42):
    rng = np.random.default_rng(seed)
    n = len(data)
    muestras = data[rng.integers(0, n, size=(n_boot, n))]
    b_med, b_std = muestras.mean(axis=1), muestras.std(axis=1, ddof=1)
    b_var = np.percentile(muestras, alpha * 100.0, axis=1)
    mask = muestras <= b_var[:, None]
    b_cvar = np.array([muestras[i, mask[i]].mean() if np.any(mask[i]) else b_var[i] for i in range(n_boot)])
    sim_s = dist_obj.rvs(size=(min(n_boot, 1000), n), random_state=rng)
    u_sim = np.sort(cdf_evaluar(sim_s), axis=1)
    d_boot = np.maximum(
        np.max(np.abs(np.arange(1, n + 1) / n - u_sim), axis=1),
        np.max(np.abs(u_sim - np.arange(0, n) / n), axis=1)
    )
    return b_med, b_std, b_var, b_cvar, d_boot, float(np.mean(d_boot >= ks_obs)), float(np.percentile(d_boot, (1.0 - alpha) * 100.0))

# ==============================================================================
# 0.B MOTOR CUANTITATIVO PARA FUTUROS PERPETUOS
# ==============================================================================
def calcular_exponente_hurst(precios):
    ts = np.asarray(precios, dtype=float)
    ts = ts[ts > 0]
    if len(ts) < 30:
        return 0.50
    log_p = np.log(ts)
    lags = list(range(2, max(min(40, len(log_p) // 4), 4)))
    tau = np.array([np.std(log_p[l:] - log_p[:-l]) for l in lags])
    val = tau > 1e-12
    if np.sum(val) < 2:
        return 0.50
    return float(np.clip(np.polyfit(np.log(np.array(lags)[val]), np.log(tau[val]), 1)[0], 0.05, 0.95))

def calcular_indicadores_futuros(df_ohlcv):
    d = df_ohlcv.copy()
    c, h, l, v = d['Close'].astype(float), d['High'].astype(float), d['Low'].astype(float), d['Volume'].fillna(0.0).astype(float)
    for span in (9, 21, 50, 200):
        d[f'EMA{span}'] = c.ewm(span=span, adjust=False).mean()
    delta = c.diff()
    ag = delta.clip(lower=0.0).ewm(alpha=1/14, min_periods=1, adjust=False).mean()
    al = (-delta.clip(upper=0.0)).ewm(alpha=1/14, min_periods=1, adjust=False).mean()
    d['RSI14'] = (100.0 - 100.0 / (1.0 + ag / al.replace(0, np.nan))).fillna(50.0)
    d['MACD'] = c.ewm(span=12, adjust=False).mean() - c.ewm(span=26, adjust=False).mean()
    d['MACD_SIG'] = d['MACD'].ewm(span=9, adjust=False).mean()
    d['MACD_HIST'] = d['MACD'] - d['MACD_SIG']
    pc = c.shift(1).fillna(c)
    tr = pd.concat([(h - l).abs(), (h - pc).abs(), (l - pc).abs()], axis=1).max(axis=1)
    if float(tr.mean()) < 1e-12:
        tr = c.diff().abs().fillna(c.std() * 0.05)
    d['ATR14'] = tr.ewm(alpha=1/14, min_periods=1, adjust=False).mean()
    d['ATR_PCT'] = (d['ATR14'] / c.replace(0, np.nan)) * 100.0
    up, dn = h.diff(), -l.diff()
    pdm = pd.Series(np.where((up > dn) & (up > 0), up, 0.0), index=d.index)
    mdm = pd.Series(np.where((dn > up) & (dn > 0), dn, 0.0), index=d.index)
    trs = d['ATR14'].replace(0, np.nan)
    d['PLUS_DI'] = (100.0 * pdm.ewm(alpha=1/14, min_periods=1, adjust=False).mean() / trs).fillna(0.0)
    d['MINUS_DI'] = (100.0 * mdm.ewm(alpha=1/14, min_periods=1, adjust=False).mean() / trs).fillna(0.0)
    dx = 100.0 * (d['PLUS_DI'] - d['MINUS_DI']).abs() / (d['PLUS_DI'] + d['MINUS_DI']).replace(0, np.nan)
    d['ADX14'] = dx.ewm(alpha=1/14, min_periods=1, adjust=False).mean().fillna(0.0)
    sma20, std20 = c.rolling(20, min_periods=1).mean(), c.rolling(20, min_periods=1).std().replace(0, np.nan)
    d['BB_UP'], d['BB_LOW'] = sma20 + 2.0 * std20.fillna(0.0), sma20 - 2.0 * std20.fillna(0.0)
    d['ZSCORE'] = ((c - sma20) / std20).fillna(0.0)
    if float(v.sum()) > 0:
        tp = (h + l + c) / 3.0
        d['VWAP'] = ((tp * v).rolling(20, min_periods=1).sum() / v.rolling(20, min_periods=1).sum().replace(0, np.nan)).fillna(c)
        d['RVOL'] = (v / v.rolling(20, min_periods=1).mean().replace(0, np.nan)).fillna(1.0)
    else:
        d['VWAP'], d['RVOL'] = sma20, 1.0
    return d, calcular_exponente_hurst(c.values)

def evaluar_senal_perpetuos(df_ind, hurst, rend_vals, cdf_evaluar, unidad_var, alpha, pval_christ, boot_medias):
    ult, prev = df_ind.iloc[-1], (df_ind.iloc[-2] if len(df_ind) >= 2 else df_ind.iloc[-1])
    precio = float(ult['Close'])
    # 1. Tendencia & Estructura (30 pts)
    ema_s = sum(0.25 if a > b else -0.25 for a, b in [
        (precio, ult['EMA9']), (ult['EMA9'], ult['EMA21']),
        (ult['EMA21'], ult['EMA50']), (ult['EMA50'], ult['EMA200'])
    ])
    di_s = 1.0 if ult['PLUS_DI'] > ult['MINUS_DI'] else -1.0
    adx = float(ult['ADX14'])
    pts_tend = (0.70 * ema_s + 0.30 * di_s) * float(np.clip((adx - 12.0) / 18.0, 0.35, 1.0)) * 30.0
    # 2. Dinámica Momentum vs Reversión adaptada por Hurst (25 pts)
    rsi, zs, mh = float(ult['RSI14']), float(ult['ZSCORE']), float(ult['MACD_HIST'])
    mom_macd = (0.6 if mh > 0 else -0.6) + (0.4 if mh > float(prev['MACD_HIST']) else -0.4)
    mom_rsi = 0.8 if 52 <= rsi <= 72 else (-0.8 if 28 <= rsi <= 48 else (0.2 if rsi > 72 else (-0.2 if rsi < 28 else 0.0)))
    sig_mom = 0.6 * mom_macd + 0.4 * mom_rsi
    sig_rev = 0.5 * float(np.clip((50.0 - rsi) / 25.0, -1.0, 1.0)) + 0.5 * float(np.clip(-zs / 2.0, -1.0, 1.0))
    if hurst >= 0.53:
        reg, w_mom = "Tendencial (Persistente)", 0.80
    elif hurst <= 0.47:
        reg, w_mom = "Reversión a la Media", 0.20
    else:
        reg, w_mom = "Caminata Aleatoria / Mixto", 0.50
    pts_din = (w_mom * sig_mom + (1.0 - w_mom) * sig_rev) * 25.0
    # 3. Edge Estadístico: Bootstrap + CDF + Asimetría de Colas (25 pts)
    bm = boot_medias if unidad_var == "%" else rend_vals[np.random.default_rng(42).integers(0, len(rend_vals), size=(1000, len(rend_vals)))].mean(axis=1)
    ic_l, ic_h = float(np.percentile(bm, (alpha / 2.0) * 100.0)), float(np.percentile(bm, (1.0 - alpha / 2.0) * 100.0))
    edge_b = 1.0 if ic_l > 0 else (-1.0 if ic_h < 0 else float(np.clip(np.mean(bm) / max((ic_h - ic_l) * 0.5, 1e-6) * 0.5, -0.5, 0.5)))
    prob_up = float(np.clip(1.0 - cdf_evaluar(0.0), 0.0, 1.0)) if unidad_var == "%" else float(np.mean(rend_vals > 0))
    edge_p = float(np.clip((prob_up - 0.5) * 4.0, -1.0, 1.0))
    var_l = abs(float(np.percentile(rend_vals, alpha * 100.0)))
    var_s = abs(float(np.percentile(rend_vals, (1.0 - alpha) * 100.0)))
    asym = float(np.clip((var_s - var_l) / max(var_s + var_l, 1e-6) * 2.5, -1.0, 1.0))
    pts_est = (0.45 * edge_b + 0.35 * edge_p + 0.20 * asym) * 25.0
    # 4. Flujo VWAP + Volumen Relativo (20 pts)
    vwap, rvol, atr = float(ult['VWAP']), float(ult['RVOL']), max(float(ult['ATR14']), precio * 0.001)
    pts_flu = float(np.clip(np.clip((precio - vwap) / (2.0 * atr), -1.0, 1.0) * np.clip(0.75 + 0.25 * rvol, 0.65, 1.25), -1.0, 1.0)) * 20.0
    score = float(np.clip(pts_tend + pts_din + pts_est + pts_flu, -100.0, 100.0))
    ver, col = ("LONG (Subida)", "#00FF66") if score >= 22.0 else (("SHORT (Bajada)", "#EF4444") if score <= -22.0 else ("NEUTRAL / ESPERAR", "#FACC15"))
    desglose = pd.DataFrame([
        {"Dimensión": "1. Tendencia & Estructura (EMAs + ADX)", "Puntaje": round(pts_tend, 1), "Máx": "±30", "Lectura": f"ADX={adx:.1f} | DI+={ult['PLUS_DI']:.1f} vs DI-={ult['MINUS_DI']:.1f}"},
        {"Dimensión": f"2. Dinámica Adaptativa ({reg})", "Puntaje": round(pts_din, 1), "Máx": "±25", "Lectura": f"Hurst={hurst:.2f} | RSI={rsi:.1f} | Z-Score={zs:+.2f}σ"},
        {"Dimensión": "3. Edge Estadístico (Bootstrap + Colas)", "Puntaje": round(pts_est, 1), "Máx": "±25", "Lectura": f"P(Vela>0)={prob_up*100:.1f}% | VaR Long={var_l:.2f}% vs Short={var_s:.2f}%"},
        {"Dimensión": "4. Flujo Institucional (VWAP + RVOL)", "Puntaje": round(pts_flu, 1), "Máx": "±20", "Lectura": f"Precio vs VWAP: {((precio/vwap)-1)*100:+.2f}% | RVOL={rvol:.2f}x"}
    ])
    return {
        "score": score, "veredicto": ver, "color": col, "regimen": reg,
        "var_l": var_l, "var_s": var_s, "alerta_clust": pval_christ < 0.05,
        "desglose": desglose,
        "pts": {"Tendencia": pts_tend, "Dinámica": pts_din, "Estadístico": pts_est, "Flujo VWAP": pts_flu}
    }

def simular_barrera_perpetuos(spot, direccion, sl, tp, liq, rend_base, dist_obj, unidad_var, n_velas, lev, fee_rt_pct, fund_tot_pct, n_paths=3000, seed=123):
    rng = np.random.default_rng(seed)
    nv = max(int(n_velas), 1)
    rets = (dist_obj.rvs(size=(nv, n_paths), random_state=rng) if (unidad_var == "%" and dist_obj is not None) else rng.choice(rend_base, size=(nv, n_paths), replace=True)) / 100.0
    paths = spot * np.cumprod(1.0 + np.clip(rets, -0.95, 3.0), axis=0)
    costo = (fee_rt_pct + fund_tot_pct) * lev
    es_long = (direccion == "LONG")
    h_liq, h_sl, h_tp = (paths <= liq, paths <= sl, paths >= tp) if es_long else (paths >= liq, paths >= sl, paths <= tp)
    idx1 = lambda m: np.where(m.any(axis=0), m.argmax(axis=0), nv + 1)
    t_liq, t_sl, t_tp = idx1(h_liq), idx1(h_sl), idx1(h_tp)
    ev_liq = (t_liq <= nv) & (t_liq <= t_sl) & (t_liq <= t_tp)
    ev_sl = (~ev_liq) & (t_sl <= nv) & (t_sl <= t_tp)
    ev_tp = (~ev_liq) & (~ev_sl) & (t_tp <= nv)
    ev_op = (~ev_liq) & (~ev_sl) & (~ev_tp)
    sgn = 1.0 if es_long else -1.0
    pnl = np.zeros(n_paths, dtype=float)
    pnl[ev_liq] = -100.0
    pnl[ev_sl] = np.maximum(sgn * ((sl - spot) / spot) * 100.0 * lev - costo, -100.0)
    pnl[ev_tp] = np.maximum(sgn * ((tp - spot) / spot) * 100.0 * lev - costo, -100.0)
    pnl[ev_op] = np.maximum(sgn * ((paths[-1, ev_op] - spot) / spot) * 100.0 * lev - costo, -100.0)
    wr = float(np.mean(pnl > 0))
    wins, losses = pnl[pnl > 0], np.abs(pnl[pnl < 0])
    b_rat = (float(wins.mean()) if len(wins) else 0.0) / max(float(losses.mean()) if len(losses) else 1.0, 1e-6)
    kelly_q = float(np.clip((wr - (1.0 - wr) / max(b_rat, 1e-6)) * 0.25, 0.0, 0.25)) * 100.0 if b_rat > 0 else 0.0
    return {
        "prob_tp": float(np.mean(ev_tp) * 100), "prob_sl": float(np.mean(ev_sl) * 100),
        "prob_liq": float(np.mean(ev_liq) * 100), "prob_open": float(np.mean(ev_op) * 100),
        "ev_neto": float(np.mean(pnl)), "win_rate": wr * 100.0, "kelly_q": kelly_q, "pnl": pnl
    }

st.markdown("""
<style>
    #MainMenu, footer, header { visibility: hidden; }
    .stApp { background-color: #0A0A0A; color: #E2E8F0; }
    h1, h2, h3 { color: #4FC3F7 !important; font-weight: 700; font-family: 'Segoe UI', Tahoma, sans-serif; }
    h4, h5 { color: #90CAF9 !important; font-weight: 500; }
    hr { border-top: 1px solid #1E293B; }
    .stTabs [data-baseweb="tab-list"] { background-color: #0F172A; border-bottom: 2px solid #1E293B; }
    .stTabs [data-baseweb="tab"] { color: #64748B; font-weight: 600; padding: 10px 16px; }
    .stTabs [aria-selected="true"] { border-bottom: 2px solid #00B4D8 !important; color: #00B4D8 !important; background-color: rgba(0, 180, 216, 0.05) !important; }
    .stButton > button { background-color: #0284C7 !important; color: #ffffff !important; border: 1px solid #0369A1; font-weight: bold; width: 100%; border-radius: 6px; }
    .stButton > button:hover { background-color: #0369A1 !important; box-shadow: 0 0 10px rgba(2, 132, 199, 0.5); }
    .well { background-color: #111827; border-left: 4px solid #00B4D8; padding: 14px; border-radius: 4px; }
    .metric-card { background-color: #111827; border: 1px solid #1F2937; padding: 14px; border-radius: 8px; text-align: center; box-shadow: 0 4px 6px rgba(0,0,0,0.4); }
    .alert-danger { background-color: rgba(153, 27, 27, 0.22); color: #FCA5A5; border: 1px solid #7F1D1D; padding: 14px; border-radius: 6px; margin-top: 12px; }
    .alert-success { background-color: rgba(6, 78, 59, 0.22); color: #6EE7B7; border: 1px solid #064E3B; padding: 14px; border-radius: 6px; margin-top: 12px; }
    .alert-warning { background-color: rgba(161, 98, 7, 0.22); color: #FDE047; border: 1px solid #854D0E; padding: 14px; border-radius: 6px; margin-top: 12px; }
</style>
""", unsafe_allow_html=True)

st.markdown("<h2>Plataforma Cuantitativa & Comando de Futuros Perpetuos</h2>", unsafe_allow_html=True)
st.markdown("<h5>Motor Direccional (Long/Short), Riesgo de Liquidación, Inferencia Bootstrap y Simulación Estocástica</h5><hr>", unsafe_allow_html=True)

# ==============================================================================
# 1. BARRA LATERAL (CARGA DE DATOS, TEMPORALIDAD Y MODELO)
# ==============================================================================
df_ohlcv_hist, serie_precios_hist, serie_rend_hist = None, None, None
p0_default, data, unidad_var, etiqueta_var = 100.0, np.array([]), "%", "Rendimiento (%)"
velas_anio, horas_vela, lbl_hor, tf_sel = 252, 24.0, "días", "1 Día (Posicional)"

with st.sidebar:
    st.markdown("<h4 style='color:#4FC3F7;'>1. Carga de Datos y Temporalidad</h4>", unsafe_allow_html=True)
    origen = st.radio("Fuente de información:", ["Conexión Bursátil / Cripto (Tiempo Real)", "Cargar Archivo CSV", "Generar Datos Simulados"])

    if origen == "Conexión Bursátil / Cripto (Tiempo Real)":
        catalogo = {
            "Bitcoin Perpetuo Ref. (BTC-USD)": "BTC-USD", "Ethereum Perpetuo Ref. (ETH-USD)": "ETH-USD",
            "Solana Perpetuo Ref. (SOL-USD)": "SOL-USD", "BNB Perpetuo Ref. (BNB-USD)": "BNB-USD",
            "Avalanche Perpetuo Ref. (AVAX-USD)": "AVAX-USD", "XRP Perpetuo Ref. (XRP-USD)": "XRP-USD",
            "Palantir Technologies (PLTR)": "PLTR", "NVIDIA Corp. (NVDA)": "NVDA",
            "Tesla Inc. (TSLA)": "TSLA", "S&P 500 ETF (SPY)": "SPY", "Oro Futuros (GC=F)": "GC=F",
            "Otro Ticker personalizado...": "CUSTOM"
        }
        sel_act = st.selectbox("Activo financiero:", list(catalogo.keys()), index=0)
        ticker = st.text_input("Ticker (ej. DOGE-USD, AMD, NQ=F):", value="DOGE-USD").strip().upper() if catalogo[sel_act] == "CUSTOM" else catalogo[sel_act]
        tf_sel = st.selectbox("Temporalidad de velas:", list(MAPA_TF.keys()), index=3)
        cfg = MAPA_TF[tf_sel]
        per_yf = st.selectbox("Historial hacia atrás:", cfg["p"], index=cfg["dp"])
        velas_anio, horas_vela, lbl_hor = cfg["va"], cfg["hv"], cfg["lbl"]
        tipo_var = st.radio("Variable para ajuste:", ["Rendimientos por Vela (%)", "Precio de Cierre ($)"], index=0)
        if ticker:
            with st.spinner(f"Descargando {ticker} ({cfg['int']}, {per_yf})..."):
                ohlcv, pr_s, rn_s, spot, fi, ff = descargar_datos_financieros(ticker, periodo=per_yf, intervalo=cfg["int"])
                if pr_s is not None:
                    df_ohlcv_hist, serie_precios_hist, serie_rend_hist, p0_default = ohlcv, pr_s, rn_s, spot
                    if tipo_var == "Precio de Cierre ($)":
                        data, unidad_var, etiqueta_var = pr_s.values, "$", "Precio de Cierre ($)"
                    else:
                        data, unidad_var, etiqueta_var = rn_s.values, "%", f"Rendimiento ({cfg['int']}) (%)"
                    fmt_s = ",.4f" if spot < 10 else ",.2f"
                    st.success(f"**{ticker}** ({cfg['int']}): {len(data)} velas")
                    st.caption(f"📅 {fi} → {ff}  \n💵 **Spot:** ${spot:{fmt_s}}")
                else:
                    st.error(f"Sin datos para '{ticker}' en {cfg['int']}.")

    elif origen == "Generar Datos Simulados":
        n_sim = st.number_input("Tamaño muestral (n):", min_value=50, max_value=5000, value=500, step=10)
        gl_sim = st.number_input("Grados de libertad (df):", min_value=1, value=7, step=1)
        np.random.seed(42)
        data = np.random.chisquare(df=gl_sim, size=n_sim)
        serie_rend_hist = pd.Series(data)
        pr_sint = pd.Series(100.0 * np.cumprod(1.0 + np.clip((data - data.mean()) / 100.0, -0.5, 0.5)))
        df_ohlcv_hist = pd.DataFrame({'Open': pr_sint, 'High': pr_sint * 1.005, 'Low': pr_sint * 0.995, 'Close': pr_sint, 'Volume': 1000.0})
        serie_precios_hist, p0_default, unidad_var, etiqueta_var = pr_sint, float(pr_sint.iloc[-1]), "u", "Variable Simulada (X)"

    else:
        f_csv = st.file_uploader("Archivo CSV:", type=["csv"])
        sep_csv = st.selectbox("Separador:", [",", ";"])
        if f_csv is not None:
            try:
                df = pd.read_csv(f_csv, sep=sep_csv)
                limpia = lambda s: pd.to_numeric(s.astype(str).str.replace('%', '', regex=False).str.replace(',', '', regex=False).str.replace('$', '', regex=False), errors='coerce')
                col_p = 'Price' if 'Price' in df.columns else ('Close' if 'Close' in df.columns else None)
                if col_p:
                    dft = df.copy()
                    if 'Date' in dft.columns:
                        dft['_dt'] = pd.to_datetime(dft['Date'], errors='coerce')
                        dft = dft.dropna(subset=['_dt']).sort_values('_dt')
                        idx_f = dft['_dt']
                    else:
                        idx_f = pd.RangeIndex(len(dft))
                    cs = limpia(dft[col_p])
                    df_ohlcv_hist = pd.DataFrame({
                        'Open': limpia(dft['Open']).values if 'Open' in dft.columns else cs.values,
                        'High': limpia(dft['High']).values if 'High' in dft.columns else cs.values,
                        'Low': limpia(dft['Low']).values if 'Low' in dft.columns else cs.values,
                        'Close': cs.values,
                        'Volume': limpia(dft['Volume']).fillna(0.0).values if 'Volume' in dft.columns else 0.0
                    }, index=idx_f).dropna(subset=['Close'])
                    serie_precios_hist = df_ohlcv_hist['Close']
                    if len(serie_precios_hist) >= 2:
                        p0_default = float(serie_precios_hist.iloc[-1])
                        serie_rend_hist = serie_precios_hist.pct_change().dropna() * 100.0
                modo_c = st.radio("Variable CSV:", ["Rendimientos (Change %)", "Precio de Cierre (Price/Close)", "Otra columna"], index=0)
                if modo_c == "Rendimientos (Change %)" and "Change %" in df.columns:
                    col_csv, unidad_var, etiqueta_var = "Change %", "%", "Rendimiento (%)"
                elif modo_c == "Precio de Cierre (Price/Close)" and col_p:
                    col_csv, unidad_var, etiqueta_var = col_p, "$", "Precio de Cierre ($)"
                else:
                    d_idx = df.columns.get_loc("Change %") if "Change %" in df.columns else (6 if len(df.columns) >= 7 else 0)
                    col_csv = st.selectbox("Columna:", options=df.columns, index=d_idx)
                    unidad_var, etiqueta_var = ("$" if col_csv in ["Price", "Close"] else "%"), f"Variable ({col_csv})"
                data = limpia(df[col_csv]).dropna().values
                if serie_rend_hist is None and len(data) >= 2:
                    serie_rend_hist = pd.Series(data)
            except Exception as e:
                st.error(f"Error CSV: {e}")

    st.markdown("<hr><h4 style='color:#4FC3F7;'>2. Especificación del Modelo</h4>", unsafe_allow_html=True)
    dist_map = {
        "t-Student (Continua)": "t", "Normal / Gaussiana (Continua)": "norm", "Lognormal (Continua)": "lnorm",
        "Laplace (Continua)": "laplace", "Exponencial (Continua)": "exp", "Chi-cuadrada (Continua)": "chisq",
        "Erlang (Continua)": "erlang", "Poisson (Discreta)": "pois", "Geométrica (Discreta)": "geom",
        "Binomial (Discreta)": "binom", "Bernoulli (Discreta)": "bernoulli", "Binomial Negativa (Discreta)": "nbinom",
        "Hipergeométrica (Discreta)": "hypergeom", "Uniforme Discreta": "randint", "Multinomial (Discreta)": "multinomial"
    }
    dist_sel = st.selectbox("Distribución Teórica:", list(dist_map.keys()), index=0)
    dist_test = dist_map[dist_sel]
    alpha = st.selectbox("Nivel de Confianza (α):", [0.10, 0.05, 0.01], index=1, format_func=lambda x: f"{(1-x)*100:.0f}% (α={x})")
    n_bins_chi2 = st.slider("Intervalos (Chi²):", 6, 30, 12, 1)
    criterio_mc = st.selectbox("Desbloqueo Monte Carlo:", [
        "Al menos una prueba (K-S, Chi² o AD)", "Solo Prueba K-S",
        "Solo Prueba Chi-cuadrada", "Solo Prueba Anderson-Darling", "Todas las pruebas simultáneamente"
    ], index=0)
    modo_est = st.radio("Parametrización:", ["Automático (MLE)", "Manual"], horizontal=True)

    pm = {}
    if modo_est == "Manual":
        with st.expander("Parámetros Manuales", expanded=True):
            if dist_test == "t":
                pm['df'], pm['loc'], pm['sc'] = st.number_input("ν:", 0.1, value=3.0, step=0.5), st.number_input("loc:", value=0.0, step=0.1), st.number_input("scale:", 0.0001, value=2.5, step=0.1)
            elif dist_test in ("norm", "laplace", "exp"):
                pm['loc'], pm['sc'] = st.number_input("Ubicación/Media:", value=0.0, step=0.1), st.number_input("Escala/σ:", 0.0001, value=2.0, step=0.1)
            elif dist_test in ("lnorm", "chisq"):
                pm['a'], pm['loc'], pm['sc'] = st.number_input("Forma/df:", 0.0001, value=1.0 if dist_test == "lnorm" else 7.0, step=0.5), st.number_input("loc:", value=0.0, step=0.1), st.number_input("scale:", 0.0001, value=1.0, step=0.1)
            elif dist_test == "erlang":
                pm['k'], pm['loc'], pm['sc'] = st.number_input("k entero:", 1, value=3, step=1), st.number_input("loc:", value=0.0, step=0.1), st.number_input("scale:", 0.0001, value=2.0, step=0.1)
            elif dist_test == "pois":
                pm['lam'] = st.number_input("λ:", 0.0001, value=4.0, step=0.5)
            elif dist_test in ("geom", "bernoulli"):
                pm['p'] = st.number_input("p:", 0.0001, 0.9999, value=0.25 if dist_test == "geom" else 0.5, step=0.05)
            elif dist_test in ("binom", "nbinom"):
                pm['n'], pm['p'] = st.number_input("n / r:", 1, value=10 if dist_test == "binom" else 5, step=1), st.number_input("p:", 0.0001, 0.9999, value=0.5, step=0.05)
            elif dist_test == "hypergeom":
                pm['M'] = st.number_input("M:", 2, value=50, step=5)
                pm['K'] = st.number_input("K:", 1, int(pm['M']), value=min(20, int(pm['M'])), step=1)
                pm['N'] = st.number_input("N:", 1, int(pm['M']), value=min(10, int(pm['M'])), step=1)
            elif dist_test == "randint":
                pm['a'] = st.number_input("a:", value=-5, step=1)
                pm['b'] = st.number_input("b:", int(pm['a']) + 1, value=max(5, int(pm['a']) + 1), step=1)
            elif dist_test == "multinomial":
                pm['n'], pm['ps'] = st.number_input("Ensayos (n):", 1, value=1, step=1), st.text_input("Probabilidades:", value="0.2, 0.5, 0.3")
    st.button("▶ Procesar Modelo Matemático")

# ==============================================================================
# 2. ESTIMACIÓN DE PARÁMETROS
# ==============================================================================
dist_obj, fit_params, num_p = None, (), 0
es_discreta = dist_test in ("pois", "geom", "binom", "bernoulli", "nbinom", "hypergeom", "randint", "multinomial")

if len(data) >= 2:
    if modo_est == "Automático (MLE)":
        cont_map = {"t": (stats.t, 3), "norm": (stats.norm, 2), "laplace": (stats.laplace, 2), "exp": (stats.expon, 2), "chisq": (stats.chi2, 3)}
        if dist_test in cont_map:
            cls_d, num_p = cont_map[dist_test]
            fit_params = cls_d.fit(data)
            dist_obj = cls_d(*fit_params)
        elif dist_test == "lnorm":
            sh = abs(min(data)) + 1e-4 if min(data) <= 0 else 0
            fit_params = stats.lognorm.fit(data + sh)
            dist_obj = stats.lognorm(*fit_params)
            num_p = 3
        elif dist_test == "erlang":
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                ag, _, _ = stats.gamma.fit(data)
                k_er = max(int(round(ag)), 1)
                _, le, se = stats.gamma.fit(data, fa=k_er)
            fit_params = (k_er, le, se)
            dist_obj = stats.erlang(a=k_er, loc=le, scale=se)
            num_p = 3
        elif dist_test == "pois":
            lam = float(max(np.mean(data), 1e-4))
            fit_params, dist_obj, num_p = (lam,), stats.poisson(mu=lam), 1
        elif dist_test == "geom":
            pe = float(np.clip(1.0 / max(float(np.mean(data)), 1.0001), 1e-4, 1.0))
            fit_params, dist_obj, num_p = (pe,), stats.geom(p=pe), 1
        elif dist_test == "binom":
            mb, vb = max(float(np.mean(data)), 0.01), float(np.var(data, ddof=1))
            ne = max(int(round(mb / (1.0 - vb / mb))), 1) if (vb < mb and mb > 0) else max(int(round(max(data))), 1)
            pe = float(np.clip(mb / ne, 1e-4, 0.9999))
            fit_params, dist_obj, num_p = (ne, pe), stats.binom(n=ne, p=pe), 2
        elif dist_test == "bernoulli":
            pb = float(np.clip(np.mean(data > 0) if (np.min(data) < 0 or np.max(data) > 1) else np.mean(data), 1e-4, 0.9999))
            fit_params, dist_obj, num_p = (pb,), stats.bernoulli(p=pb), 1
        elif dist_test == "nbinom":
            mn, vn = max(float(np.mean(np.maximum(data, 0))), 0.01), float(np.var(data, ddof=1))
            pn, rn = (float(np.clip(mn / vn, 1e-4, 0.9999)), max(int(round(mn**2 / (vn - mn))), 1)) if vn > mn else (0.5, max(int(round(mn)), 1))
            fit_params, dist_obj, num_p = (rn, pn), stats.nbinom(n=rn, p=pn), 2
        elif dist_test == "hypergeom":
            Nh = max(int(round(np.max(np.abs(data)))), 10)
            Mh = Nh * 2
            Kh = int(np.clip(round(np.clip(np.mean(np.maximum(data, 0)), 1.0, Nh - 1) * (Mh / Nh)), 1, Mh - 1))
            fit_params, dist_obj, num_p = (Mh, Kh, Nh), stats.hypergeom(M=Mh, n=Kh, N=Nh), 3
        elif dist_test == "randint":
            lo, hi = int(np.floor(np.min(data))), int(np.ceil(np.max(data)))
            hi = lo + 1 if hi <= lo else hi
            fit_params, dist_obj, num_p = (lo, hi), stats.randint(low=lo, high=hi + 1), 2
        elif dist_test == "multinomial":
            k_c = 5
            dc = np.clip(np.round(data[data >= 0]), 0, k_c - 1).astype(int) if np.any(data >= 0) else np.zeros(10, dtype=int)
            dist_obj, pk = construir_multinomial_1d(1, np.bincount(dc, minlength=k_c)[:k_c] + 1e-4)
            fit_params, num_p = (1, k_c, np.round(pk, 4).tolist()), k_c - 1
    else:
        if dist_test == "t": dist_obj = stats.t(df=pm['df'], loc=pm['loc'], scale=pm['sc'])
        elif dist_test == "norm": dist_obj = stats.norm(loc=pm['loc'], scale=pm['sc'])
        elif dist_test == "lnorm": dist_obj = stats.lognorm(s=pm['a'], loc=pm['loc'], scale=pm['sc'])
        elif dist_test == "laplace": dist_obj = stats.laplace(loc=pm['loc'], scale=pm['sc'])
        elif dist_test == "exp": dist_obj = stats.expon(loc=pm['loc'], scale=pm['sc'])
        elif dist_test == "chisq": dist_obj = stats.chi2(df=pm['a'], loc=pm['loc'], scale=pm['sc'])
        elif dist_test == "erlang": dist_obj = stats.erlang(a=int(pm['k']), loc=pm['loc'], scale=pm['sc'])
        elif dist_test == "pois": dist_obj = stats.poisson(mu=pm['lam'])
        elif dist_test == "geom": dist_obj = stats.geom(p=pm['p'])
        elif dist_test == "binom": dist_obj = stats.binom(n=int(pm['n']), p=pm['p'])
        elif dist_test == "bernoulli": dist_obj = stats.bernoulli(p=pm['p'])
        elif dist_test == "nbinom": dist_obj = stats.nbinom(n=int(pm['n']), p=pm['p'])
        elif dist_test == "hypergeom": dist_obj = stats.hypergeom(M=int(pm['M']), n=int(pm['K']), N=int(pm['N']))
        elif dist_test == "randint": dist_obj = stats.randint(low=int(pm['a']), high=int(pm['b']) + 1)
        elif dist_test == "multinomial":
            try: pl = [float(x.strip()) for x in pm['ps'].split(",") if x.strip()]
            except Exception: pl = [0.2, 0.5, 0.3]
            dist_obj, _ = construir_multinomial_1d(int(pm['n']), pl if len(pl) >= 2 else [0.5, 0.5])

# ==============================================================================
# 3. CÁLCULOS GLOBALES Y PANEL PRINCIPAL
# ==============================================================================
if len(data) >= 2:
    cdf_ev = (lambda x: dist_obj.cdf(np.floor(x))) if es_discreta else dist_obj.cdf
    ks_stat, ks_pval = stats.kstest(data, cdf_ev)
    chi2_stat, chi2_pval, chi2_crit, chi2_gl, chi2_k, f_obs_c, f_exp_c, lbl_c, df_chi2 = calcular_bondad_chi2(data, cdf_ev, num_p, n_bins_chi2, alpha)
    ad_stat, ad_pval = calcular_anderson_darling(data, cdf_ev)
    p_ks, p_chi, p_ad = ks_pval >= alpha, chi2_pval >= alpha, ad_pval >= alpha
    mod_val = {
        "Al menos una prueba (K-S, Chi² o AD)": p_ks or p_chi or p_ad,
        "Solo Prueba K-S": p_ks,
        "Solo Prueba Chi-cuadrada": p_chi,
        "Solo Prueba Anderson-Darling": p_ad
    }.get(criterio_mc, p_ks and p_chi and p_ad)

    var_teo = float(dist_obj.ppf(alpha))
    var_norm = float(stats.norm.ppf(alpha, loc=np.mean(data), scale=np.std(data, ddof=1)))
    lr_ind, p_val_ind, lr_cc, p_val_cc, (n00, n01, n10, n11) = test_christoffersen(data, var_teo, alpha)
    boot_med_base, _, _, _, _, _, _ = ejecutar_bootstrap_completo(data, dist_obj, cdf_ev, ks_stat, alpha, 1000)

    tab_fut, tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
        "⚡ Señal Futuros Perpetuos", "📊 Diagnóstico", "📜 Bondad de Ajuste",
        "📉 Precios & Estadística", "🔄 Bootstrap", "🔮 Monte Carlo & GBM", "📈 Backtesting"
    ])

    plt.style.use('dark_background')
    plt.rcParams.update({
        'axes.facecolor': '#0A0A0A', 'figure.facecolor': '#0A0A0A', 'text.color': '#E2E8F0',
        'axes.labelcolor': '#90CAF9', 'xtick.color': '#64748B', 'ytick.color': '#64748B',
        'axes.edgecolor': '#1E293B', 'axes.titlesize': 12, 'axes.titleweight': 'bold',
        'axes.titlecolor': '#4FC3F7', 'grid.color': '#1E293B', 'grid.linestyle': '--'
    })

    # --- TAB 0: COMANDO DE FUTUROS PERPETUOS ---
    with tab_fut:
        st.markdown(f"<br><h4>Motor Cuantitativo Direccional para Futuros Perpetuos ({tf_sel})</h4>", unsafe_allow_html=True)
        if df_ohlcv_hist is not None and len(df_ohlcv_hist) >= 20:
            df_ind, h_val = calcular_indicadores_futuros(df_ohlcv_hist)
            rend_fut = serie_rend_hist.values if (serie_rend_hist is not None and len(serie_rend_hist) >= 2) else data
            res = evaluar_senal_perpetuos(df_ind, h_val, rend_fut, cdf_ev, unidad_var, alpha, p_val_ind, boot_med_base)
            ult = df_ind.iloc[-1]
            spot, atr, atr_pct = float(ult['Close']), float(ult['ATR14']), float(ult['ATR_PCT'])
            fmt_p = ",.4f" if spot < 10 else ",.2f"

            c1, c2, c3, c4 = st.columns([1.6, 1, 1, 1])
            c1.markdown(f'<div class="metric-card" style="border:2px solid {res["color"]};"><div style="color:#94A3B8;font-size:13px;">VEREDICTO ({tf_sel})</div><div style="font-size:25px;color:{res["color"]};font-weight:bold;">{res["veredicto"]}</div><div style="font-size:13px;">Score Compuesto: <b>{res["score"]:+.1f} / 100</b></div></div>', unsafe_allow_html=True)
            c2.markdown(f'<div class="metric-card"><div style="color:#64748B;">Régimen (Hurst H)</div><div style="font-size:22px;color:#4FC3F7;font-weight:bold;">{h_val:.2f}</div><div style="font-size:12px;color:#90CAF9;">{res["regimen"]}</div></div>', unsafe_allow_html=True)
            c3.markdown(f'<div class="metric-card"><div style="color:#64748B;">Volatilidad ATR (14)</div><div style="font-size:22px;color:#FACC15;font-weight:bold;">{atr_pct:.2f}%</div><div style="font-size:12px;color:#64748B;">±${atr:{fmt_p}} / vela</div></div>', unsafe_allow_html=True)
            c4.markdown(f'<div class="metric-card"><div style="color:#64748B;">Fuerza Tendencia (ADX)</div><div style="font-size:22px;color:{"#00FF66" if ult["ADX14"]>=22 else "#94A3B8"};font-weight:bold;">{ult["ADX14"]:.1f}</div><div style="font-size:12px;color:#64748B;">{"Tendencia Activa" if ult["ADX14"]>=22 else "Mercado Lateral"}</div></div>', unsafe_allow_html=True)

            if res["alerta_clust"]:
                st.markdown(f'<div class="alert-warning"><b>⚠️ ALERTA DE CLUSTERING (Christoffersen p={p_val_ind:.4f}):</b> Rachas de volatilidad extrema detectadas. En perpetuos esto eleva el riesgo de mechas liquidadoras; reduce apalancamiento y amplía el Stop Loss.</div>', unsafe_allow_html=True)

            st.markdown("<br><h5>Desglose Multi-Factor</h5>", unsafe_allow_html=True)
            cd1, cd2 = st.columns([1.45, 1])
            with cd1:
                st.dataframe(res["desglose"], use_container_width=True, hide_index=True)
            with cd2:
                fsc, asc = plt.subplots(figsize=(6, 2.6))
                asc.barh(list(res["pts"].keys()), list(res["pts"].values()), color=["#00FF66" if v >= 0 else "#EF4444" for v in res["pts"].values()], alpha=0.85)
                asc.axvline(0, color="#94A3B8", lw=1)
                asc.set_xlim(-32, 32)
                asc.set_title("Contribución por Factor")
                asc.grid(True, axis='x', alpha=0.25)
                plt.tight_layout()
                st.pyplot(fsc)

            st.markdown("<hr><h4>Calculadora de Ejecución, Liquidación y Simulación First-Passage</h4>", unsafe_allow_html=True)
            p1, p2, p3, p4, p5 = st.columns(5)
            dir_t = p1.selectbox("Dirección:", ["LONG", "SHORT"], index=0 if res["score"] >= 0 else 1)
            margen = p2.number_input("Margen Inicial (USDT):", 10.0, value=200.0, step=50.0)
            lev = p3.slider("Apalancamiento (x):", 1, 50, 5, 1)
            mult_sl = p4.number_input("Stop Loss (x ATR):", 0.5, 6.0, 1.8, 0.1)
            rr = p5.number_input("Ratio R:R:", 0.5, 5.0, 2.0, 0.25)
            p6, p7, p8, p9 = st.columns(4)
            hor_v = p6.number_input(f"Horizonte ({lbl_hor}):", 3, 200, 24, 1)
            fee_tk = p7.number_input("Comisión Taker/lado (%):", 0.0, 0.5, 0.05, 0.01, format="%.3f")
            fund_8h = p8.number_input("Funding Rate c/8h (%):", -0.5, 0.5, 0.01, 0.005, format="%.4f")
            mmr_p = p9.number_input("Margen Mantenimiento (%):", 0.1, 5.0, 0.5, 0.1)

            d_sl = max(atr * mult_sl, spot * 0.002)
            d_tp = d_sl * rr
            mmr = mmr_p / 100.0
            if dir_t == "LONG":
                p_sl, p_tp = max(spot - d_sl, 1e-6), spot + d_tp
                p_liq = max(spot * (1.0 - 1.0 / lev + mmr), 0.0) if lev > 1 else 0.0
                sgn_f, var_rel = 1.0, res["var_l"]
            else:
                p_sl, p_tp = spot + d_sl, max(spot - d_tp, 1e-6)
                p_liq = spot * (1.0 + 1.0 / lev - mmr) if lev > 1 else spot * 100.0
                sgn_f, var_rel = -1.0, res["var_s"]

            n_fund = (hor_v * horas_vela) / 8.0
            fund_tot = sgn_f * fund_8h * n_fund
            fee_rt = fee_tk * 2.0
            lev_seg = max(1, int(np.floor((100.0 / max(atr_pct * 2.5, var_rel * 1.5, 1.0)) * (0.65 if res["alerta_clust"] else 0.85))))
            sf = simular_barrera_perpetuos(spot, dir_t, p_sl, p_tp, p_liq, rend_fut, dist_obj, unidad_var, hor_v, lev, fee_rt, fund_tot)

            r1, r2, r3, r4, r5 = st.columns(5)
            r1.markdown(f'<div class="metric-card"><div style="color:#64748B;">Entrada / Nocional</div><div style="font-size:19px;color:#4FC3F7;font-weight:bold;">${spot:{fmt_p}}</div><div style="font-size:12px;">Posición: ${margen*lev:,.0f} ({lev}x)</div></div>', unsafe_allow_html=True)
            r2.markdown(f'<div class="metric-card"><div style="color:#64748B;">Stop Loss</div><div style="font-size:19px;color:#FCA5A5;font-weight:bold;">${p_sl:{fmt_p}}</div><div style="font-size:12px;">Dist: {abs(p_sl/spot-1)*100:.2f}%</div></div>', unsafe_allow_html=True)
            r3.markdown(f'<div class="metric-card"><div style="color:#64748B;">Take Profit ({rr}R)</div><div style="font-size:19px;color:#00FF66;font-weight:bold;">${p_tp:{fmt_p}}</div><div style="font-size:12px;">Dist: {abs(p_tp/spot-1)*100:.2f}%</div></div>', unsafe_allow_html=True)
            r4.markdown(f'<div class="metric-card"><div style="color:#64748B;">Liquidación Est.</div><div style="font-size:19px;color:#EF4444;font-weight:bold;">${p_liq:{fmt_p}}</div><div style="font-size:12px;">Lev. Seguro Máx: {lev_seg}x</div></div>', unsafe_allow_html=True)
            r5.markdown(f'<div class="metric-card"><div style="color:#64748B;">EV Neto sobre Margen</div><div style="font-size:19px;color:{"#00FF66" if sf["ev_neto"]>0 else "#EF4444"};font-weight:bold;">{sf["ev_neto"]:+.2f}%</div><div style="font-size:12px;">Kelly 1/4: {sf["kelly_q"]:.1f}% cap.</div></div>', unsafe_allow_html=True)

            if (dir_t == "LONG" and p_liq >= p_sl) or (dir_t == "SHORT" and p_liq <= p_sl):
                st.markdown(f'<div class="alert-danger"><b>🛑 PELIGRO DE LIQUIDACIÓN:</b> Con {lev}x te liquidan (${p_liq:{fmt_p}}) <b>ANTES</b> de llegar al Stop Loss (${p_sl:{fmt_p}}). Baja el apalancamiento a <b>≤ {lev_seg}x</b>.</div>', unsafe_allow_html=True)
            elif lev > lev_seg:
                st.markdown(f'<div class="alert-warning"><b>⚠️ APALANCAMIENTO ALTO:</b> Para el ATR ({atr_pct:.2f}%) y VaR ({var_rel:.2f}%) actuales, el máximo prudente es <b>{lev_seg}x</b>.</div>', unsafe_allow_html=True)

            dfp = df_ind.tail(120)
            ffut, (af1, af2) = plt.subplots(2, 1, figsize=(13, 6.6), gridspec_kw={'height_ratios': [2.4, 1]})
            af1.plot(dfp.index, dfp['Close'], color="#E2E8F0", lw=1.7, label="Cierre")
            af1.plot(dfp.index, dfp['EMA21'], color="#00E5FF", lw=1.2, label="EMA 21")
            af1.plot(dfp.index, dfp['EMA50'], color="#FACC15", lw=1.2, ls="--", label="EMA 50")
            af1.plot(dfp.index, dfp['VWAP'], color="#C084FC", lw=1.2, ls=":", label="VWAP (20)")
            af1.fill_between(dfp.index, dfp['BB_LOW'], dfp['BB_UP'], color="#0284C7", alpha=0.10, label="Bollinger ±2σ")
            af1.axhline(p_tp, color="#00FF66", lw=1.5, ls="--", label=f"TP ${p_tp:{fmt_p}}")
            af1.axhline(p_sl, color="#FCA5A5", lw=1.5, ls="--", label=f"SL ${p_sl:{fmt_p}}")
            if lev > 1:
                af1.axhline(p_liq, color="#EF4444", lw=1.3, ls=":", label=f"LIQ ${p_liq:{fmt_p}}")
            af1.set_title(f"Mapa Táctico ({dir_t}) — Últimas {len(dfp)} velas")
            af1.set_ylabel("Precio ($)")
            af1.legend(frameon=False, loc="upper left", ncol=4, fontsize=8.5)
            af1.grid(True, alpha=0.2)
            af2.plot(dfp.index, dfp['RSI14'], color="#38BDF8", lw=1.4, label="RSI (14)")
            af2.axhline(70, color="#EF4444", lw=0.9, ls="--", alpha=0.7)
            af2.axhline(30, color="#00FF66", lw=0.9, ls="--", alpha=0.7)
            af2.set_ylim(0, 100)
            af2.set_ylabel("RSI")
            af2m = af2.twinx()
            w_bar = 0.6 * (dfp.index[1] - dfp.index[0]) if len(dfp) > 1 else 0.5
            af2m.bar(dfp.index, dfp['MACD_HIST'], color=["#00FF66" if v >= 0 else "#EF4444" for v in dfp['MACD_HIST']], alpha=0.35, width=w_bar)
            af2m.set_ylabel("MACD Hist", color="#94A3B8")
            af2.set_title("Osciladores (RSI 14 & MACD Hist)")
            af2.legend(frameon=False, loc="upper left")
            af2.grid(True, alpha=0.2)
            plt.tight_layout()
            st.pyplot(ffut)

            cb1, cb2 = st.columns(2)
            with cb1:
                fb, ab = plt.subplots(figsize=(6.5, 3.5))
                evs, prs = ["Take Profit", "Stop Loss", "Liquidación", "Abierta"], [sf["prob_tp"], sf["prob_sl"], sf["prob_liq"], sf["prob_open"]]
                bars = ab.bar(evs, prs, color=["#00FF66", "#FCA5A5", "#EF4444", "#4FC3F7"], alpha=0.88)
                for b, pv in zip(bars, prs):
                    ab.text(b.get_x() + b.get_width()/2, pv + 1.2, f"{pv:.1f}%", ha='center', color='#E2E8F0', fontweight='bold')
                ab.set_ylim(0, max(prs) + 14)
                ab.set_ylabel("Probabilidad (%)")
                ab.set_title(f"Probabilidades First-Passage ({hor_v} {lbl_hor})")
                ab.grid(True, axis='y', alpha=0.25)
                plt.tight_layout()
                st.pyplot(fb)
            with cb2:
                fp, ap = plt.subplots(figsize=(6.5, 3.5))
                ap.hist(sf["pnl"], bins=40, color="#075985", edgecolor="#0284C7", density=True, alpha=0.8)
                ap.axvline(0, color="#94A3B8", lw=1.2, ls=":")
                ap.axvline(sf["ev_neto"], color="#00E5FF", lw=2, label=f"EV Neto: {sf['ev_neto']:+.2f}%")
                ap.set_title(f"Distribución PnL sobre Margen (Win Rate: {sf['win_rate']:.1f}%)")
                ap.set_xlabel("PnL Neto (%) [Incl. Fees & Funding]")
                ap.legend(frameon=False)
                ap.grid(True, alpha=0.25)
                plt.tight_layout()
                st.pyplot(fp)
            st.caption(f"Costos integrados: Fees ida/vuelta = {fee_rt*lev:.2f}% del margen | Funding ({n_fund:.1f} ciclos 8h) = {fund_tot*lev:+.2f}% del margen. Modelo cuantitativo de soporte; no constituye asesoría financiera.")
        else:
            st.warning("Se requieren al menos 20 velas con precios válidos para el análisis de futuros perpetuos.")

    # --- TAB 1: DIAGNÓSTICO ---
    with tab1:
        c1, c2 = st.columns(2)
        xmin, xmax = min(data), max(data)
        xg = np.linspace(xmin - (xmax - xmin)*0.1, xmax + (xmax - xmin)*0.1, 500)
        with c1:
            f1, a1 = plt.subplots(figsize=(6, 4))
            a1.hist(data, bins=30, density=True, color="#075985", edgecolor="#0284C7", alpha=0.7, label="Empírica")
            if es_discreta:
                xd = np.unique(np.round(xg)).astype(int)
                a1.plot(xd, dist_obj.pmf(xd), color="#00E5FF", lw=2, marker="o", ms=4, label="Teórica (PMF)")
                a1.set_title(f"PMF - {dist_sel}")
            else:
                a1.plot(xg, dist_obj.pdf(xg), color="#00E5FF", lw=2.5, label="Teórica (PDF)")
                a1.set_title(f"PDF - {dist_sel}")
            a1.set_xlabel(etiqueta_var); a1.legend(frameon=False); a1.grid(True, alpha=0.3); st.pyplot(f1)
        with c2:
            f2, a2 = plt.subplots(figsize=(6, 4))
            a2.step(np.sort(data), np.arange(1, len(data)+1)/len(data), color="#0284C7", lw=2, label="Fn(x) Empírica")
            a2.plot(xg, cdf_ev(xg), color="#00E5FF", lw=2, ls="--", label="F(x) Teórica")
            a2.set_title("Distribución Acumulada (FDA)"); a2.set_xlabel(etiqueta_var); a2.legend(frameon=False); a2.grid(True, alpha=0.3); st.pyplot(f2)
        fc, ac = plt.subplots(figsize=(12, 3.2))
        ic = np.arange(len(lbl_c))
        ac.bar(ic - 0.19, f_obs_c, width=0.38, color="#0284C7", edgecolor="#4FC3F7", label="Observada (Oi)")
        ac.bar(ic + 0.19, f_exp_c, width=0.38, color="#1E293B", edgecolor="#00E5FF", hatch="//", label="Esperada (Ei)")
        ac.set_xticks(ic); ac.set_xticklabels(lbl_c, rotation=20, ha="right", fontsize=9)
        ac.set_title(f"Contraste Chi-cuadrada ({chi2_k} clases)"); ac.set_ylabel("Frecuencia"); ac.legend(frameon=False); ac.grid(True, alpha=0.2); st.pyplot(fc)
        if modo_est == "Automático (MLE)":
            p_fmt = " | ".join([f"{v:.4f}" if isinstance(v, (float, np.floating)) else str(v) for v in fit_params])
            st.markdown(f'<div class="well"><b>⚙️ Parámetros MLE ({dist_sel} — {etiqueta_var}):</b> {p_fmt}</div>', unsafe_allow_html=True)

    # --- TAB 2: BONDAD DE AJUSTE ---
    with tab2:
        st.markdown("<br><h4>Dictamen Triple de Bondad de Ajuste</h4>", unsafe_allow_html=True)
        r1, r2, r3 = st.columns(3)
        with r1:
            st.code(f"1. KOLMOGOROV-SMIRNOV\nModelo : {dist_sel}\nMuestra: {len(data)} | α={alpha}\nStat D : {ks_stat:.6f}\nP-Value: {ks_pval:.6e}\nVeredicto: {'NO RECHAZAR H0' if p_ks else 'RECHAZAR H0'}", language="text")
            st.markdown(f'<div class="{"alert-success" if p_ks else "alert-danger"}"><b>{"✅ K-S VALIDA H0" if p_ks else "❌ K-S RECHAZA H0"}:</b> p={ks_pval:.4g}</div>', unsafe_allow_html=True)
        with r2:
            st.code(f"2. CHI-CUADRADA (χ²)\nClases : {chi2_k} | gl={chi2_gl}\nCrítico: {chi2_crit:.4f}\nStat χ²: {chi2_stat:.4f}\nP-Value: {chi2_pval:.6e}\nVeredicto: {'NO RECHAZAR H0' if p_chi else 'RECHAZAR H0'}", language="text")
            st.markdown(f'<div class="{"alert-success" if p_chi else "alert-danger"}"><b>{"✅ CHI² VALIDA H0" if p_chi else "❌ CHI² RECHAZA H0"}:</b> p={chi2_pval:.4g}</div>', unsafe_allow_html=True)
        with r3:
            st.code(f"3. ANDERSON-DARLING (A²)\nÉnfasis: Colas extremas\nMuestra: {len(data)} | α={alpha}\nStat A²: {ad_stat:.4f}\nP-Value: {ad_pval:.6e}\nVeredicto: {'NO RECHAZAR H0' if p_ad else 'RECHAZAR H0'}", language="text")
            st.markdown(f'<div class="{"alert-success" if p_ad else "alert-danger"}"><b>{"✅ A-D VALIDA H0" if p_ad else "❌ A-D RECHAZA H0"}:</b> p={ad_pval:.4g}</div>', unsafe_allow_html=True)
        with st.expander("📋 Tabla de Frecuencias Chi-cuadrada"):
            st.dataframe(df_chi2, use_container_width=True, hide_index=True)

    # --- TAB 3: PRECIOS, VOLATILIDAD & ESTADÍSTICA ---
    with tab3:
        st.markdown(f"<br><h4>Métricas Descriptivas ({etiqueta_var})</h4>", unsafe_allow_html=True)
        m1, m2, m3, m4 = st.columns(4)
        m1.markdown(f'<div class="metric-card"><div style="color:#64748B;">Media (μ)</div><div style="font-size:23px;color:#4FC3F7;font-weight:bold;">{data.mean():.3f}{unidad_var}</div></div>', unsafe_allow_html=True)
        m2.markdown(f'<div class="metric-card"><div style="color:#64748B;">Desviación (σ)</div><div style="font-size:23px;color:#4FC3F7;font-weight:bold;">{data.std():.3f}{unidad_var}</div></div>', unsafe_allow_html=True)
        m3.markdown(f'<div class="metric-card"><div style="color:#64748B;">Asimetría</div><div style="font-size:23px;color:#4FC3F7;font-weight:bold;">{stats.skew(data):.2f}</div></div>', unsafe_allow_html=True)
        m4.markdown(f'<div class="metric-card"><div style="color:#64748B;">Curtosis (Exceso)</div><div style="font-size:23px;color:#4FC3F7;font-weight:bold;">{stats.kurtosis(data):.2f}</div></div>', unsafe_allow_html=True)
        if serie_precios_hist is not None and len(serie_precios_hist) >= 5:
            sma20 = serie_precios_hist.rolling(20, min_periods=1).mean()
            std20 = serie_precios_hist.rolling(20, min_periods=1).std().fillna(0)
            dd = ((serie_precios_hist - serie_precios_hist.cummax()) / serie_precios_hist.cummax()) * 100.0
            rc = serie_precios_hist.pct_change().dropna() * 100.0
            ewma = np.sqrt((rc ** 2).ewm(alpha=0.06, adjust=False).mean())
            sharpe = float((rc.mean() / rc.std()) * np.sqrt(velas_anio)) if rc.std() > 0 else 0.0
            ret_ac = float((serie_precios_hist.iloc[-1] / serie_precios_hist.iloc[0] - 1.0) * 100.0)
            k1, k2, k3, k4 = st.columns(4)
            k1.markdown(f'<div class="metric-card"><div style="color:#64748B;">Retorno Acumulado</div><div style="font-size:22px;color:{"#00FF66" if ret_ac>=0 else "#EF4444"};font-weight:bold;">{ret_ac:+.2f}%</div></div>', unsafe_allow_html=True)
            k2.markdown(f'<div class="metric-card"><div style="color:#64748B;">Sharpe Anualizado</div><div style="font-size:22px;color:#4FC3F7;font-weight:bold;">{sharpe:.2f}</div></div>', unsafe_allow_html=True)
            k3.markdown(f'<div class="metric-card"><div style="color:#64748B;">Max Drawdown</div><div style="font-size:22px;color:#EF4444;font-weight:bold;">{float(dd.min()):.2f}%</div></div>', unsafe_allow_html=True)
            k4.markdown(f'<div class="metric-card"><div style="color:#64748B;">Volatilidad EWMA</div><div style="font-size:22px;color:#90CAF9;font-weight:bold;">{float(ewma.iloc[-1]):.2f}%</div></div>', unsafe_allow_html=True)
            fp, (ap1, ap2) = plt.subplots(2, 1, figsize=(12, 6.2), gridspec_kw={'height_ratios': [2, 1]})
            ap1.plot(serie_precios_hist.index, serie_precios_hist.values, color="#00E5FF", lw=1.7, label="Precio ($)")
            ap1.plot(sma20.index, sma20.values, color="#38BDF8", lw=1.2, ls="--", label="SMA 20")
            ap1.fill_between(serie_precios_hist.index, (sma20 - 2*std20).values, (sma20 + 2*std20).values, color="#0284C7", alpha=0.18, label="Bollinger ±2σ")
            ap1.set_title("Precio Histórico y Bandas de Volatilidad"); ap1.legend(frameon=False, loc="upper left"); ap1.grid(True, alpha=0.25)
            ap2.plot(ewma.index, ewma.values, color="#4FC3F7", lw=1.4, label="EWMA (λ=0.94)")
            ap2d = ap2.twinx(); ap2d.fill_between(dd.index, dd.values, 0, color="#EF4444", alpha=0.22); ap2d.set_ylabel("Drawdown (%)", color="#FCA5A5")
            ap2.set_title("Volatilidad EWMA y Drawdown"); ap2.legend(frameon=False, loc="upper left"); ap2.grid(True, alpha=0.2)
            plt.tight_layout(); st.pyplot(fp)
        st.dataframe(pd.Series(data).describe(percentiles=[0.01, 0.05, 0.25, 0.5, 0.75, 0.95, 0.99]).to_frame(etiqueta_var).T, use_container_width=True)

    # --- TAB 4: BOOTSTRAP ---
    with tab4:
        st.markdown("<br><h4>Inferencia Bootstrap (Paramétrico & No Paramétrico)</h4>", unsafe_allow_html=True)
        n_boot = st.slider("Iteraciones Bootstrap (B):", 500, 5000, 1500, 500)
        bm, bs, bv, bc, db, pvb, crb = ejecutar_bootstrap_completo(data, dist_obj, cdf_ev, ks_stat, alpha, n_boot)
        il, ih = (alpha / 2.0) * 100.0, (1.0 - alpha / 2.0) * 100.0
        b1, b2, b3, b4 = st.columns(4)
        b1.markdown(f'<div class="metric-card"><div style="color:#64748B;">P-Value Boot K-S</div><div style="font-size:21px;color:{"#00FF66" if pvb>=alpha else "#FCA5A5"};font-weight:bold;">{pvb:.4f}</div><div style="font-size:12px;">Crítico D*: {crb:.4f}</div></div>', unsafe_allow_html=True)
        b2.markdown(f'<div class="metric-card"><div style="color:#64748B;">IC {(1-alpha)*100:.0f}% Media</div><div style="font-size:19px;color:#4FC3F7;font-weight:bold;">[{np.percentile(bm,il):.3f}, {np.percentile(bm,ih):.3f}]{unidad_var}</div><div style="font-size:12px;">Media: {bm.mean():.3f}{unidad_var}</div></div>', unsafe_allow_html=True)
        b3.markdown(f'<div class="metric-card"><div style="color:#64748B;">IC {(1-alpha)*100:.0f}% VaR</div><div style="font-size:19px;color:#FCA5A5;font-weight:bold;">[{np.percentile(bv,il):.2f}, {np.percentile(bv,ih):.2f}]{unidad_var}</div><div style="font-size:12px;">Media VaR: {bv.mean():.2f}{unidad_var}</div></div>', unsafe_allow_html=True)
        b4.markdown(f'<div class="metric-card"><div style="color:#64748B;">IC {(1-alpha)*100:.0f}% CVaR</div><div style="font-size:19px;color:#EF4444;font-weight:bold;">[{np.percentile(bc,il):.2f}, {np.percentile(bc,ih):.2f}]{unidad_var}</div><div style="font-size:12px;">Media CVaR: {bc.mean():.2f}{unidad_var}</div></div>', unsafe_allow_html=True)
        fbt, (ab1, ab2) = plt.subplots(1, 2, figsize=(13, 4))
        ab1.hist(db, bins=35, color="#075985", edgecolor="#0284C7", density=True, alpha=0.8, label="D* Simulado")
        ab1.axvline(ks_stat, color="#00E5FF", lw=2.3, label=f"D Obs ({ks_stat:.4f})"); ab1.axvline(crb, color="#EF4444", lw=2, ls="--", label=f"Crítico ({crb:.4f})")
        ab1.set_title("Bootstrap Paramétrico (K-S)"); ab1.legend(frameon=False); ab1.grid(True, alpha=0.25)
        ab2.hist(bv, bins=35, color="#0F172A", edgecolor="#38BDF8", density=True, alpha=0.85, label="VaR Boot")
        ab2.axvline(bv.mean(), color="#00E5FF", lw=2, label=f"Media: {bv.mean():.2f}{unidad_var}")
        ab2.axvline(np.percentile(bv, il), color="#FCA5A5", lw=2, ls="--", label=f"IC Inf: {np.percentile(bv, il):.2f}")
        ab2.axvline(np.percentile(bv, ih), color="#00FF66", lw=2, ls="--", label=f"IC Sup: {np.percentile(bv, ih):.2f}")
        ab2.set_title(f"Bootstrap No Paramétrico VaR ({(1-alpha)*100:.0f}%)"); ab2.legend(frameon=False); ab2.grid(True, alpha=0.25)
        plt.tight_layout(); st.pyplot(fbt)

    # --- TAB 5: MONTE CARLO & GBM ---
    with tab5:
        st.markdown("<br><h4>Motor de Proyección Estocástica (Monte Carlo / GBM / Bootstrap)</h4>", unsafe_allow_html=True)
        if mod_val:
            st.success(f"Modelo validado ({criterio_mc}).")
            m1, m2, m3, m4 = st.columns(4)
            met_mc = m1.selectbox("Proceso:", [f"Distribución Ajustada ({dist_sel})", "Movimiento Browniano Geométrico (GBM)", "Bootstrap Histórico (No Paramétrico)"])
            n_paths = m2.number_input("Trayectorias:", 100, 50000, 3000, 1000)
            n_steps = m3.number_input(f"Horizonte ({lbl_hor}):", 5, 1000, 60)
            p_ini = m4.number_input("Precio Spot (S0):", 0.0001, value=p0_default, step=1.0)
            if st.button("🎲 Ejecutar Simulación"):
                rb = serie_rend_hist.values if (serie_rend_hist is not None and len(serie_rend_hist) >= 2) else data
                if met_mc == "Movimiento Browniano Geométrico (GBM)":
                    mu_d, sg_d = np.mean(rb) / 100.0, np.std(rb, ddof=1) / 100.0
                    paths = p_ini * np.cumprod(np.exp((mu_d - 0.5*sg_d**2) + sg_d*np.random.standard_normal((int(n_steps), int(n_paths)))), axis=0)
                elif met_mc == "Bootstrap Histórico (No Paramétrico)":
                    paths = p_ini * np.cumprod(np.maximum(1.0 + np.random.choice(rb, (int(n_steps), int(n_paths)), replace=True)/100.0, 0.0), axis=0)
                else:
                    if unidad_var == "$":
                        sr = dist_obj.rvs((int(n_steps), int(n_paths)))
                        rets = (np.mean(rb)/100.0) + ((sr - np.mean(data)) / max(np.std(data, ddof=1), 1e-6)) * (np.std(rb, ddof=1)/100.0 if len(rb) >= 2 else 0.02)
                    else:
                        rets = dist_obj.rvs((int(n_steps), int(n_paths))) / 100.0
                    paths = p_ini * np.cumprod(np.maximum(1.0 + rets, 0.0), axis=0)
                fp_mc = paths[-1, :]
                v95 = float(np.percentile(fp_mc, alpha*100))
                cv95 = float(fp_mc[fp_mc <= v95].mean()) if np.any(fp_mc <= v95) else v95
                m95 = float(np.percentile(fp_mc, (1-alpha)*100))
                p_up = float(np.mean(fp_mc > p_ini)*100)
                f4, (a4a, a4b) = plt.subplots(1, 2, figsize=(14, 4.8))
                a4a.plot(paths[:, :min(int(n_paths), 300)], color="#0284C7", alpha=0.03)
                a4a.plot(paths.mean(axis=1), color="#00E5FF", lw=2, label="S(t) Esperado"); a4a.axhline(p_ini, color="#64748B", ls=":", label="S(0)")
                a4a.set_title(f"Trayectorias ({met_mc})"); a4a.set_xlabel(lbl_hor); a4a.legend(frameon=False); a4a.grid(True, alpha=0.2)
                a4b.hist(fp_mc, bins=50, color="#0F172A", edgecolor="#0284C7", density=True)
                a4b.axvline(fp_mc.mean(), color="#00E5FF", lw=2, label=f"Media: ${fp_mc.mean():.2f}")
                a4b.axvline(v95, color="#FCA5A5", lw=2, ls="--", label=f"VaR: ${v95:.2f}")
                a4b.axvline(m95, color="#00FF66", lw=2, ls="--", label=f"Mejor Esc: ${m95:.2f}")
                a4b.set_title(f"Terminal (T={int(n_steps)}) — P(Subida)={p_up:.1f}%"); a4b.legend(frameon=False); a4b.grid(True, alpha=0.2)
                plt.tight_layout(); st.pyplot(f4)
                x1, x2, x3, x4, x5 = st.columns(5)
                x1.markdown(f'<div class="metric-card"><div style="color:#64748B;">E[S(T)]</div><div style="font-size:21px;color:#4FC3F7;font-weight:bold;">${fp_mc.mean():.2f}</div></div>', unsafe_allow_html=True)
                x2.markdown(f'<div class="metric-card"><div style="color:#64748B;">P(S(T)>S0)</div><div style="font-size:21px;color:{"#00FF66" if p_up>=50 else "#EF4444"};font-weight:bold;">{p_up:.1f}%</div></div>', unsafe_allow_html=True)
                x3.markdown(f'<div class="metric-card"><div style="color:#64748B;">VaR</div><div style="font-size:21px;color:#FCA5A5;font-weight:bold;">${v95:.2f}</div></div>', unsafe_allow_html=True)
                x4.markdown(f'<div class="metric-card"><div style="color:#64748B;">CVaR</div><div style="font-size:21px;color:#EF4444;font-weight:bold;">${cv95:.2f}</div></div>', unsafe_allow_html=True)
                x5.markdown(f'<div class="metric-card"><div style="color:#64748B;">Mejor Esc.</div><div style="font-size:21px;color:#00FF66;font-weight:bold;">${m95:.2f}</div></div>', unsafe_allow_html=True)
                buf = io.StringIO(); pd.DataFrame(paths).to_csv(buf, index=False)
                st.download_button("📥 Exportar Trayectorias (CSV)", buf.getvalue(), "simulacion_monte_carlo.csv", "text/csv")
        else:
            st.markdown(f'<div class="alert-danger"><b>🛑 Bloqueado:</b> El modelo no supera el criterio ({criterio_mc}) para α={alpha}.</div>', unsafe_allow_html=True)

    # --- TAB 6: BACKTESTING ---
    with tab6:
        st.markdown("<br><h4>Backtesting Regulatorio: Kupiec (POF) y Christoffersen</h4>", unsafe_allow_html=True)
        n_obs = len(data); n_exc = int(np.sum(data < var_teo)); tasa = n_exc / n_obs
        try: p_kup = stats.binomtest(n_exc, n_obs, alpha, alternative='two-sided').pvalue
        except AttributeError: p_kup = stats.binom_test(n_exc, n_obs, alpha, alternative='two-sided')
        b1, b2, b3, b4 = st.columns(4)
        b1.markdown(f'<div class="metric-card"><div style="color:#64748B;">VaR Modelo vs Normal</div><div style="font-size:20px;color:#4FC3F7;font-weight:bold;">{var_teo:.2f}{unidad_var} <span style="font-size:13px;color:#90CAF9;">(Norm: {var_norm:.2f})</span></div></div>', unsafe_allow_html=True)
        b2.markdown(f'<div class="metric-card"><div style="color:#64748B;">Excepciones</div><div style="font-size:22px;color:{"#00FF66" if p_kup>=0.05 else "#EF4444"};font-weight:bold;">{n_exc} <span style="font-size:13px;color:#64748B;">/ {n_obs*alpha:.1f} esp.</span></div></div>', unsafe_allow_html=True)
        b3.markdown(f'<div class="metric-card"><div style="color:#64748B;">P-Value Kupiec</div><div style="font-size:22px;color:{"#00FF66" if p_kup>=0.05 else "#EF4444"};font-weight:bold;">{p_kup:.4f}</div></div>', unsafe_allow_html=True)
        b4.markdown(f'<div class="metric-card"><div style="color:#64748B;">P-Value Christoffersen</div><div style="font-size:22px;color:{"#00FF66" if p_val_ind>=0.05 else "#FCA5A5"};font-weight:bold;">{p_val_ind:.4f}</div></div>', unsafe_allow_html=True)
        f5, a5 = plt.subplots(figsize=(12, 3.8))
        a5.plot(data, color="#0284C7", alpha=0.6, lw=1, label=etiqueta_var)
        a5.axhline(var_teo, color="#EF4444", lw=2, ls="--", label=f"VaR {dist_sel} ({var_teo:.2f}{unidad_var})")
        a5.axhline(var_norm, color="#00E5FF", lw=1.4, ls=":", label=f"VaR Normal ({var_norm:.2f}{unidad_var})")
        idx_e = np.where(data < var_teo)[0]
        a5.scatter(idx_e, data[idx_e], color="#EF4444", s=24, zorder=5, label="Excepciones")
        a5.set_title("Histórico vs Barreras VaR"); a5.set_xlabel(f"Observaciones ({lbl_hor})"); a5.legend(frameon=False, loc="upper right"); a5.grid(True, alpha=0.2)
        st.pyplot(f5)
        v1, v2 = st.columns(2)
        v1.markdown(f'<div class="{"alert-success" if p_kup>=0.05 else "alert-danger"}"><b>{"🟢" if p_kup>=0.05 else "🔴"} KUPIEC:</b> {"Valida" if p_kup>=0.05 else "Rechaza"} H0 (p={p_kup:.4f}, tasa={tasa*100:.2f}%).</div>', unsafe_allow_html=True)
        v2.markdown(f'<div class="{"alert-success" if p_val_ind>=0.05 else "alert-danger"}"><b>{"🟢" if p_val_ind>=0.05 else "🔴"} CHRISTOFFERSEN:</b> {"Independientes" if p_val_ind>=0.05 else "Clustering detectado"} (p={p_val_ind:.4f}, n11={n11}).</div>', unsafe_allow_html=True)
else:
    st.warning("Se requieren al menos 2 datos numéricos válidos para procesar el modelo.")
