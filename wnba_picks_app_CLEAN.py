import streamlit as st
import pandas as pd
import numpy as np

st.set_page_config(page_title="WNBA Picks Engine", layout="wide")

st.title("🏀 WNBA Picks Engine (Prototype)")
st.caption("Upload RotoWire predictions + Defense-vs-Position (G/F/C) CSVs to compute matchup-adjusted picks.")

# ---------------------- Utility functions ----------------------

def read_predictions(file) -> pd.DataFrame:
    df = pd.read_csv(file)
    # Normalize column names: lower_snake_case
    df.columns = [col.strip().replace("'", "").replace(" ", "_").lower() for col in df.columns]
    # Clean opponent like '@WAS' -> 'WAS'
    if 'opponent' in df.columns:
        df['opponent'] = df['opponent'].astype(str).str.replace('@', '', regex=False).str.strip().str.upper()
    # Ensure numeric types
    for col in ['line', 'prediction', 'rotowire_projection', 'weighted_hit_rate']:
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors='coerce')
    return df

def clean_dvp(file) -> pd.DataFrame:
    raw = pd.read_csv(file)
    # Some RW tables have headers in the first row; promote if needed
    if any(str(c).startswith('Unnamed') for c in raw.columns):
        new_cols = [str(x).strip() for x in raw.iloc[0].tolist()]
        df = raw.iloc[1:].copy()
        df.columns = new_cols
    else:
        df = raw.copy()
    # Standardize column names
    df.columns = [c.strip().replace('%', 'Pct').replace('.', '').replace(' ', '').upper() for c in df.columns]
    # Normalize TEAM / VSPOS names
    if 'TEAM' not in df.columns:
        for cand in ('TM', 'TEAM '):
            if cand in df.columns:
                df = df.rename(columns={cand: 'TEAM'})
                break
    if 'VSPOS' not in df.columns:
        for cand in ('VSPOS', 'VS_POS', 'VSPos', 'VS.POS'):
            if cand in df.columns:
                df = df.rename(columns={cand: 'VSPOS'})
                break
    # Clean values (use .str accessors on Series)
    if 'TEAM' in df.columns:
        df['TEAM'] = df['TEAM'].astype(str).str.strip().str.upper()
    if 'VSPOS' in df.columns:
        df['VSPOS'] = df['VSPOS'].astype(str).str.strip().str.upper().str[0]
    # Convert numeric columns
    for col in [c for c in df.columns if c not in ('TEAM', 'VSPOS')]:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    keep = ['TEAM', 'VSPOS', 'PTS', 'REB', 'AST', 'STL', 'BLK', '3PM', 'FGPct', 'FTPct', 'TO', '3PA', '3PPct', 'FGM', 'FGA', 'FTM', 'FTA']
    present = [c for c in keep if c in df.columns]
    return df[present]

def combine_dvp(d_g: pd.DataFrame | None, d_f: pd.DataFrame | None, d_c: pd.DataFrame | None):
    frames = []
    for df in (d_g, d_f, d_c):
        if df is not None and not df.empty:
            frames.append(df.copy())
    if not frames:
        empty_dvp = pd.DataFrame(columns=['TEAM', 'VSPOS'])
        empty_avg = pd.DataFrame(columns=['VSPOS', 'STAT', 'LEAGUE_AVG'])
        return empty_dvp, empty_avg
    dvp = pd.concat(frames, ignore_index=True).dropna(subset=['TEAM', 'VSPOS'])
    stat_cols = [c for c in dvp.columns if c not in ('TEAM', 'VSPOS')]
    league_avg = dvp.groupby('VSPOS')[stat_cols].mean(numeric_only=True).rename_axis(index='VSPOS').reset_index()
    league_avg = league_avg.melt(id_vars='VSPOS', var_name='STAT', value_name='LEAGUE_AVG')
    return dvp, league_avg

def pick_stat_for_market(market: str):
    m = (market or '').strip().lower()
    if m in ('points', 'pts'):
        return ['PTS']
    if m in ('rebounds', 'reb'):
        return ['REB']
    if m in ('assists', 'ast'):
        return ['AST']
    if m in ('steals', 'stl'):
        return ['STL']
    if m in ('blocks', 'blk'):
        return ['BLK']
    if m in ('3pt made', '3pm', 'three-pointers made'):
        return ['3PM']
    if m in ('pts+reb+ast', 'pra'):
        return ['PTS', 'REB', 'AST']
    return None

# Normalize edge by market "unit" so markets are comparable
def market_edge_unit(market: str) -> float:
    """
    Normalization unit so edges are comparable across markets.
    These are sensible defaults; we can learn from history later.
    """
    m = (market or '').strip().lower()
    if m in ('points', 'pts'):
        return 2.0      # ~2 pts considered a notable edge
    if m in ('rebounds', 'reb'):
        return 1.0      # ~1 reb
    if m in ('assists', 'ast'):
        return 1.0      # ~1 ast
    if m in ('3pt made', '3pm', 'three-pointers made'):
        return 0.5      # ~0.5 threes
    if m in ('pts+reb+ast', 'pra'):
        return 3.0      # ~3 PRA
    return 2.0          # fallback

def build_matchup_adjusted(df_pred: pd.DataFrame, dvp: pd.DataFrame, league_avg: pd.DataFrame, damp_k: float = 0.5) -> pd.DataFrame:
    df = df_pred.copy()
    needed_cols = {'position', 'rotowire_projection', 'line', 'market_name', 'opponent'}
    if not needed_cols.issubset(set(df.columns)):
        return pd.DataFrame()
    df['pos_key'] = df['position'].astype(str).str.upper().str[0]
    dvp_keyed = dvp.rename(columns={'TEAM': 'opponent'})
    merged = df.merge(dvp_keyed, how='left', left_on=['opponent', 'pos_key'], right_on=['opponent', 'VSPOS'], suffixes=('', '_DVP'))

    matchup_multiplier = []
    adj_projection = []
    edge_list = []
    norm_edge_list = []
    confidence = []
    whr_aligned_list = []   # NEW: store directional WHR for later filters

    for _, row in merged.iterrows():
        stats = pick_stat_for_market(row.get('market_name', ''))
        if not stats or pd.isna(row.get('rotowire_projection')) or pd.isna(row.get('line')):
            matchup_multiplier.append(np.nan); adj_projection.append(np.nan); edge_list.append(np.nan); norm_edge_list.append(np.nan); confidence.append(np.nan); whr_aligned_list.append(np.nan)
            continue

        # Opponent allowance vs league average
        opp_vals = []
        valid = True
        for s in stats:
            if s not in merged.columns or pd.isna(row.get(s)):
                valid = False
                break
            opp_vals.append(float(row.get(s)))
        if not valid:
            matchup_multiplier.append(np.nan); adj_projection.append(np.nan); edge_list.append(np.nan); norm_edge_list.append(np.nan); confidence.append(np.nan); whr_aligned_list.append(np.nan)
            continue
        opp_allowed = float(np.sum(opp_vals))

        la = 0.0
        for s in stats:
            la_row = league_avg[(league_avg['VSPOS'] == row['pos_key']) & (league_avg['STAT'] == s)]
            if la_row.empty:
                valid = False
                break
            la += float(la_row['LEAGUE_AVG'].iloc[0])
        if not valid or la == 0.0:
            matchup_multiplier.append(np.nan); adj_projection.append(np.nan); edge_list.append(np.nan); norm_edge_list.append(np.nan); confidence.append(np.nan); whr_aligned_list.append(np.nan)
            continue

        # Compute factor and dampen (using slider)
        factor = (opp_allowed - la) / la
        factor = float(np.clip(factor, -0.3, 0.3))
        mult = 1.0 + float(damp_k) * factor
        matchup_multiplier.append(mult)

        base_proj = float(row['rotowire_projection'])
        adj_proj = base_proj * mult
        adj_projection.append(adj_proj)
        ln = float(row['line'])
        edge = adj_proj - ln
        edge_list.append(edge)

        # Normalized edge (market-relative)
        unit = market_edge_unit(row.get('market_name', ''))
        if unit <= 0:
            unit = 1.0
        norm_edge = edge / unit
        norm_edge_list.append(norm_edge)

        # -------- Confidence with DIRECTIONAL WHR (works for Unders) --------
        # Sigmoid of normalized edge (units)
        tau = 1.0
        edge_strength = 1.0 / (1.0 + np.exp(-(norm_edge / tau)))

        # Directional WHR: if our side aligns with RW lean, use WHR; else use (100 - WHR); then shrink toward 50
        lean = str(row.get('lean', '')).strip().lower()
        want_more = edge > 0
        lean_more = (lean == 'more')
        raw_whr = row.get('weighted_hit_rate', np.nan)

        if pd.isna(raw_whr):
            whr_norm = 0.50
            whr_aligned = np.nan
        else:
            if (want_more and lean_more) or ((not want_more) and (lean == 'less')):
                whr_for_side = float(raw_whr)
            else:
                whr_for_side = 100.0 - float(raw_whr)
            base = whr_for_side / 100.0
            shrink = 0.6
            whr_norm = 0.50 + (base - 0.50) * (1.0 - shrink)
            whr_aligned = whr_for_side  # store as 0..100 on our side

        conf = 0.7 * edge_strength + 0.3 * whr_norm
        conf = float(np.clip(conf, 0.0, 1.0))
        confidence.append(conf)
        whr_aligned_list.append(whr_aligned)

    merged['matchup_multiplier'] = matchup_multiplier
    merged['adj_projection'] = adj_projection
    merged['edge'] = edge_list
    merged['edge_norm'] = norm_edge_list
    merged['confidence'] = confidence
    merged['whr_aligned'] = whr_aligned_list  # NEW

    merged['suggested'] = np.where(merged['edge'] > 0, 'More', np.where(merged['edge'] < 0, 'Less', 'Hold'))
    merged['prob'] = merged['confidence']
    b = 0.91  # -110 approx payout per $1
    p = merged['prob'].astype(float)
    merged['kelly_frac'] = ((p * (b + 1.0) - 1.0) / b).clip(lower=0.0)
    merged['kelly_frac'] = (0.25 * merged['kelly_frac']).round(3)  # 1/4 Kelly
    return merged

def rank_picks(merged: pd.DataFrame, min_conf: float = 0.6, top_n: int = 25) -> pd.DataFrame:
    if merged.empty:
        return merged.copy()

    # Thresholds expressed in "units" via edge_norm (so markets are comparable)
    def thresh_norm(row):
        """
        Normalized edge thresholds (units) for filtering.
        Overs have market-specific bars; Unders have their own bars.
        Rebound Overs are reinforced unless WHR/DvP support them.
        """
        m = str(row.get('market_name', '')).strip().lower()
        edge_u = float(row.get('edge_norm', 0.0))
        dvp_mult = float(row.get('matchup_multiplier', 1.0))
        whr = row.get('weighted_hit_rate', np.nan)
        whr = float(whr) if pd.notna(whr) else np.nan

        # Baselines for OVERS (units)
        if m in ('pts+reb+ast', 'pra'):
            over_base = 1.8
        elif m in ('points', 'pts'):
            over_base = 1.3
        elif m in ('assists', 'ast'):
            over_base = 1.2
        elif m in ('3pt made', '3pm', 'three-pointers made'):
            over_base = 1.6
        elif m in ('rebounds', 'reb'):
            over_base = 2.0
        else:
            over_base = 1.0

        # Reinforce REB Overs: tougher if WHR < 55 or matchup unfriendly; small bonus if very friendly
        if m in ('rebounds', 'reb') and edge_u >= 0:
            if not np.isnan(whr) and whr < 55:
                over_base += 0.2
            if dvp_mult < 1.00:
                over_base += 0.2
            elif dvp_mult > 1.05:  # very friendly
                over_base -= 0.1

        # DvP-driven tweak for OVERS (stronger)
        if edge_u >= 0:
            if dvp_mult > 1.05:          # clearly friendly
                over_base -= 0.15
            elif dvp_mult < 1.00:        # unfriendly
                over_base += 0.30

        # Baselines for UNDERS (units) + DvP mirror
        if m in ('pts+reb+ast', 'pra'):
            under_base = 1.2
        elif m in ('points', 'pts'):
            under_base = 1.0
        elif m in ('assists', 'ast'):
            under_base = 0.9
        elif m in ('3pt made', '3pm', 'three-pointers made'):
            under_base = 0.5
        elif m in ('rebounds', 'reb'):
            under_base = 0.8
        else:
            under_base = 1.0

        if edge_u < 0:
            if dvp_mult < 0.95:       # tough matchup (good for Unders)
                under_base -= 0.15
            elif dvp_mult > 1.00:     # friendly matchup (bad for Unders)
                under_base += 0.15

        return over_base if edge_u >= 0 else under_base

    merged = merged.copy()
    if 'edge_norm' not in merged.columns:
        merged['edge_norm'] = merged['edge']

    merged['edge_thresh'] = merged.apply(thresh_norm, axis=1)

    # Rank by confidence × normalized edge (not raw edge), DvP-aware
    df = merged[(merged['confidence'] >= min_conf) & (merged['edge_norm'].abs() >= merged['edge_thresh'])].copy()
    if df.empty:
        return df

    if 'matchup_multiplier' in df.columns and 'edge' in df.columns:
        # For Overs: positive DvP helps; for Unders: negative DvP helps
        dvp_bonus = np.where(df['edge'] > 0,
                             df['matchup_multiplier'] - 1.0,   # Overs like >1.0
                             1.0 - df['matchup_multiplier'])    # Unders like <1.0
        dvp_factor = np.clip(1.0 + dvp_bonus, 0.85, 1.15)
        df['score'] = df['confidence'] * df['edge_norm'].abs() * dvp_factor
    else:
        df['score'] = df['confidence'] * df['edge_norm'].abs()

    # Reason column to explain each pick
    def explain_row(r):
        parts = []
        if 'matchup_multiplier' in r and pd.notna(r['matchup_multiplier']):
            pct = (float(r['matchup_multiplier']) - 1.0) * 100.0
            parts.append(f"DvP {pct:+.0f}%")
        if 'rotowire_projection' in r and 'line' in r and pd.notna(r['rotowire_projection']) and pd.notna(r['line']):
            parts.append(f"Proj {float(r['rotowire_projection']):.2f} vs line {float(r['line']):.2f}")
        if 'weighted_hit_rate' in r and pd.notna(r['weighted_hit_rate']):
            parts.append(f"WHR {float(r['weighted_hit_rate']):.0f}%")
        return " | ".join(parts)

    df['reason'] = df.apply(explain_row, axis=1)

    keep_cols = [
        'player', 'position', 'team', 'opponent', 'date', 'time', 'market_name', 'site',
        'line', 'rotowire_projection', 'matchup_multiplier', 'adj_projection',
        'edge', 'edge_norm', 'weighted_hit_rate', 'confidence', 'prob', 'suggested',
        'kelly_frac', 'reason'
    ]
    present = [c for c in keep_cols if c in df.columns]
    df = df.sort_values(['score', 'confidence', 'edge_norm'], ascending=[False, False, False])
    return df[present].head(top_n)

def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode('utf-8')

# ---------------------- Sidebar inputs ----------------------
st.sidebar.header("Inputs")
pred_file = st.sidebar.file_uploader("RotoWire Predictions CSV", type=["csv"])

col1, col2, col3 = st.sidebar.columns(3)
g_file = col1.file_uploader("DVP - G", type=["csv"], key="gfile")
f_file = col2.file_uploader("DVP - F", type=["csv"], key="ffile")
c_file = col3.file_uploader("DVP - C", type=["csv"], key="cfile")

st.sidebar.header("Filters")
min_conf = st.sidebar.slider("Minimum confidence", 0.0, 1.0, 0.6, 0.01)
top_n = st.sidebar.slider("Top N picks", 5, 100, 25, 1)

# NEW: guards against low-history / noisy matchup and fragile minutes
min_whr = st.sidebar.slider("Minimum Weighted Hit Rate (%)", 0, 100, 50, 1)
min_minutes = st.sidebar.slider("Minimum projected minutes (if available)", 0, 40, 22, 1)
damp_k = st.sidebar.slider("Matchup dampening (0=off, 1=full)", 0.0, 1.0, 0.35, 0.05)

run = st.sidebar.button("Compute Picks")

# ---------------------- Main logic ----------------------
if run:
    if pred_file is None:
        st.error("Please upload the RotoWire predictions CSV.")
    else:
        pred = read_predictions(pred_file)
        d_g = clean_dvp(g_file) if g_file else None
        d_f = clean_dvp(f_file) if f_file else None
        d_c = clean_dvp(c_file) if c_file else None
        dvp, league_avg = combine_dvp(d_g, d_f, d_c)

        if dvp.empty:
            st.warning("No DVP files provided. The app will compute picks without matchup adjustments.")
            dvp = pd.DataFrame(columns=['TEAM', 'VSPOS'])
            league_avg = pd.DataFrame(columns=['VSPOS', 'STAT', 'LEAGUE_AVG'])

        merged = build_matchup_adjusted(pred, dvp, league_avg, damp_k=damp_k)
        if merged.empty:
            st.error("Could not compute matchup-adjusted projections. Check that the predictions CSV has required columns like 'position', 'line', 'rotowire_projection'.")
        else:
            # --- WHR gate uses directional WHR aligned to our suggested side ---
            if {'whr_aligned','edge_norm','matchup_multiplier','edge'}.issubset(merged.columns):
                strong_edge_units = 2.0      # elite edge in normalized units
                strong_dvp_mult   = 1.08     # ~ +8% DvP
                whr_ok  = merged['whr_aligned'] >= min_whr
                edge_ok = merged['edge_norm'].abs() >= strong_edge_units
                dvp_ok  = (merged['edge'] > 0) & (merged['matchup_multiplier'] >= strong_dvp_mult)  # overs only
                merged  = merged[whr_ok | edge_ok | dvp_ok]
            elif 'weighted_hit_rate' in merged.columns:
                merged = merged[merged['weighted_hit_rate'] >= min_whr]

            # Minutes floor
            if min_minutes > 0:
                for mcol in ['minutes', 'mins', 'proj_minutes', 'projected_minutes']:
                    if mcol in merged.columns:
                        merged[mcol] = pd.to_numeric(merged[mcol], errors='coerce')
                        merged = merged[merged[mcol] >= min_minutes]
                        break

            # --- DvP sanity filter for OVERS ---
            # Drop Overs with negative DvP unless edge is elite or WHR (aligned) is strong
            if {'edge','edge_norm','matchup_multiplier','whr_aligned'}.issubset(merged.columns):
                overs = merged['edge'] > 0
                dvp_neg = merged['matchup_multiplier'] < 1.0
                elite_edge = merged['edge_norm'].abs() >= 2.2
                strong_whr = merged['whr_aligned'] >= 60
                keep = (~overs) | (~dvp_neg) | elite_edge | strong_whr
                merged = merged[keep]

            # --- DvP sanity filter for UNDERS (mirror) ---
            if {'edge','edge_norm','matchup_multiplier','whr_aligned'}.issubset(merged.columns):
                unders      = merged['edge'] < 0
                dvp_pos     = merged['matchup_multiplier'] > 1.0  # friendly matchup hurts Unders
                elite_edge  = merged['edge_norm'].abs() >= 2.2
                strong_whrd = merged['whr_aligned'] >= 60
                keep_u      = (~unders) | (~dvp_pos) | elite_edge | strong_whrd
                merged      = merged[keep_u]

            st.subheader("Top Picks")
            ranked = rank_picks(merged, min_conf=min_conf, top_n=top_n)
            if ranked.empty:
                st.info("No picks met the thresholds. Try lowering the minimum confidence or WHR, or reduce dampening.")
            else:
                st.dataframe(ranked, use_container_width=True, height=480)

                with st.expander("Top Overs / Top Unders"):
                    st.write("**Top Overs**")
                    st.dataframe(ranked[ranked['edge'] > 0].head(10), use_container_width=True, height=260)
                    st.write("**Top Unders**")
                    st.dataframe(ranked[ranked['edge'] < 0].head(10), use_container_width=True, height=260)

            st.subheader("Full Merged Data (with matchup features)")
            st.dataframe(merged, use_container_width=True, height=360)

            st.download_button("⬇️ Download Top Picks (CSV)", data=to_csv_bytes(ranked), file_name="best_picks.csv", mime="text/csv", disabled=ranked.empty)
            st.download_button("⬇️ Download Full Merged (CSV)", data=to_csv_bytes(merged), file_name="merged_with_matchup.csv", mime="text/csv")
else:
    st.info("Upload your files in the sidebar, tweak thresholds, then click **Compute Picks**.")
    st.write("**Inputs expected:**")
    st.markdown(
        """
- **Predictions CSV** from RotoWire with columns like: `Player`, `Position`, `Team`, `Opponent`, `Market Name`, `Line`, `RotoWire Projection`, `Weighted Hit Rate`, `Lean`.
- **Defense-vs-Position CSVs** for **G**, **F**, **C** with columns like: `Team`, `Vs. Pos`, `PTS`, `REB`, `AST`, `3PM`, etc.
"""
    )
