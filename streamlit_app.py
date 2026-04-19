"""
EUVL ACL Engineering Simulator
==============================
A Streamlit dashboard for process engineers to explore how a-C:H
amorphous carbon underlayer properties impact MOR (Metal Oxide Resist)
PR performance and patterning aging in 2nd-generation EUVL.

Launch:  streamlit run streamlit_app.py
"""
from __future__ import annotations
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

import acl_models as M
import visualizations as V

# ---------------------------------------------------------------
# Page config & styling
# ---------------------------------------------------------------
st.set_page_config(
    page_title="EUVL ACL Simulator",
    page_icon="◉",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    /* Main app palette - fab dashboard industrial */
    :root {
        --bg:      #0f1419;
        --panel:   #1a202c;
        --border:  #2d3748;
        --text:    #e2e8f0;
        --muted:   #94a3b8;
        --accent:  #14b8a6;
        --safe:    #10b981;
        --warn:    #f59e0b;
        --danger:  #ef4444;
    }
    .stApp { background: var(--bg); color: var(--text); }
    /* Headings */
    h1, h2, h3, h4 { color: var(--text) !important; font-family: 'JetBrains Mono','Courier New',monospace !important; letter-spacing: 0.02em; }
    h1 { border-bottom: 2px solid var(--accent); padding-bottom: 0.3em; }
    /* Metric cards */
    [data-testid="stMetricValue"] { color: var(--text) !important; font-family: 'JetBrains Mono', monospace !important; }
    [data-testid="stMetricLabel"] { color: var(--muted) !important; font-family: 'JetBrains Mono', monospace !important; font-size: 0.8em !important; text-transform: uppercase; letter-spacing: 0.08em; }
    [data-testid="stMetricDelta"] { font-family: 'JetBrains Mono', monospace !important; }
    /* Sidebar */
    [data-testid="stSidebar"] { background: #0a0e14; border-right: 1px solid var(--border); }
    [data-testid="stSidebar"] * { color: var(--text); }
    /* Tabs */
    .stTabs [data-baseweb="tab-list"] { gap: 6px; background: transparent; border-bottom: 1px solid var(--border); }
    .stTabs [data-baseweb="tab"] { background: transparent; color: var(--muted); border-radius: 4px 4px 0 0; padding: 10px 16px; font-family: 'JetBrains Mono', monospace; font-size: 0.88em; }
    .stTabs [aria-selected="true"] { background: var(--panel); color: var(--accent); border-bottom: 2px solid var(--accent); }
    /* Input widgets */
    .stSlider [data-baseweb="slider"] { color: var(--accent); }
    .stNumberInput input, .stSelectbox [data-baseweb="select"] { background: var(--panel) !important; color: var(--text) !important; border-color: var(--border) !important; }
    /* Expander */
    .streamlit-expanderHeader { background: var(--panel); color: var(--text) !important; border: 1px solid var(--border); }
    /* Code block */
    code { background: var(--panel); color: var(--accent); padding: 2px 6px; border-radius: 3px; }
    /* Divider */
    hr { border-color: var(--border); }
    /* Footer text */
    .small-caption { color: var(--muted); font-size: 0.8em; font-family: 'JetBrains Mono', monospace; }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

# ---------------------------------------------------------------
# Header
# ---------------------------------------------------------------
col_logo, col_title = st.columns([1, 6])
with col_logo:
    st.markdown("""
    <div style='padding-top: 14px; font-family: "JetBrains Mono", monospace; color: #14b8a6; font-size: 2.2em; font-weight: 800;'>
    ◉ ACL
    </div>
    """, unsafe_allow_html=True)
with col_title:
    st.markdown("""
    # EUVL Underlayer Engineering Simulator
    **2nd-gen EUVL · a-C:H underlayer ↔ MOR photoresist · patterning-aging workbench**
    """)

st.caption("Built on Robertson cluster model · Angus–Jansen network statistics · "
           "Phillips–Thorpe rigidity · Henke/CXRO EUV optics · "
           "Mott-VRH conduction · reaction–diffusion PEB PDE. See About tab for references.")

st.markdown("---")

# ---------------------------------------------------------------
# Sidebar — RECIPE inputs (engineer-friendly)
# ---------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🛠️ ACL RECIPE")
    st.caption("PECVD process inputs (CVD chamber settings)")

    preset = st.selectbox(
        "Preset",
        ["Custom", "Baseline (sp³-optimized)", "H-rich (soft DLC)",
         "Hard ta-C:H", "PLCH (polymer-like)"],
        help="Quick-load recipes. Selecting Custom keeps your current settings."
    )

    # Preset values
    if preset == "Baseline (sp³-optimized)":
        ch4_default = 0.35; bias_default = 150; temp_default = 300; thick_default = 40
    elif preset == "H-rich (soft DLC)":
        ch4_default = 0.65; bias_default = 60;  temp_default = 250; thick_default = 40
    elif preset == "Hard ta-C:H":
        ch4_default = 0.15; bias_default = 250; temp_default = 320; thick_default = 30
    elif preset == "PLCH (polymer-like)":
        ch4_default = 0.85; bias_default = 30;  temp_default = 180; thick_default = 50
    else:
        ch4_default = 0.35; bias_default = 150; temp_default = 300; thick_default = 40

    ch4_frac = st.slider("CH₄ / (CH₄ + C₂H₂ + Ar) ratio", 0.0, 1.0,
                         float(ch4_default), 0.05,
                         help="Higher CH₄ → more H incorporation")
    bias_W = st.slider("RF bias power [W]", 0, 400, int(bias_default), 10,
                       help="Higher bias → ion bombardment → H loss, sp³ increase")
    T_dep_C = st.slider("Substrate temperature [°C]", 100, 400,
                        int(temp_default), 10,
                        help="Higher T → H outgassing, graphitization")
    acl_thick = st.slider("ACL thickness [nm]", 10, 80,
                          int(thick_default), 2,
                          help="Typical 30–50 nm for EUVL hard-mask")

    st.markdown("---")
    st.markdown("### 🎯 PATTERNING")
    pitch_nm = st.slider("Pattern pitch [nm]", 20, 60, 28, 2)
    cd_target = st.slider("Target CD [nm]", 8, 30, 14, 1)
    dose = st.slider("Exposure dose [mJ/cm²]", 20, 80, 40, 2)

    st.markdown("---")
    st.markdown("### ⏳ AGING SCENARIO")
    storage_days = st.slider("Storage / queue time [days]", 0.0, 30.0, 7.0, 0.5,
                             help="Time between coat and develop (or post-exposure delay)")

    st.markdown("---")
    with st.expander("Advanced"):
        pr_thick = st.number_input("MOR PR thickness [nm]", 15, 60, 30, 2)
        T_peb = st.number_input("PEB temperature [°C]", 70, 150, 100, 5)
        T_peb_K = T_peb + 273.15

    st.markdown("---")
    st.markdown("#### 📊 Derived material")
    x_H = M.x_H_from_process(ch4_frac, bias_W, T_dep_C)
    f3 = float(M.f_sp3(x_H))
    E_young = float(M.young_modulus(x_H))
    rho = float(M.density(x_H))
    st.markdown(f"""
    <div style='font-family: JetBrains Mono, monospace; font-size: 0.9em; line-height: 1.7em;'>
    <code>x_H</code> &nbsp;= <b>{x_H:.3f}</b><br/>
    <code>f_sp³</code> = <b>{f3:.3f}</b><br/>
    <code>E</code> &nbsp;&nbsp;= <b>{E_young:.0f} GPa</b><br/>
    <code>ρ</code> &nbsp;&nbsp;= <b>{rho:.2f} g/cc</b>
    </div>
    """, unsafe_allow_html=True)

# ---------------------------------------------------------------
# Key derived values and status
# ---------------------------------------------------------------
rls_fresh = M.rls_metrics(x_H, acl_thick, dose, pitch_nm, storage_days=0.0)
rls_aged  = M.rls_metrics(x_H, acl_thick, dose, pitch_nm, storage_days=storage_days)
euv_abs = float(M.euv_absorption(x_H, acl_thick)) * 100
fom = M.composite_FOM(np.array([x_H]), storage_days=storage_days)
fom_total = float(fom['total'][0])

# ---------------------------------------------------------------
# Top KPI strip
# ---------------------------------------------------------------
k1, k2, k3, k4, k5 = st.columns(5)

with k1:
    delta = f"{rls_aged['E_size_drift_pct']:+.1f}%"
    st.metric("E-size drift", f"{rls_aged['E_size_aged']:.1f} mJ/cm²",
              delta=delta, delta_color="inverse",
              help="Dose-to-size. Positive drift = PR becoming slower (needs more dose).")
with k2:
    st.metric("σ LWR (aged)", f"{rls_aged['sigma_LER_aged']:.2f} nm",
              delta=f"{rls_aged['sigma_LER_aged']-rls_fresh['sigma_LER_fresh']:+.2f}",
              delta_color="inverse")
with k3:
    res = rls_aged['resolution_margin']
    st.metric("Resolution margin", f"{res:.1f} nm",
              delta=f"{res - rls_fresh['resolution_margin']:+.1f}",
              delta_color="normal")
with k4:
    st.metric("EUV absorbed (ACL)", f"{euv_abs:.1f}%",
              help="Fraction of incident 13.5-nm EUV absorbed in the ACL.")
with k5:
    rating = "EXCELLENT" if fom_total > 0.65 else \
             "GOOD" if fom_total > 0.55 else \
             "MARGINAL" if fom_total > 0.45 else "POOR"
    rating_col = "🟢" if fom_total > 0.65 else "🟡" if fom_total > 0.55 else \
                 "🟠" if fom_total > 0.45 else "🔴"
    st.metric(f"Composite FOM {rating_col}", f"{fom_total:.3f}",
              delta=rating, delta_color="off")

st.markdown("---")

# ---------------------------------------------------------------
# TABS
# ---------------------------------------------------------------
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "🧱 Material Properties",
    "📐 Depth Profile",
    "🔬 Pattern Viewer",
    "⏳ Aging Timeline",
    "⚖️ RLS Trilemma",
    "📋 About"
])

# ============== TAB 1 : Material Properties ==============
with tab1:
    st.subheader("a-C:H properties vs. H content")
    st.caption("Your recipe gives <code>x_H = {:.3f}</code>. Moving along each curve "
               "shows how properties change as CH₄ feedstock or bias ramps.".format(x_H),
               unsafe_allow_html=True)

    x_range = np.linspace(0.0, 0.55, 200)
    f3_arr = M.f_sp3(x_range)
    f2_arr = M.f_sp2(x_range)
    ratio_arr = f2_arr / np.clip(f3_arr, 1e-6, None)
    E_arr = M.young_modulus(x_range)
    rho_arr = M.density(x_range)
    Eg_arr = M.tauc_gap(x_range)
    sigma_arr = M.conductivity(x_range)
    abs_arr = M.euv_absorption(x_range, acl_thick) * 100
    _, ZCC_arr = M.mean_coordination(x_range)

    fig, axes = plt.subplots(2, 3, figsize=(14, 7), dpi=110)
    fig.patch.set_facecolor('#0f1419')

    def style_ax(ax, title, ylab):
        ax.set_facecolor('#0f1419')
        ax.set_title(title, color='#e2e8f0', fontsize=10.5, family='monospace', loc='left')
        ax.set_xlabel("$x_H$", color='#94a3b8', fontsize=9)
        ax.set_ylabel(ylab, color='#94a3b8', fontsize=9)
        ax.tick_params(colors='#94a3b8', labelsize=8)
        for s in ax.spines.values(): s.set_color('#2d3748')
        ax.grid(color='#2d3748', alpha=0.3)

    # Panel A: sp2/sp3 fractions
    ax = axes[0,0]
    ax.plot(x_range, f3_arr, color='#14b8a6', lw=2, label='$f_{sp^3}$')
    ax.plot(x_range, f2_arr, color='#f59e0b', lw=2, label='$f_{sp^2}$')
    ax.axvline(x_H, color='#ef4444', ls='--', alpha=0.6)
    ax.scatter([x_H], [f3], color='#ef4444', s=50, zorder=5)
    style_ax(ax, 'sp² / sp³ site fractions', 'Fraction')
    lg = ax.legend(facecolor='#1a202c', edgecolor='#2d3748', labelcolor='#e2e8f0', fontsize=9)

    # Panel B: Young's modulus
    ax = axes[0,1]
    ax.plot(x_range, E_arr, color='#14b8a6', lw=2)
    ax.axvline(x_H, color='#ef4444', ls='--', alpha=0.6)
    ax.scatter([x_H], [E_young], color='#ef4444', s=50, zorder=5)
    style_ax(ax, "Young's modulus", 'E [GPa]')

    # Panel C: Density
    ax = axes[0,2]
    ax.plot(x_range, rho_arr, color='#14b8a6', lw=2)
    ax.axvline(x_H, color='#ef4444', ls='--', alpha=0.6)
    ax.scatter([x_H], [rho], color='#ef4444', s=50, zorder=5)
    ax.axhspan(1.0, 1.6, alpha=0.05, color='#ef4444')
    ax.axhspan(1.6, 2.2, alpha=0.05, color='#f59e0b')
    ax.axhspan(2.2, 3.2, alpha=0.05, color='#10b981')
    style_ax(ax, 'Mass density', 'ρ [g/cc]')

    # Panel D: Tauc gap
    ax = axes[1,0]
    ax.plot(x_range, Eg_arr, color='#14b8a6', lw=2)
    ax.axvline(x_H, color='#ef4444', ls='--', alpha=0.6)
    style_ax(ax, 'Optical Tauc gap', '$E_g$ [eV]')

    # Panel E: EUV absorbance
    ax = axes[1,1]
    ax.plot(x_range, abs_arr, color='#14b8a6', lw=2)
    ax.axvline(x_H, color='#ef4444', ls='--', alpha=0.6)
    ax.scatter([x_H], [euv_abs], color='#ef4444', s=50, zorder=5)
    style_ax(ax, f'EUV absorbed (ACL = {acl_thick} nm)', 'Absorbed [%]')

    # Panel F: <Z_CC> with rigidity
    ax = axes[1,2]
    ax.plot(x_range, ZCC_arr, color='#14b8a6', lw=2)
    ax.axhline(2.4, color='#ef4444', ls=':', alpha=0.7, label='Phillips-Thorpe')
    ax.axvline(x_H, color='#ef4444', ls='--', alpha=0.6)
    style_ax(ax, 'C–C backbone coordination', r'$\langle Z_{CC} \rangle$')
    ax.legend(facecolor='#1a202c', edgecolor='#2d3748', labelcolor='#e2e8f0', fontsize=8)

    plt.tight_layout()
    st.pyplot(fig)

    # Property table
    st.markdown("#### Key properties at your recipe")
    props = pd.DataFrame({
        "Property": ["H atomic fraction x_H", "sp³ fraction f_sp³", "sp²/sp³ ratio",
                     "⟨Z_CC⟩ (Phillips-Thorpe)", "Young's modulus E",
                     "Bulk modulus K", "Density ρ", "Hardness H",
                     "Residual stress σ", "Tauc optical gap E_g",
                     "EUV absorbance (per nm)", "Electrical σ (300K)"],
        "Value": [
            f"{x_H:.3f}",
            f"{f3:.3f}",
            f"{(1-f3)/f3:.3f}",
            f"{M.mean_coordination(x_H)[1]:.3f}",
            f"{E_young:.0f} GPa",
            f"{float(M.bulk_modulus(x_H)):.0f} GPa",
            f"{rho:.2f} g/cc",
            f"{float(M.hardness(x_H)):.1f} GPa",
            f"{float(M.residual_stress(x_H)):.2f} GPa (comp.)",
            f"{float(M.tauc_gap(x_H)):.2f} eV",
            f"{float(M.euv_absorbance_per_nm(x_H))*100:.3f} %/nm",
            f"{float(M.conductivity(x_H)):.2e} S/m",
        ],
    })
    st.dataframe(props, use_container_width=True, hide_index=True)

# ============== TAB 2 : Depth Profile ==============
with tab2:
    st.subheader("z-depth profile through ACL")
    st.caption("z = 0 is the ACL / MOR-PR interface. z = -H is the substrate side. "
               "The subsurface densification zone (around z = -0.35·H) emerges "
               "from ion-subplantation during PECVD.")

    z_arr, f3_arr, ratio_arr, phi_arr, Eg_arr = M.depth_profile(acl_thick, x_H)
    fig, axes = plt.subplots(1, 4, figsize=(15, 4), dpi=110)
    fig.patch.set_facecolor('#0f1419')

    for ax, y, color, title, ylab in [
        (axes[0], f3_arr, '#14b8a6', 'Local $f_{sp^3}(z)$', '$f_{sp^3}$'),
        (axes[1], ratio_arr, '#f59e0b', 'sp² / sp³ ratio', 'ratio'),
        (axes[2], phi_arr, '#10b981', 'C–H participation $\\phi(z)$', '$\\phi$'),
        (axes[3], Eg_arr, '#ef4444', 'Local Tauc gap', '$E_g$ [eV]'),
    ]:
        ax.set_facecolor('#0f1419')
        ax.plot(z_arr, y, color=color, lw=2.2)
        ax.axvline(0, color='#94a3b8', ls=':', alpha=0.6)
        ax.axvline(-acl_thick, color='#94a3b8', ls=':', alpha=0.6)
        ax.set_xlabel('z [nm]  (0 = PR interface)', color='#94a3b8', fontsize=9)
        ax.set_ylabel(ylab, color='#94a3b8', fontsize=9)
        ax.set_title(title, color='#e2e8f0', fontsize=10.5, family='monospace', loc='left')
        ax.tick_params(colors='#94a3b8', labelsize=8)
        for s in ax.spines.values(): s.set_color('#2d3748')
        ax.grid(color='#2d3748', alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)

    st.markdown("""
    **Engineering interpretation:**
    - The sp³ peak in the middle is the **hard-mask core** — gives etch selectivity.
    - The H-rich top (near z = 0) acts as an **interface diffusion barrier** to the MOR PR.
    - The sp²-rich bottom (z = −H) maintains **electrical conductivity and adhesion** to the substrate.

    For a dual-layer gradient recipe, consider stacking **low-H ta-C (bottom 20 nm) + high-H a-C:H (top 20 nm)**.
    """)

# ============== TAB 3 : Pattern Viewer ==============
with tab3:
    st.subheader("Pattern visualization")
    st.caption("Left: top-down view of developed MOR lines. Right: cross-sectional "
               "stack. The orange band at the bottom of the PR lines marks the "
               "Sn-H contamination layer created by H migration from the ACL.")

    col_tv, col_xs = st.columns(2)
    with col_tv:
        fig_tv = V.render_top_view(
            pitch_nm=pitch_nm, cd_target_nm=cd_target,
            sigma_ler_nm=rls_aged['sigma_LER_aged'],
            cd_drift_pct=0.5 * rls_aged['E_size_drift_pct'],
            storage_days=storage_days,
            fov_nm=pitch_nm * 10,
        )
        st.pyplot(fig_tv, use_container_width=True)
    with col_xs:
        fig_xs = V.render_cross_section(
            pr_thick_nm=float(pr_thick), acl_thick_nm=float(acl_thick),
            sub_thick_nm=30.0, x_H=x_H, storage_days=storage_days,
            cd_nm=cd_target, pitch_nm=pitch_nm,
            fov_nm=pitch_nm * 10, sigma_ler_nm=rls_aged['sigma_LER_aged'],
        )
        st.pyplot(fig_xs, use_container_width=True)

    # LWR breakdown
    st.markdown("#### LWR source decomposition")
    ler_data = pd.DataFrame({
        "Source": ["Photon shot noise", "SE blur (from ACL)",
                   "Interface roughness", "Aging amplification"],
        "σ contribution [nm]": [
            f"{rls_aged['sigma_shot']:.3f}",
            f"{rls_aged['sigma_blur']:.3f}",
            f"{rls_aged['sigma_interf']:.3f}",
            f"{rls_aged['sigma_LER_aged'] - rls_aged['sigma_LER_fresh']:.3f}",
        ],
    })
    st.dataframe(ler_data, use_container_width=True, hide_index=True)

# ============== TAB 4 : Aging Timeline ==============
with tab4:
    st.subheader("Patterning aging timeline")
    st.caption("Visual time-lapse of how the MOR pattern degrades during "
               "storage. Orange = Sn-H contamination from ACL H migration.")

    fig_aging = V.render_aging_timelapse(
        x_H=x_H, acl_thick_nm=float(acl_thick), pr_thick_nm=float(pr_thick),
        pitch_nm=pitch_nm, cd_nm=cd_target,
    )
    st.pyplot(fig_aging, use_container_width=True)

    # Quantitative aging curves
    days = np.linspace(0, 30, 120)
    contam = np.array([float(M.sn_h_contamination(x_H, d)) for d in days]) * 100
    # dose & LWR
    aging_metrics = [M.rls_metrics(x_H, acl_thick, dose, pitch_nm, d) for d in days]
    drift = [m['E_size_drift_pct'] for m in aging_metrics]
    ler   = [m['sigma_LER_aged'] for m in aging_metrics]

    fig, axes = plt.subplots(1, 3, figsize=(14, 3.8), dpi=110)
    fig.patch.set_facecolor('#0f1419')
    for ax, y, color, title, ylab in [
        (axes[0], contam, '#ef4444', 'Sn–H contamination', '[%]'),
        (axes[1], drift,  '#f59e0b', 'E-size drift',        '[%]'),
        (axes[2], ler,    '#14b8a6', 'σ LWR',               '[nm]'),
    ]:
        ax.set_facecolor('#0f1419')
        ax.plot(days, y, color=color, lw=2.2)
        ax.axvline(storage_days, color='#e5e7eb', ls='--', alpha=0.5)
        ax.set_xlabel('days', color='#94a3b8', fontsize=9)
        ax.set_ylabel(ylab, color='#94a3b8', fontsize=9)
        ax.set_title(title, color='#e2e8f0', fontsize=10, family='monospace', loc='left')
        ax.tick_params(colors='#94a3b8', labelsize=8)
        for s in ax.spines.values(): s.set_color('#2d3748')
        ax.grid(color='#2d3748', alpha=0.3)
    plt.tight_layout()
    st.pyplot(fig)

    st.markdown("#### Current aging snapshot")
    c1, c2, c3, c4 = st.columns(4)
    with c1: st.metric("Day", f"{storage_days:.1f}")
    with c2: st.metric("Sn-H contam.", f"{rls_aged['sn_h_contam']*100:.2f} %")
    with c3: st.metric("E-size drift", f"{rls_aged['E_size_drift_pct']:+.2f} %")
    with c4: st.metric("σ LWR increase",
                       f"{rls_aged['sigma_LER_aged']-rls_aged['sigma_LER_fresh']:+.2f} nm")

# ============== TAB 5 : RLS Trilemma ==============
with tab5:
    st.subheader("RLS (Resolution-LWR-Sensitivity) trilemma")
    st.caption("The classical EUV trilemma. Fresh (green) vs. aged (red). "
               "Larger area = better overall performance.")

    col_tri, col_txt = st.columns([1, 1])
    with col_tri:
        fig_tri = V.render_rls_triangle(rls_fresh, rls_aged, pitch_nm=pitch_nm)
        st.pyplot(fig_tri, use_container_width=True)
    with col_txt:
        st.markdown("#### Fresh vs. aged comparison")
        compare = pd.DataFrame({
            "Metric": ["Resolution margin (nm)", "σ LWR (nm)",
                       "E-size (mJ/cm²)", "Sn-H contamination (%)"],
            "Fresh (day 0)": [
                f"{rls_fresh['resolution_margin']:.2f}",
                f"{rls_fresh['sigma_LER_fresh']:.2f}",
                f"{rls_fresh['E_size_fresh']:.1f}",
                "0.00",
            ],
            "Aged": [
                f"{rls_aged['resolution_margin']:.2f}",
                f"{rls_aged['sigma_LER_aged']:.2f}",
                f"{rls_aged['E_size_aged']:.1f}",
                f"{rls_aged['sn_h_contam']*100:.2f}",
            ],
            "Δ": [
                f"{rls_aged['resolution_margin']-rls_fresh['resolution_margin']:+.2f}",
                f"{rls_aged['sigma_LER_aged']-rls_fresh['sigma_LER_fresh']:+.2f}",
                f"{rls_aged['E_size_drift_pct']:+.2f}%",
                "—",
            ],
        })
        st.dataframe(compare, use_container_width=True, hide_index=True)

        st.markdown("#### Process recommendation")
        if x_H < 0.08:
            st.warning("⚠ x_H below practical PECVD limit. Film may delaminate due to high compressive stress.")
        elif 0.08 <= x_H <= 0.18:
            st.success("✅ x_H is in the optimal zone. sp³-rich, low shelf-life drift.")
        elif 0.18 < x_H <= 0.30:
            st.warning("⚠ Moderate H. Monitor queue-time strictly.")
        else:
            st.error("❌ High x_H — shelf-life drift will dominate. Reduce CH₄ or raise bias.")

    # Composite FOM strip along x_H for optimization
    st.markdown("---")
    st.markdown("#### Composite figure of merit vs. x_H")
    x_scan = np.linspace(0.02, 0.50, 120)
    fom_scan = M.composite_FOM(x_scan, storage_days=storage_days)
    fig, ax = plt.subplots(figsize=(12, 3.2), dpi=110)
    fig.patch.set_facecolor('#0f1419'); ax.set_facecolor('#0f1419')
    ax.plot(x_scan, fom_scan['total'], color='#14b8a6', lw=2.4, label='composite FOM')
    ax.fill_between(x_scan, 0, fom_scan['total'], color='#14b8a6', alpha=0.12)
    ax.axvline(x_H, color='#ef4444', ls='--', lw=1.5, alpha=0.7,
               label=f'your recipe x_H={x_H:.3f}')
    ax.axvspan(0.08, 0.18, color='#10b981', alpha=0.1, label='optimal zone')
    ax.set_xlabel('$x_H$', color='#94a3b8', fontsize=9)
    ax.set_ylabel('FOM (0-1)', color='#94a3b8', fontsize=9)
    ax.tick_params(colors='#94a3b8', labelsize=8)
    for s in ax.spines.values(): s.set_color('#2d3748')
    ax.grid(color='#2d3748', alpha=0.3)
    ax.legend(facecolor='#1a202c', edgecolor='#2d3748', labelcolor='#e2e8f0', fontsize=9)
    plt.tight_layout()
    st.pyplot(fig, use_container_width=True)

# ============== TAB 6 : About ==============
with tab6:
    st.markdown("""
    ### About this simulator

    **Purpose** — A workbench for process engineers to explore how the hydrogen
    content of a PECVD a-C:H ACL (amorphous-carbon underlayer) propagates
    through material properties, interfacial chemistry, and MOR photoresist
    performance in 2nd-generation EUVL.

    ### Physics models

    1. **Composition** — modified Angus–Jansen ternary network with
       `f_sp³(x_H) = f₀ + A·x_H·exp(-x_H/x_c)·(1 - x_H/x_max)`,
       calibrated to Robertson (Mater. Sci. Eng. R, 2002).

    2. **Rigidity** — Phillips–Thorpe constraint
       `⟨Z_CC⟩ = ⟨Z⟩ − x_H/(1−x_H) > 2.4` for mechanical stability.

    3. **Optical** — Tauc cluster model `E_g = 2|β|/√M`, with M the
       sp² cluster size; EUV n,k from Henke/CXRO atomic scattering
       factors (f1_C=6.0, f2_C=1.01 at 91.86 eV).

    4. **Electrical** — Mott variable-range hopping
       `σ(T) = σ₀·exp[-(T₀/T)^¼]`.

    5. **Aging** — H diffusion from ACL into PR modelled as semi-infinite
       1-D diffusion with erfc solution and a Sn-OH + H → Sn-H reduction
       with probability 0.3 per encounter. Baseline D_H = 10⁻⁴ nm²/s
       (Möller–Scherzer 1988; Wild–Koidl 1989).

    6. **RLS** — σ_LER² = σ_shot² + σ_blur² + σ_interface², with
       σ_blur proportional to the ACL's π-electron density.

    ### Inputs → outputs map

    - Recipe (CH₄ ratio / bias / T) → `x_H` via empirical PECVD mapping.
    - `x_H` → full set of material properties (Tab 1).
    - + geometry → depth profile (Tab 2).
    - + pitch/CD/dose → aerial-image + LER + CD (Tab 3).
    - + storage time → aged CD, drift, Sn-H contamination (Tab 4).
    - All combined → RLS trilemma radar (Tab 5).

    ### Limitations

    - 1-D along z. No lateral stochastics or full photon-by-photon MC.
    - Process → material mapping is empirical; re-calibrate against
      your tool's ERDA/EELS baseline before using quantitatively.
    - PEB reaction-diffusion uses phenomenological rate constants; for
      quantitative match, fit to isotope-labeled XPS depth profiling.

    ### References

    Key papers underpinning the models (full list in the companion report):
    Robertson, *Mater. Sci. Eng. R* 37 (2002); Ferrari & Robertson, *PRB* 61
    (2000); Angus & Jansen, *JVST A* 6 (1988); Phillips, *J. Non-Cryst.
    Solids* 34 (1979); Tauc et al., *Phys. Stat. Sol. (b)* 15 (1966);
    Henke et al., *ADNDT* 54 (1993); Kozawa & Tagawa, *JJAP* 49 (2010);
    Fallica et al., *J. Micro/Nanolith* 17 (2018).

    ---
    *Simulator by Claude (Anthropic). Built from the Opus 4.7 engineering analysis.
    Released for engineering exploration — not a substitute for plant-floor
    calibrated simulations.*
    """)

st.markdown("""
<p class='small-caption' style='text-align: center; padding-top: 24px; border-top: 1px solid #2d3748;'>
◉ EUVL ACL Simulator · Streamlit · built for 2nd-gen EUVL process engineers
</p>
""", unsafe_allow_html=True)
