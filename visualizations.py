"""
visualizations.py — Top-view and cross-section visualizations that
degrade with simulated patterning aging.

Rendered as matplotlib figures so Streamlit can embed them.
"""
from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Rectangle, FancyBboxPatch
from matplotlib.colors import LinearSegmentedColormap

# Color palette (fab-dashboard industrial)
CLR = {
    'pr_fresh':   '#2d5f8b',   # deep blue: fresh Sn-OH MOR
    'pr_aged':    '#8b6f47',   # brown: Sn-H contaminated
    'pr_bottom':  '#c97b3c',   # orange: aged bottom layer
    'acl_top':    '#3a3a3a',   # dark: ACL top
    'acl_mid':    '#2a2a2a',   # darker: sub-surface densified
    'acl_bot':    '#4a4a4a',   # lighter: graphitic bottom
    'substrate':  '#6b7280',   # silicon grey
    'bg':         '#0f1419',   # dashboard background
    'line':       '#e5e7eb',
    'accent':     '#14b8a6',   # teal accent
    'danger':     '#ef4444',
    'warning':    '#f59e0b',
    'safe':       '#10b981',
}

# ---------------------------------------------------------------
# Top view — line/space pattern with increasing LER on aging
# ---------------------------------------------------------------
def render_top_view(pitch_nm: float = 28.0,
                    cd_target_nm: float = 14.0,
                    sigma_ler_nm: float = 1.5,
                    cd_drift_pct: float = 0.0,
                    storage_days: float = 0.0,
                    n_lines: int = 8,
                    fov_nm: float = 280.0,
                    random_seed: int = 42):
    """
    Render a top-down SEM-like view of a line/space pattern.
    Lines get rougher and CD drifts with storage time.
    """
    rng = np.random.default_rng(random_seed + int(storage_days))

    fig, ax = plt.subplots(figsize=(7.0, 5.0), dpi=120)
    fig.patch.set_facecolor(CLR['bg'])
    ax.set_facecolor(CLR['bg'])

    # Dimensions
    y_samples = 600
    y = np.linspace(0, fov_nm, y_samples)
    cd_actual = cd_target_nm * (1 + cd_drift_pct / 100.0)

    # Place lines centered
    total_line_space = n_lines * pitch_nm
    x_offset = (fov_nm - total_line_space) / 2.0

    # Correlation length for LER (physical: ~20 nm is typical)
    xi = 20.0
    n_samples = len(y)
    # Generate spatially-correlated Gaussian noise (exponential correlation)
    def correlated_noise(sigma, xi, n):
        # Generate by convolving white noise with Gaussian kernel
        raw = rng.standard_normal(n)
        k = int(xi / (y[1] - y[0]))
        if k < 1: return raw * sigma
        kernel = np.exp(-np.arange(-3*k, 3*k+1)**2 / (2 * k**2))
        kernel /= kernel.sum()
        conv = np.convolve(raw, kernel, mode='same')
        # Normalize so std matches desired sigma
        return conv / (np.std(conv) + 1e-9) * sigma

    for i in range(n_lines):
        x_center = x_offset + i * pitch_nm + pitch_nm / 2
        # Independent edges
        left_edge  = x_center - cd_actual/2 + correlated_noise(sigma_ler_nm, xi, n_samples)
        right_edge = x_center + cd_actual/2 + correlated_noise(sigma_ler_nm, xi, n_samples)

        # Build polygon for line
        xs = np.concatenate([left_edge, right_edge[::-1]])
        ys = np.concatenate([y, y[::-1]])

        # Color reflects aging (fresh blue → aged brown)
        t = np.clip(storage_days / 30.0, 0, 1)
        r = int(45 + (139-45)*t);  g = int(95 + (111-95)*t);  b = int(139 + (71-139)*t)
        color = f'#{r:02x}{g:02x}{b:02x}'

        ax.fill(xs, ys, color=color, edgecolor=CLR['line'], linewidth=0.6, alpha=0.95)
        # Add subtle inner highlight
        ax.fill(xs, ys, color='white', alpha=0.04)

    # Overlay: scale bar (top-right corner, avoid conflict with bottom stats)
    bar_len = 50.0
    ax.add_patch(Rectangle((fov_nm - bar_len - 15, fov_nm - 25), bar_len, 3,
                           facecolor=CLR['line'], edgecolor='none'))
    ax.text(fov_nm - bar_len/2 - 15, fov_nm - 36, f"{bar_len:.0f} nm",
            color=CLR['line'], ha='center', fontsize=9, family='monospace')

    # Status badge top-left
    if storage_days < 1:
        badge, badge_col = "FRESH", CLR['safe']
    elif storage_days < 7:
        badge, badge_col = "DAY {:.0f}".format(storage_days), CLR['warning']
    else:
        badge, badge_col = "AGED {:.0f}d".format(storage_days), CLR['danger']
    ax.text(15, fov_nm - 20, badge, color=badge_col, fontsize=11,
            family='monospace', weight='bold',
            bbox=dict(facecolor='black', edgecolor=badge_col, pad=4,
                      boxstyle='round,pad=0.4'))

    # Stats overlay bottom (semi-transparent background to improve readability)
    stats = f"σ_LER = {sigma_ler_nm:.2f} nm    CD = {cd_actual:.2f} nm    drift = {cd_drift_pct:+.1f}%"
    ax.text(fov_nm/2, 18, stats, color=CLR['line'], fontsize=9,
            family='monospace', alpha=0.9, ha='center',
            bbox=dict(facecolor='#0f1419', edgecolor='#2d3748', pad=3,
                      boxstyle='round,pad=0.35', alpha=0.9))

    ax.set_xlim(0, fov_nm); ax.set_ylim(0, fov_nm)
    ax.set_aspect('equal')
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_color('#3a3a3a')
    ax.set_title("TOP VIEW  (post-development MOR pattern)",
                 color=CLR['line'], fontsize=10.5, family='monospace',
                 loc='left', pad=10)
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------
# Cross-section view — PR/ACL stack with aging layer
# ---------------------------------------------------------------
def render_cross_section(pr_thick_nm: float = 30.0,
                         acl_thick_nm: float = 40.0,
                         sub_thick_nm: float = 30.0,
                         x_H: float = 0.15,
                         storage_days: float = 0.0,
                         cd_nm: float = 14.0,
                         pitch_nm: float = 28.0,
                         fov_nm: float = 280.0,
                         sigma_ler_nm: float = 1.5,
                         random_seed: int = 42):
    """
    Cross-section showing:
      - MOR PR lines with shape degradation
      - H-migration contamination layer at bottom of PR (aging)
      - ACL with subsurface densified zone and gradient
      - Substrate
    """
    rng = np.random.default_rng(random_seed + int(storage_days))
    total_h = pr_thick_nm + acl_thick_nm + sub_thick_nm

    fig, ax = plt.subplots(figsize=(7.0, 5.0), dpi=120)
    fig.patch.set_facecolor(CLR['bg'])
    ax.set_facecolor(CLR['bg'])

    # ---------- Substrate ----------
    ax.add_patch(Rectangle((0, 0), fov_nm, sub_thick_nm,
                           facecolor=CLR['substrate'], edgecolor='none'))
    # hatched texture
    for y_hatch in np.arange(0, sub_thick_nm, 4):
        ax.plot([0, fov_nm], [y_hatch, y_hatch], color='#525b69', lw=0.3, alpha=0.4)

    # ---------- ACL with gradient ----------
    # Approximate gradient using vertical stack of thin bands
    acl_y0 = sub_thick_nm
    n_bands = 40
    for k in range(n_bands):
        y_band = acl_y0 + k * (acl_thick_nm / n_bands)
        # Subsurface densification around 35% from top (in z_tilde sense from top)
        # We're drawing bottom-up, so top band is k=n_bands-1
        zt = 1 - (k + 0.5) / n_bands   # zt=0 top, 1 bottom
        # color varies: deeper = lighter (more sp2), densified zone darkest
        # peak at zt=0.35
        density_factor = 0.7 + 0.3 * np.exp(-((zt - 0.35)/0.20)**2)
        # H content boosts brightness toward top
        phi_local = x_H * ((1 - 0.4) * np.exp(-zt / 0.30) + 0.4)
        brightness = 60 + int(40 * (1 - density_factor)) + int(50 * phi_local)
        brightness = min(brightness, 130)
        color = f'#{brightness:02x}{brightness:02x}{brightness:02x}'
        ax.add_patch(Rectangle((0, y_band), fov_nm,
                               acl_thick_nm/n_bands + 0.1,
                               facecolor=color, edgecolor='none'))

    # Label for ACL layer
    ax.text(5, acl_y0 + acl_thick_nm/2, f"a-C:H ACL\n{acl_thick_nm:.0f} nm\n$x_H$={x_H:.2f}",
            color='white', fontsize=8.5, family='monospace',
            verticalalignment='center', alpha=0.9)
    # Densification zone marker
    z_peak_y = acl_y0 + acl_thick_nm * (1 - 0.35)
    ax.axhline(z_peak_y, xmin=0.75, xmax=1.0, color=CLR['accent'], lw=1, ls='--', alpha=0.6)
    ax.text(fov_nm - 5, z_peak_y, " sp³-peak", color=CLR['accent'],
            fontsize=7.5, va='center', ha='right', family='monospace')

    # ---------- PR lines with cross-sectional shape ----------
    pr_y0 = sub_thick_nm + acl_thick_nm
    n_lines_vis = int(fov_nm / pitch_nm)
    x_offset = (fov_nm - n_lines_vis * pitch_nm) / 2

    # compute contamination fraction at bottom of PR from aging
    from acl_models import sn_h_contamination
    contam = sn_h_contamination(x_H, storage_days)

    # bottom-contamination layer height (proportional)
    contam_h = pr_thick_nm * 0.3 * (contam / max(x_H, 1e-3))   # up to 30% of PR thickness
    contam_h = min(contam_h, pr_thick_nm * 0.6)

    for i in range(n_lines_vis):
        x_center = x_offset + i * pitch_nm + pitch_nm / 2
        cd_actual = cd_nm * (1 + 0.02 * contam)  # CD swell with contam

        # slight edge roughness in cross-section
        wiggle_l = rng.normal(0, sigma_ler_nm * 0.3)
        wiggle_r = rng.normal(0, sigma_ler_nm * 0.3)
        x_l = x_center - cd_actual/2 + wiggle_l
        x_r = x_center + cd_actual/2 + wiggle_r

        # sidewall angle / profile degradation: top may foot (mushroom) with aging
        # build trapezoid with foot at bottom when aged
        foot_w = sigma_ler_nm * contam * 0.5
        # polygon points: bottom-left, bottom-right, top-right, top-left
        pts = [
            (x_l - foot_w, pr_y0),
            (x_r + foot_w, pr_y0),
            (x_r, pr_y0 + pr_thick_nm),
            (x_l, pr_y0 + pr_thick_nm),
        ]
        # Color: gradient from healthy top to contaminated bottom
        # Use 2 stacked polygons
        # Bottom contaminated slab
        if contam_h > 0.5:
            bot_pts = [
                (x_l - foot_w, pr_y0),
                (x_r + foot_w, pr_y0),
                (x_r, pr_y0 + contam_h),
                (x_l, pr_y0 + contam_h),
            ]
            ax.add_patch(plt.Polygon(bot_pts, facecolor=CLR['pr_bottom'],
                                     edgecolor='none', alpha=0.9))
            # upper fresh part
            top_pts = [
                (x_l, pr_y0 + contam_h),
                (x_r, pr_y0 + contam_h),
                (x_r, pr_y0 + pr_thick_nm),
                (x_l, pr_y0 + pr_thick_nm),
            ]
            ax.add_patch(plt.Polygon(top_pts, facecolor=CLR['pr_fresh'],
                                     edgecolor=CLR['line'], lw=0.6, alpha=0.92))
        else:
            ax.add_patch(plt.Polygon(pts, facecolor=CLR['pr_fresh'],
                                     edgecolor=CLR['line'], lw=0.6, alpha=0.92))

    # Label MOR PR
    ax.text(5, pr_y0 + pr_thick_nm + 4, f"MOR PR  |  {pr_thick_nm:.0f} nm",
            color=CLR['line'], fontsize=9, family='monospace')

    # Dashed line marking ACL/PR interface
    ax.axhline(pr_y0, color=CLR['accent'], ls=':', lw=1, alpha=0.5)

    # Contamination layer label if significant (top-right, avoid overlap with sp3-peak label)
    if contam_h > 1.5:
        ax.annotate(f"Sn–H layer\n{contam*100:.1f}%",
                    xy=(fov_nm*0.3, pr_y0 + contam_h/2),
                    xytext=(fov_nm*0.05, pr_y0 + pr_thick_nm*0.5),
                    color=CLR['pr_bottom'], fontsize=8, family='monospace',
                    ha='left', va='center',
                    arrowprops=dict(arrowstyle='->', color=CLR['pr_bottom'], lw=0.8,
                                    connectionstyle='arc3,rad=-0.2'))

    # Substrate label
    ax.text(5, sub_thick_nm/2, "Si wafer", color=CLR['line'],
            fontsize=9, family='monospace', alpha=0.85)

    # Storage status indicator
    if storage_days < 1:
        badge, badge_col = "FRESH", CLR['safe']
    elif storage_days < 7:
        badge, badge_col = f"DAY {storage_days:.0f}", CLR['warning']
    else:
        badge, badge_col = f"AGED {storage_days:.0f}d", CLR['danger']
    ax.text(fov_nm - 8, pr_y0 + pr_thick_nm + 4, badge,
            color=badge_col, fontsize=10, family='monospace', weight='bold',
            ha='right',
            bbox=dict(facecolor='black', edgecolor=badge_col, pad=3,
                      boxstyle='round,pad=0.35'))

    ax.set_xlim(0, fov_nm); ax.set_ylim(0, total_h + 10)
    ax.set_aspect('equal')
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values(): s.set_color('#3a3a3a')
    ax.set_title("CROSS SECTION  (MOR-PR / ACL / Si stack)",
                 color=CLR['line'], fontsize=10.5, family='monospace',
                 loc='left', pad=10)
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------
# Aging time-lapse: multi-panel showing 0d, 3d, 7d, 14d, 30d
# ---------------------------------------------------------------
def render_aging_timelapse(x_H: float, acl_thick_nm: float = 40.0,
                           pr_thick_nm: float = 30.0,
                           pitch_nm: float = 28.0, cd_nm: float = 14.0):
    """
    Multi-panel: cross-sections at 0, 3, 7, 14, 30 days.
    Enables engineers to see aging visually at a glance.
    """
    from acl_models import sn_h_contamination
    days = [0, 3, 7, 14, 30]
    fig, axes = plt.subplots(1, len(days), figsize=(14, 4.0), dpi=115)
    fig.patch.set_facecolor(CLR['bg'])

    total_h = pr_thick_nm + acl_thick_nm
    fov = pitch_nm * 4.5  # scale to 4-5 lines per panel

    for ax, d in zip(axes, days):
        ax.set_facecolor(CLR['bg'])
        contam = float(sn_h_contamination(x_H, d))
        # ACL base
        ax.add_patch(Rectangle((0, 0), fov, acl_thick_nm,
                               facecolor='#2a2a2a', edgecolor='none'))
        # ACL gradient (subsurface densification visible)
        for k in range(20):
            y_band = k * acl_thick_nm / 20
            zt = 1 - (k + 0.5) / 20   # 0 top, 1 bottom
            density_factor = 0.7 + 0.3 * np.exp(-((zt - 0.35)/0.20)**2)
            brightness = int(45 + 40 * (1 - density_factor) + 40 * x_H * np.exp(-zt/0.3))
            brightness = min(brightness, 110)
            ax.add_patch(Rectangle((0, y_band), fov, acl_thick_nm/20+0.3,
                                    facecolor=f'#{brightness:02x}{brightness:02x}{brightness:02x}',
                                    alpha=0.5, edgecolor='none'))
        # ACL label (only first panel)
        if d == 0:
            ax.text(3, acl_thick_nm/2, "a-C:H ACL",
                    color='#e5e7eb', fontsize=7.5, family='monospace',
                    va='center', alpha=0.7)

        # PR lines
        n_lines = int(fov / pitch_nm)
        x_off = (fov - n_lines * pitch_nm) / 2
        # Amplified contamination height for visibility
        contam_ratio = contam / max(x_H, 1e-3)
        # Up to 50% of PR thickness visible contamination
        contam_h = min(pr_thick_nm * 0.5, pr_thick_nm * 0.45 * contam_ratio)

        rng = np.random.default_rng(42 + int(d))
        for i in range(n_lines):
            xc = x_off + i * pitch_nm + pitch_nm / 2
            # CD wiggle increases with aging (LER growth)
            sigma = 0.3 + 0.15 * d / 5.0
            wl = rng.normal(0, sigma); wr = rng.normal(0, sigma)
            x_l = xc - cd_nm/2 + wl; x_r = xc + cd_nm/2 + wr
            # Footing effect (PR gets mushroom-shaped at bottom when contaminated)
            foot_w = contam * 2.0
            if contam_h > 0.3:
                # Contaminated bottom (foot)
                bot_pts = [(x_l - foot_w, acl_thick_nm),
                           (x_r + foot_w, acl_thick_nm),
                           (x_r, acl_thick_nm + contam_h),
                           (x_l, acl_thick_nm + contam_h)]
                ax.add_patch(plt.Polygon(bot_pts, facecolor=CLR['pr_bottom'],
                                         edgecolor='none', alpha=0.92))
                # Fresh top
                top_pts = [(x_l, acl_thick_nm + contam_h),
                           (x_r, acl_thick_nm + contam_h),
                           (x_r, acl_thick_nm + pr_thick_nm),
                           (x_l, acl_thick_nm + pr_thick_nm)]
                ax.add_patch(plt.Polygon(top_pts, facecolor=CLR['pr_fresh'],
                                         edgecolor=CLR['line'], lw=0.5, alpha=0.94))
            else:
                ax.add_patch(Rectangle((x_l, acl_thick_nm), x_r-x_l, pr_thick_nm,
                                       facecolor=CLR['pr_fresh'], alpha=0.94,
                                       edgecolor=CLR['line'], lw=0.5))

        # Interface line
        ax.axhline(acl_thick_nm, color=CLR['accent'], ls=':', lw=0.8, alpha=0.5)

        # Title with aging status color
        title_col = CLR['safe'] if d==0 else (CLR['warning'] if d<=7 else CLR['danger'])
        ax.set_title(f"Day {d}\nSn–H {contam*100:.1f}%",
                     color=title_col, fontsize=10, family='monospace', pad=6)
        ax.set_xlim(0, fov); ax.set_ylim(0, total_h + 4)
        ax.set_aspect('equal'); ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values(): s.set_color('#2a2a2a')

    fig.suptitle("AGING TIME-LAPSE  (cross-section evolution)",
                 color=CLR['line'], fontsize=11, family='monospace',
                 y=0.995)
    plt.tight_layout()
    return fig


# ---------------------------------------------------------------
# RLS triangle (ternary-like, radar-chart style)
# ---------------------------------------------------------------
def render_rls_triangle(rls_fresh: dict, rls_aged: dict, pitch_nm: float = 28.0):
    """Radar-style trilemma visualization."""
    fig, ax = plt.subplots(figsize=(5.5, 5.2), dpi=120,
                           subplot_kw={'projection':'polar'})
    fig.patch.set_facecolor(CLR['bg'])
    ax.set_facecolor(CLR['bg'])

    # Three axes: Resolution, LWR, Sensitivity (normalized 0-1, 1 is best)
    def normalize(rls):
        # Resolution: fit pitch/2 => 1, worst (0 margin) => 0
        res_n = np.clip(rls['resolution_margin'] / (pitch_nm/2), 0, 1)
        # LWR: 0.5 nm => 1, 3.5 nm => 0
        ler_n = np.clip(1 - (rls['sigma_LER_aged'] - 0.5)/3.0, 0, 1)
        # Sensitivity: <30 mJ/cm² => 1, 80 => 0
        sens_n = np.clip(1 - (rls['E_size_aged'] - 20)/60, 0, 1)
        return [res_n, ler_n, sens_n]

    labels = ['Resolution\nmargin', 'LWR\n(low = good)', 'Sensitivity\n(fast dose)']
    angles = np.linspace(0, 2*np.pi, len(labels), endpoint=False).tolist()
    angles += angles[:1]  # close loop

    fresh_vals = normalize(rls_fresh); fresh_vals += fresh_vals[:1]
    aged_vals  = normalize(rls_aged);  aged_vals  += aged_vals[:1]

    ax.plot(angles, fresh_vals, color=CLR['safe'], lw=2.2, label='Fresh (day 0)')
    ax.fill(angles, fresh_vals, color=CLR['safe'], alpha=0.18)
    ax.plot(angles, aged_vals,  color=CLR['danger'], lw=2.2, label='Aged')
    ax.fill(angles, aged_vals,  color=CLR['danger'], alpha=0.18)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, color=CLR['line'], fontsize=10, family='monospace')
    ax.set_ylim(0, 1); ax.set_yticks([0.25, 0.5, 0.75])
    ax.set_yticklabels(['0.25', '0.5', '0.75'], color='#6b7280', fontsize=8)
    ax.tick_params(pad=8)
    ax.grid(color='#374151', alpha=0.4)
    for s in ['polar']: 
        if s in ax.spines: ax.spines[s].set_color('#374151')
    ax.legend(loc='upper right', bbox_to_anchor=(1.25, 1.12),
              facecolor='#1f2937', edgecolor='#374151',
              labelcolor=CLR['line'], fontsize=9)
    ax.set_title("RLS TRILEMMA", color=CLR['line'],
                 fontsize=11, family='monospace', pad=24, weight='bold')
    plt.tight_layout()
    return fig
