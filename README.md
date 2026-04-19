# ◉ EUVL ACL Engineering Simulator

A **Streamlit dashboard** that lets 2nd-generation EUVL process engineers explore how the hydrogen content of a PECVD a-C:H underlayer (ACL) propagates through material properties, the MOR (Metal Oxide Resist) photoresist interface, and — critically — **patterning aging** (shelf-life drift, LWR growth, CD drift).

![status](https://img.shields.io/badge/status-research--prototype-orange) ![python](https://img.shields.io/badge/python-3.10%2B-blue) ![streamlit](https://img.shields.io/badge/streamlit-%3E%3D1.30-red)

---

## Why this exists

2nd-gen EUVL relies on tin-oxide cluster / nano-cage MOR resists on top of thin hard-mask stacks. The a-C:H ACL below the PR has a surprisingly strong influence on pattern quality through:

- **EUV reflection & absorption** control (optical blocking)
- **Secondary-electron flux** into the PR (SE blur → LWR)
- **Interface chemistry**: labile H from the ACL migrates into the MOR PR and converts Sn-OH → Sn-H, degrading contrast (the **patterning aging** problem)

The simulator takes **PECVD recipe inputs** (CH₄ ratio, RF bias, substrate T, thickness) and shows — in plain engineering units — what happens to the pattern both fresh and after storage.

---

## Screenshots

_(Run locally and screenshot — the dashboard has six tabs: Material Properties, Depth Profile, Pattern Viewer, Aging Timeline, RLS Trilemma, About.)_

---

## Quick start

```bash
git clone <this-repo>
cd <this-repo>
pip install -r requirements.txt
streamlit run streamlit_app.py
```

Open <http://localhost:8501> in your browser.

### Deploy to Streamlit Community Cloud

1. Push this repo to GitHub.
2. Go to <https://share.streamlit.io>.
3. Connect your repo, pick `streamlit_app.py` as the entry point.
4. Done — Streamlit detects `requirements.txt` automatically.

---

## Physics models (one-line summary)

| Channel | Model | Reference |
|---|---|---|
| Composition f_sp³(x_H) | Modified Angus–Jansen ternary | Angus & Jansen, *JVST A* 6, 1778 (1988) |
| Rigidity | Phillips–Thorpe ⟨Z_CC⟩ > 2.4 | Phillips *J. Non-Cryst. Solids* 34 (1979) |
| Tauc gap | Robertson cluster E_g = 2β/√M | Robertson *MSER* 37 (2002) |
| EUV n, k | Henke atomic scattering | Henke et al. *ADNDT* 54 (1993) |
| Electrical σ(T) | Mott VRH | Mott & Davis (1979) |
| Aging | H erfc diffusion + Sn-OH reduction | Möller 1993; Jacob 1994 |
| RLS | σ_LER² = σ_shot² + σ_blur² + σ_if² | Wallow *SPIE* 7972 (2011) |

Full analytical derivations and parameter calibrations are in the companion engineering report `EUVL_ACL_Engineering_Report.docx`.

---

## Repo layout

```
.
├── streamlit_app.py        # main dashboard
├── acl_models.py           # physics engine (Robertson, Tauc, Mott, PEB, aging)
├── visualizations.py       # top-view / cross-section / RLS radar rendering
├── requirements.txt
├── .streamlit/config.toml  # dark theme
└── README.md
```

---

## Usage tips

1. **Start with a preset** in the sidebar (Baseline, H-rich, Hard ta-C:H, PLCH).
2. Tweak CH₄ ratio, bias, and temperature — the `x_H` badge at the bottom of the sidebar updates live.
3. Move to **Pattern Viewer** to see what your lines look like top-down and in cross-section.
4. Use **Aging Timeline** to judge shelf-life — aim for `Sn-H contamination < 5%` at your plant's queue-time.
5. The **RLS Trilemma** radar gives a quick fresh-vs-aged comparison; the composite-FOM strip at the bottom shows where your recipe sits relative to the optimal zone.

### Recommended operating window (from the physics)

- `x_H ≈ 0.10 – 0.15` (DLC / ta-C:H sweet spot)
- `f_sp³ ≈ 0.38 – 0.42`, `E ≈ 300 – 380 GPa`, `ρ ≈ 2.4 – 2.6 g/cc`
- ACL thickness `30 – 50 nm`
- Coat → expose queue time `< 24 h`

---

## Limitations (please read before relying on numbers)

- **Empirical process → x_H map** must be re-calibrated against your tool's ERDA or EELS data.
- 1-D along z. Lateral stochastics (3-D photon MC) is **not** modeled — the absolute LWR numbers are indicative only.
- Reaction-diffusion rate constants are representative; fit to isotope-labeled XPS for quantitative match.
- Values in the trilemma radar are normalized to typical 2nd-gen EUVL windows and may need retuning for high-NA systems.

---

## License

MIT. Built from a companion engineering analysis. You are free to fork, modify, and deploy. Pull requests welcome.

---

*Simulator built by Claude (Anthropic) from the Opus 4.7 ACL engineering analysis. Not a substitute for plant-floor calibrated production tools.*
