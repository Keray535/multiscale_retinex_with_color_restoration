# Multiscale Retinex with Color Restoration (MSRCR)

INF605 Fundamentals of Image Processing – Final Project, **Group 5**, Fall 2026

Our own Python implementation of:

> D. J. Jobson, Z. Rahman, and G. A. Woodell, "A multiscale retinex for bridging the gap between
> color images and the human observation of scenes," *IEEE Trans. Image Process.*, vol. 6, no. 7,
> pp. 965–976, 1997, doi: [10.1109/83.597272](https://doi.org/10.1109/83.597272).

What we implement (from the Papers tab): **single-scale Retinex, then multiscale Retinex, then color
restoration**, compared with **histogram equalization and CLAHE** on dark images, using our own photos
taken in dim light. There is no library function for this paper, so HE and CLAHE are the comparison.

## Team

| # | Member | GitHub | Owns |
|---|---|---|---|
| 1 | Kadir Eray Güven (contact) | [@Keray535](https://github.com/Keray535) | `utils.py`, test images, CI workflow, paper Fig. 2 reproduction, notebook conclusions and references |
| 2 | Sude Yolcubal | [@yolcubalsude](https://github.com/yolcubalsude) | `surround.py` (Gaussian surround), scale count, values, weights and runtime experiments |
| 3 | Bedirhan Kalkan | [@bedirhan20](https://github.com/bedirhan20) | `retinex.py` (SSR, MSR), `baselines.py`, `metrics.py`, HE / CLAHE / MSRCR comparison |
| 4 | Bilal Kutluca | [@bilalkutluca](https://github.com/bilalkutluca) | `color_restoration.py`, paper Fig. 4 (gray-world) reproduction, color restoration section |
| 5 | Selcan Ayberk Aydoğdu | [@SelcanAA](https://github.com/SelcanAA) | `pipeline.py` (gain/offset, full MSRCR), color restoration and G/b experiments |

The backlog is in the [Issues](../../issues) tab. Every member commits their own work from their own account.

## The method in short

| Step | Equation (paper) | Where |
|---|---|---|
| Gaussian surround `F(x,y) = K·exp(−(x²+y²)/c²)`, `ΣF = 1` | (1) | `msrcr/surround.py` |
| Single-scale Retinex `R_i = log I_i − log(F * I_i)` | (1) | `msrcr/retinex.py` |
| Multiscale Retinex `R_MSR = Σ w_n · R_n` | (2) | `msrcr/retinex.py` |
| Chromaticity `I'_i = I_i / Σ_j I_j`, color restoration `C_i = β·log(α·I'_i)` | (3)–(5) | `msrcr/color_restoration.py` |
| Final output `R_MSRCR = G·(C_i · R_MSR + b)` | (6) | `msrcr/pipeline.py` |

Paper constants (Table II): N = 3, c = 15, 80, 250, w = 1/3, α = 125, β = 46, G = 192, b = −30.

## Repository layout

```
.
├── msrcr/                 # our implementation, one module per step
│   ├── utils.py           # image loading, saving, display helpers
│   ├── surround.py        # Gaussian surround and convolution
│   ├── retinex.py         # SSR and MSR
│   ├── color_restoration.py
│   ├── pipeline.py        # gain/offset and the full MSRCR
│   ├── baselines.py       # histogram equalization, CLAHE (comparison only)
│   └── metrics.py         # brightness, contrast, entropy, saturation (comparison)
├── notebooks/
│   └── msrcr.ipynb        # the deliverable: runs top to bottom
├── images/                # test images (see images/README.md)
├── results/               # figures saved by the notebook
└── requirements.txt
```

The code is written in the `msrcr/` modules so that five people can work in parallel without notebook
merge conflicts. The notebook imports these functions, shows each one's source with a short
Markdown explanation, and runs the experiments.

## Setup

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
jupyter notebook notebooks/msrcr.ipynb
```

## Library rule (from the brief)

We write the method ourselves. Allowed: NumPy, SciPy, Matplotlib, image I/O and display, color space
conversion, general convolution (e.g. `cv2.filter2D`, FFT), `np.linalg`, PSNR/SSIM.
Not allowed: any function that implements Retinex or one of its named steps (e.g. a ready-made
Gaussian blur used as the surround). HE and CLAHE library functions are used **only** as comparison
baselines in `baselines.py`. When unsure, ask the instructor first.

## Working rules

- One issue = one branch (`feature/<issue-number>-short-name`) = one pull request to `main`.
- Pull before you edit the notebook, and clear outputs before committing it.
- Cite every source besides the paper in the notebook. AI tool use must be disclosed in the final report
  (tool, which part, prompts).

## References

1. D. J. Jobson, Z. Rahman, G. A. Woodell, 1997 (above).
2. R. C. Gonzalez and R. E. Woods, *Digital Image Processing*, Pearson.
