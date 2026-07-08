"""
Gutenberg-Richter Plot
======================
Run from your directory:
    python gutenberg_richter_plot.py

Reads: catalog_ISC_summary.csv
Saves: gutenberg_richter_corrected.png
"""

import numpy as np
import matplotlib.pyplot as plt
import pandas as pd

# ── Load catalog ──────────────────────────────────────────────────────────────
df = pd.read_csv('catalog_ISC_summary.csv')
print(f"Loaded {len(df)} events, magnitude range: {df['magnitude'].min():.1f} – {df['magnitude'].max():.1f}")

# ── Cumulative frequency ───────────────────────────────────────────────────────
mag_bins = np.round(np.arange(df['magnitude'].min(),
                               df['magnitude'].max() + 0.1, 0.1), 1)
N_cum    = np.array([np.sum(df['magnitude'] >= m) for m in mag_bins])
N_log    = np.log10(N_cum + 1e-10)

# ── Magnitude of completeness (MAXC) ──────────────────────────────────────────
freq = np.array([np.sum((df['magnitude'] >= m) &
                         (df['magnitude'] < m + 0.1)) for m in mag_bins])
Mc   = mag_bins[np.argmax(freq)]
print(f"Magnitude of completeness (MAXC): Mc = {Mc:.1f}")

# ── Fit b-value from Mc ───────────────────────────────────────────────────────
mask   = (mag_bins >= Mc) & (N_cum > 0)
coeffs = np.polyfit(mag_bins[mask], N_log[mask], 1)
b_val  = -coeffs[0]
a_val  =  coeffs[1]
print(f"b-value = {b_val:.3f}")
print(f"a-value = {a_val:.3f}")

# ── Plot ──────────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(7, 5))

# All observed points
ax.scatter(mag_bins, N_log,
           color='black', s=25, zorder=3, label='Observed')

# G-R fit line from Mc
fit_x = mag_bins[mask]
fit_y = a_val - b_val * fit_x
ax.plot(fit_x, fit_y, 'r--', linewidth=1.8,
        label=f'G-R fit (M ≥ {Mc:.1f}):  b = {b_val:.2f}')

# Mc vertical line
ax.axvline(x=Mc, color='steelblue', linestyle=':', linewidth=1.5,
           label=f'Mc = {Mc:.1f}  (MAXC method)')

ax.set_xlabel('Magnitude', fontsize=11)
ax.set_ylabel('log$_{10}$(N ≥ M)', fontsize=11)
ax.set_title('Gutenberg-Richter Relation — XQ NAMASTE Dataset\n'
             '2015 Nepal Aftershock Sequence', fontsize=11)
ax.legend(fontsize=9)
ax.grid(True, alpha=0.3)
plt.tight_layout()

out = 'gutenberg_richter_corrected.png'
plt.savefig(out, dpi=150, bbox_inches='tight')
plt.show()
print(f"\nSaved → {out}")
