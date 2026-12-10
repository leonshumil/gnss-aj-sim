# P1-02 Spectrum figure: analysis/part1_spectrum.py (~0.5 h)

Read P1-00. No physics sweeps: the simulator tests already proved them. One figure for the report and slides.

## Cases (20 seeds each)
1. Narrowband only (J1).  2. Wideband only (J2).  3. Default (J1 + J2).

## Figure fig1_spectrum
Three panels side by side. Each: normalized singular values in dB vs index (mean line, 10-90% band),
horizontal line at the MP edge, predicted spike sizes (`predicted_sdb`) as markers, r_true as a vertical line.
x-axis index 1..40 (the rest is flat noise). Caption: "count above edge vs predicted".

## Output
`results/spectrum_summary.json`: per case, mean count above edge (known sigma), predicted count, r_true,
max |measured - predicted| in dB over visible spikes.
