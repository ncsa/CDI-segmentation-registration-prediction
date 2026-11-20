# QPI representation hypothesis selection

Date: 2026-11-17

## Goal

Assess which data representations plausibly underlie the image labeled QPI,
and select useful conversion candidates for subsequent SPAGHETTI input testing.
Acquisition, reconstruction, and software provenance cannot be obtained from
the collaborator. The analysis therefore uses available image evidence and
explicit assumptions; it does not require recovery of that information.

The hypotheses overlap: a reconstructed phase or OPD map may also have been
filtered, rescaled, and exported. These are hypothesis-conditioned processing
experiments, not a statistical identification test with estimated probabilities.

## Hypotheses

| ID | Possible TIFF contents | Conditional conversion route |
|---|---|---|
| H1 | Reconstructed phase map with unknown scale/offset | Assume a stored-value-to-radian mapping, then render interference intensity. |
| H2 | Optical path difference (OPD) map | Assume OPD scale and wavelength; calculate phase as `2π × OPD / wavelength`, then render. |
| H3 | Wrapped phase map | Assume the code interval representing `2π`; construct the complex field and render. Unwrapping is unnecessary for this rendering. |
| H4 | Phase-gradient or differential image | Reconstruct relative phase through directional integration, then render. Missing directional information and an unknown imaging transfer function limit reconstruction. |
| H5 | Raw hologram or interferogram | Reconstruct the complex field before rendering. The implemented experiment tests an off-axis sideband candidate; it cannot provide generic inline or phase-shifting reconstruction from this one unknown image. |
| H6 | Already formed phase contrast, DIC, or another intensity image | Test linear normalization and inversion without treating brightness as phase. |
| H7 | Processed/exported image from one of the above | Test empirical tone mapping without claiming recovery of clipped values, removed spatial frequencies, or physical calibration. |

## Testing performed

The experiment used the existing, already transposed **8096 × 8096 native-pixel
center crop of AA21219-1 ROI1**, saved by the structural analysis as
`original_crop.tif`. It is single-channel `uint16`, with median 9,997 and
1st–99th percentile interval 2,020–19,039. No additional orientation, source
smoothing, grid removal, registration, or model training was applied.

Nine sequential runs were implemented in `scripts/qpi_hypothesis_test.py` and
`scripts/run_qpi_hypotheses_body.sh`:

| Hypothesis | Implemented test |
|---|---|
| H1 | Assume the input p1–p99 interval spans either 0.25 or 1.0 radians. |
| H2 | Assume p1–p99 spans 100 nm OPD and wavelength is 550 nm; effective phase span is approximately 1.1424 radians. |
| H3 | Assume a 65,536-code interval represents one complete phase cycle. |
| H4 | Separately integrate along x and y using regularized periodic integration; scale each recovered map to a 0.25-radian p1–p99 span. |
| H5 | Automatically select a Fourier peak outside a 0.03 cycles/pixel central exclusion; isolate a tapered sideband of radius 0.015 cycles/pixel and demodulate. |
| H6 | Linear percentile normalization and its inversion. |
| H7 | Signed asinh tone mapping with scale 0.1 in input p1–p99 units, and its inversion. |

Phase-based runs used the same idealized pure-phase renderer: an image-wide DC
reference attenuated to amplitude 0.3 and shifted by either +90° or −90°.
This is not a calibrated phase-contrast microscope model; it omits finite
aperture, annular illumination, and absorption.

Each run saved PNG overviews, five matching close-ups, region locations,
horizontal intensity-profile plots and CSVs, full-resolution RGB PNG input
candidates, and parameter records. Candidate images were compared with both
independent percentile display windows and a shared window within each run.
No TIFF output was generated. SPAGHETTI inference was not part of this test.

Before cluster execution, all nine submission commands passed synthetic
end-to-end testing. Six automated checks covered output handling, directional
integration, phase/OPD equivalence, wrapped-field invariance, uniform-phase
behavior, and recovery of a known synthetic off-axis carrier.

The reviewed cluster results are located at:

`/Users/wge2/Projects/Liu/1117/qpi_hypotheses_20261117_144637_12521631/`

## Results

| Hypothesis | Observations and assessment |
|---|---|
| H1/H2 | The smaller phase span retains the original architecture and mainly changes contrast/polarity. Larger spans introduce substantial nonlinear brightness changes. These outputs do not verify phase or OPD; H2 is mathematically equivalent to H1 at its effective phase span. Both remain plausible source representations. |
| H3 | Recognizable structure remains, but this supplies no positive evidence of wrapping. With the assumed encoding, the run largely functions as another phase-scale experiment. Active wrapping under this particular encoding is not established. |
| H4 | X integration introduces horizontal smearing and streaks; y integration introduces vertical smearing and streaks. Neither provides a convincing improvement in coherent internal structure. The tested reconstructions are less supported, although their failure does not exclude every differential-image interpretation. |
| H5 | The reconstruction becomes a dense mottled pattern and loses recognizable tissue architecture. The displayed spectrum is predominantly centrally concentrated, without clearly separated carrier sidebands at the overview scale. The selected carrier radius is approximately 0.0303 cycles/pixel, almost at the 0.03 search boundary. This suggests selection of central image-spectrum energy rather than a distinct carrier. |
| H6 | Linear and inverted images preserve recognizable boundaries and fine internal profiles without reconstruction artifacts. This remains a plausible interpretation and provides essential input baselines. Preservation alone does not identify the source representation. |
| H7 | Asinh mapping preserves architecture while changing the visibility of internal detail. Together with the user's established information that filtering was applied, a processed-image interpretation is the strongest working description. Tone-mapping success does not identify the original physical quantity. |

For H5, the peak-to-global-median Fourier magnitude ratio was approximately
1,302. This is not a validated carrier-confidence measure: central image
structure can greatly exceed the global spectral median. The result weakens
the tested raw off-axis interpretation, but does not exclude a reconstructed
image that originally came from a holographic acquisition.

The visibly relief-like source appearance and numerical baseline near 10,000
do not distinguish an offset phase map from processed phase-derived contrast.
Output attractiveness is not evidence of correct physical reconstruction.

## Conclusion

The most defensible working description is:

> An already reconstructed and filtered phase-related scalar image, with
> unknown numerical encoding and uncertain remaining physical meaning.

H7 is therefore the leading working interpretation, overlapping unresolved
H1/H2 and H6 possibilities. The tested directional-gradient reconstructions and
raw off-axis reconstruction should be deprioritized. The experiment does not
establish calibrated phase, OPD, or a uniquely identified source representation.

For subsequent SPAGHETTI testing, prioritize **H6 linear/inverted**, **H7
asinh/inverted**, and **H1 with the 0.25-radian assumed span**. They retain useful
visible structure without the severe artifacts in H4 and H5. Compare their
generated H&E under identical inference settings and against corresponding
real H&E, allowing for residual registration error. Better model performance
would validate an empirical input choice, not prove its underlying optical
interpretation.
