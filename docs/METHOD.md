# Two-view muon transmission tomography: analysis method

This document describes the full analysis chain of the TAU cafeteria ceiling measurement: from
the raw scintillator data to the three-dimensional voxel image, the ceiling height, the beam
depth and their uncertainties. It is written for two readers: a reviewer who wants to know
exactly what was done, and someone starting a new muon-tomography project who wants to reuse
the method and avoid our mistakes.

All numbers quoted here are from the production analysis (`results/production/`, run
`joint3d-2026-10-30`). They illustrate the scale of each effect. In this repository the
authoritative values are the generated macros of the paper (`make production-sync`), not this
text.

---

## 1. What the measurement can and cannot do

One four-plane scintillator tracker was placed at two positions under a concrete ceiling with a
regular array of beams. At each position it recorded the angular distribution of cosmic muons.
A long open-sky run on the roof gives the same detector's response without overburden.

What the data establish:

- angular opacity maps per position, in which the beams appear as sharp stripes;
- the height of the effective ceiling plane, from the parallax between the two views;
- the beam pitch, from the angular period of the stripes and the height;
- a 3D voxel field whose lateral structure (repeated beams) is robust.

What the data do not establish:

- the physical depth of the beams from the voxel image. Two views resolve height only to
  δz ≈ √2 σ_t z²/b (about 0.5 m at 6 m for our baseline b = 1.9 m). The vertical extent of
  bright voxels is an image diagnostic, not a thickness;
- an absolute height origin. Heights are relative to the tracker reference plane; the tracker-to-floor
  offset was not surveyed;
- mass density. The voxel values are effective opacities per metre of path (1/m).

The depth we do quote comes from a parametric beam-array fit and is conditional on that model
(Section 10).

**Frames.** The analysis code uses beams along **y**, pos1 displaced mainly along **x**, z up,
origin at the centre of pos0. The production paper uses the detector naming (beams along X),
so x and y are swapped there. This document uses the analysis frame.

---

## 2. Detector and data

| Item | Value |
|---|---|
| Tracker | 4 planes (X, Y, X, Y), 23 triangular extruded scintillator bars per plane, WLS fibre readout |
| Active width W | 35.375 cm |
| Gap between outer plane pairs D | 38.9 cm |
| Geometric acceptance | \|tan θ_x\|, \|tan θ_y\| < W/D = 0.909 per axis |
| pos0 live time | 236 h, 6.2 M tracks |
| pos1 live time | 91.8 h, 2.4 M tracks |
| Open sky (roof) | 981 h in two orientations, A 502 h and B 479 h (B turned 90° clockwise) |

The acceptance for a direction (t_x, t_y) per unit solid angle is

  a(t_x, t_y) ∝ (W − D|t_x|)(W − D|t_y|)(1 + t_x² + t_y²)^(−3/2),

which is the factor that the open-sky ratio cancels (Section 4).

---

## 3. Raw data chain

The DAQ produces angular histograms, but every data set was rebuilt from the event-level files,
so that the hit selection and the charge calibration are under our control.

### 3.1 Event reconstruction and live time

- Hit position per plane: the charge centroid of the neighbouring bars. With two adjacent bars
  hit, the transverse coordinate follows from the ratio of their charges (charge ∝ path length
  in a triangular bar); a single bar is assigned to its centre.
- Track tangents follow the DAQ geometry. With the DAQ's own hit flag, the rebuilt histograms
  reproduce the DAQ histograms with χ²/bin ≈ 0.3 on common clusters. This is the first check
  to make in any new project: reproduce the vendor histograms before changing anything.
- Live time is the exact sum of the run clock. Our clock read too high by a factor of 50,
  found by comparing with the run duration and corrected. Live times enter the opacity as an
  absolute ratio, so this must be right.

### 3.2 Pedestals

For each channel, the pedestal is the charge recorded in events where that channel is not
flagged, accumulated over all runs of a data set. Its core, from 2σ below the peak to 1σ above,
is fitted with a Gaussian in 10-ADC bins (a weighted parabola in log counts). The asymmetric
window keeps the tail of real but unflagged deposits out of the fit. Result: baseline μ and
noise σ per channel (median σ ≈ 25 ADC; baselines scatter by ≈ 37 ADC between channels).

### 3.3 Pedestal-based hit selection

The DAQ hit flag does not correspond to any charge threshold that can be recovered from the data.
Unflagged channels carry charges over the same range as flagged ones. So when a muon crosses two
bars and only one is flagged, the event is reconstructed as a single hit and the charge-sharing
information is lost.

The fix: in every plane with a single flagged bar, look at its two neighbours and accept a
neighbour as part of a pair if its pedestal-subtracted charge exceeds 3σ of its own channel. About
32% of plane hits have a single flagged bar, and in 53% of those a neighbour passes. The
selection moves hits but rejects no events.

Effect on the beam images (measured, Section 5.3): stripe widths change by 3 ± 2%, contrast by
less than 1%, and the parallax shift is unchanged. It is kept as nominal because it uses the
recorded charges.

### 3.4 Gain calibration and correction

For each channel, the single-hit high-gain spectrum (pedestal subtracted) is fitted with a
Landau ⊗ Gauss function by minimising the Poisson deviance. The fit window runs from 50% of the
peak to 9000 ADC, where the high-gain range saturates. The MPV is the mode of the fitted
function. A channel is flagged if its MPV differs from its ASIC median by more than 15% or if
the fit is poor.

- Gain spread between channels: 6.8%. Day-to-day drift: 1%.
- A common gain cancels in a charge centroid, but the spread between channels does not. Each
  cluster charge is therefore divided by its channel's MPV relative to the ASIC median, taken
  from the calibration of the same data set (and, for the roof, the same orientation).
- Effect on the opacity: mean shift < 0.003. The bin-to-bin scatter (0.03–0.05) is as large as
  the counting noise, because the correction moves tracks between neighbouring angular bins.

---

## 4. Open-sky reference and opacity

### 4.1 Opacity definition

For position p and angular bin d,

  λ_p(d) = −ln [ n_p(d) / ((t_p / t_sky) · n_sky(d)) ].

The same detector recorded every run, so its acceptance and per-bin efficiency cancel, provided
the response was stable. No detector simulation is needed. The live-time ratio is an absolute
gauge, so λ has no free normalisation and no per-position offsets are fitted in the 3D model.

### 4.2 The sky is not azimuthally uniform

The roof campaign was recorded in two orientations of the detector (A, then B turned by 90°).
Within each part the response was stable: the angular shapes of early and late runs agree to the
counting noise. Between the parts, however, the fraction of each bin's tracks that fall in A was
not constant: the pulls had a width of 1.36 instead of 1 and formed a smooth dipole. Room maps
divided by A alone or by B alone differed by 2× their noise.

**Model.** The response R is fixed to the detector and the sky structure S to the world:

  n_A(d) = T_A R(d) S(w_A(d)),  n_B(d) = c T_B R(d) S(w_B(d)).

The ratio n_A/n_B does not depend on R. Profiling R out exactly turns each bin into a binomial
split, n_A ~ Bin(n_A + n_B, p), with

  logit p = ln(T_A / (c T_B)) + s(w_A) − s(w_B),  s = ln S.

Here s is expanded in azimuthal harmonics m = 1..3, each with a quadratic dependence on the
zenith tangent (18 parameters), and c is a free rate ratio. A quarter turn cannot separate
m = 0 (it cancels in λ anyway) or m = 4 (bounded by the fit quality). The order of the expansion
was registered before fitting (`experiments/E04_sky-orientation/spec.md`).

Result: χ²/dof = 1.05, pull width 1.02 with no residual structure, c = 1.0009 ± 0.0004.
The sky is dominated by a dipole: a 6.4% peak-to-peak azimuthal modulation at tan θ = 0.5.
This is consistent with the geomagnetic east–west effect, but local shadowing cannot be excluded
because the compass orientation was not recorded.

**Joint reference** for a room position:

  n_sky(d) = (n_A + n_B) · (T_A + T_B) S(w_p) / [T_A S(w_A) + c T_B S(w_B)],  t_sky = T_A + T_B.

Without sky structure it reduces to the plain sum.

**Unrecorded orientation.** We assume roof A shares the room's detector axes. The alternatives
(A turned by 180°, B instead of A aligned, harmonics m ≤ 2 only, plain sum) change the room
opacity by at most 0.09 in λ. These are smooth gradients, largest at the most inclined angles,
and they enter the 3D results as systematic variants.

**Lesson for a new project:** record the compass azimuth of the detector for every run,
including the open-sky reference. A turned roof run then becomes a free measurement of the
azimuthal sky structure.

### 4.3 Opacity rows for the 3D analysis

Each detector bin (t_x, t_y) at position p with azimuth φ_p is mapped to world sky tangents:

  û = R(φ_p) (t_x, t_y, 1)ᵀ / √(1 + t_x² + t_y²),  s_{x,y} = û_{x,y} / û_z,

and the whole bin is assigned to the world bin containing its mapped centre (|s| ≤ 2.5, 100 × 100
bins). Bins are kept inside the acceptance when the open-sky reference has at least 25 tracks.
Per world bin j:

  λ_pj = −ln max(n_pj / E_pj, T_floor),  E_pj = (t_p / t_sky) n_sky,pj,  T_floor = 0.05.

The floor caps fully absorbed directions. Negative λ are kept, never clipped.

**Row weights.** w = 1/σ², where σ is the spread of λ over 12 Poisson replicas of all three
histograms at fixed live times. Bins whose finite replicas are all identical (e.g. floor-clipped)
get zero weight. An earlier version gave them a tiny σ from floating-point roundoff, and so a
huge weight. That defect was found and removed by a separately registered correction
(`experiments/E02_weight-correction`). Check for it in any replica-based weighting.

Both positions together give 2586 rows with finite λ and positive weight. The pose fit uses
analytic weights instead: σ = [1/max(n, 1) + 1/n_sky]^(1/2).

---

## 5. 2D analysis (angular maps)

### 5.1 Display maps

Counts are rebinned by 5 in tangent and kept inside the acceptance. A bin is shown only with
≥ 150 position tracks and ≥ 100 reference tracks. This count floor removes the poorly measured
rim and makes the maps roughly circular. λ is smoothed for display with an inverse-variance
weighted Gaussian of one bin, G*(wλ)/G*w, which ignores unmeasured bins. All measurements use
unsmoothed counts.

### 5.2 Stripe measurement (preregistered, `experiments/E05_maps2d-stripes`)

- Profile across the beams: the weighted mean of λ over |s_y| ≤ 0.25 as a function of s_x, and
  the transverse profile likewise.
- Every local maximum with prominence ≥ 2 standard errors is fitted within ±0.1 in tangent with
  a Gaussian on a linear background. This gives centre, FWHM and contrast Δλ.
- Errors come from 200 Poisson replicas of position and reference counts. A stripe counts as
  resolved when its centre is known to better than 0.01 in tangent.
- The pos1 profile is matched to pos0 by the shift Δt that maximises their correlation within
  0.15 ≤ |Δt| ≤ 0.4. This range excludes shifts by one full period.

Results: period 0.2313 ± 0.0023 in tangent at both positions; stripe FWHM ≈ 0.05–0.06; contrast
Δλ ≈ 0.07–0.09. A common shift Δt = 0.256 ± 0.001 (correlation 0.81) describes all matched
beams, with a scatter of only 0.003 between them. That is what beams at a common height predict.

### 5.3 Effect of the hit selection

The full stripe analysis is repeated with the DAQ flag alone, each set of maps divided by its own
joint reference. Over the 7 beams resolved in both, FWHM ratio = 1.03 ± 0.02, contrast ratio
= 1.004 ± 0.008, and the shift is unchanged.

---

## 6. 3D forward model

**Grid.** Cubic voxels of Δ = 0.2 m, over 1 ≤ z ≤ 9 m. Horizontally the grid extends by
t_reach (z_max − z_p) + W/√2 around each position, where t_reach is the largest row tangent.
Nominal: 91 × 85 × 40 = 309 400 voxels.

**Linear model.** λ_i ≈ (A q)_i, where q_j is the voxel opacity (1/m) and A_ij is the
**aperture-averaged** path length of row i in voxel j.

A row with world direction d̂ ∝ (s_x, s_y, 1) has local slopes t′_x, t′_y in the detector frame.
It crosses all four planes only through a rectangle of widths

  W′_x = W − D|t′_x|,  W′_y = W − D|t′_y|

on the reference plane. That rectangle is sampled by n² = 16 sub-rays through cell midpoints,
rotated by the azimuth. Each sub-ray s starts at its offset point and runs a length ℓ_s through
the grid. All sub-rays of a row are sampled at K_i = ⌈max_s ℓ_s / (Δ/3)⌉ midpoints, and

  A_ij = (1/n²) Σ_s Σ_k (ℓ_s / K_i) · 1[p_sk ∈ V_j].

This matters: a single central ray would make each row a line, while the real acceptance of a
tracker is a sheared rectangular tube about 35 cm wide. The tube is what smears features in a real
detector.

---

## 7. Reconstruction solver

### 7.1 Weighted SIRT

The system is underdetermined. It is solved with SIRT (simultaneous iterative reconstruction):

  x^{k+1} = x^k + ω C Aᵀ R (b − A x^k),  R = diag(1/Σ_j a_ij),  C = diag(1/Σ_i a_ij).

SIRT updates all voxels from all rows at once, so it does not depend on row order. It is a
preconditioned Landweber step and semi-converges: it first approaches the object, then fits the
noise. The iteration count therefore acts as a regulariser.

Statistical weighting: apply SIRT with ω = 1 to the whitened system Ã = W^{1/2}A,
b̃ = W^{1/2}λ:

  x′_j = x_j + C̃_j Σ_i A_ij w_i R̃_i r_i,  r_i = λ_i − (A x)_i,
  R̃_i = 1/Σ_j √w_i A_ij,  C̃_j = 1/Σ_i √w_i A_ij.

Note that the effective weight of a row then scales as 1/(σ_i L_i), not 1/σ_i², where L_i is
the row's total path. This is a property of SIRT worth knowing when comparing with least squares.

### 7.2 Constraints and support

- **Non-negativity:** each update is projected onto x ≥ 0.
- **Two-view support:** only voxels crossed by rows from at least 2 positions are unknowns; all
  others are held at zero. A voxel seen from one position carries no height information, since
  the solver could put that position's residual anywhere along the ray.
- **Coverage damping (optional, off in production):**
  x′_j ← x′_j / d_j, with d_j = 1 + μ · median(c)/c_j and c_j = Σ_i √w_i A_ij.
  See Section 12 for why it is off.

### 7.3 Horizontal total variation

After each SIRT step the image v is denoised by

  min_{u ≥ 0} ½‖u − v‖² + γ (‖D_x u‖₁ + ‖D_y u‖₁ + ζ‖D_z u‖₁),  ζ = 0.

The smoothing is **purely horizontal**. Height information comes from parallax, and vertical
smoothing would blur exactly what we are trying to measure. The strength scales with the image,
γ = α · P95{v_j > 0} with α = 0.03. The problem is solved approximately with Chambolle's dual
projection (step τ = 1/[4(2 + ζ²)], 10 inner steps, warm-started dual field). Alternating
algebraic and TV steps this way is the ASD-POCS scheme.

### 7.4 Iterate selection

Every iterate is scored by χ²_k = Σ w_i r_i² / N_w. All 150 iterations are run and the iterate
with the lowest χ² is returned; there is no stopping rule. Nominal: χ² falls from 44.1 at
x = 0 to 2.37 per row at k* = 18. With regularisation and an unknown number of effective degrees
of freedom, this is not a calibrated goodness of fit.

### 7.5 Pseudocode

```
R̃_i = 1/Σ_j √w_i A_ij ;  C̃_j = 1/Σ_i √w_i A_ij ;  d_j from damping (1 if off)
x = 0 ; P = 0 ; best = ∞ ; τ = 1/(4(2+ζ²))
for k in 0..K-1:
    r = λ − A x ;  χ² = Σ w r² / N_w
    if χ² < best: best = χ² ; x* = x
    v_j = max(x_j + C̃_j Σ_i A_ij w_i R̃_i r_i, 0) / d_j   for j in support, else 0
    γ = α · percentile95(v > 0)
    repeat 10:  P = clip(P + τ ∇_ζ max(v + div P, 0), −γ, γ)
    x = max(v + div P, 0) ;  x_j = 0 outside support
return x*
```

---

## 8. Pose self-calibration

The position and azimuth of pos1 were not surveyed. Only a rough floor offset prior (1.75 m) was
known, and both positions are assumed to stand on the same level. The pose θ = (x₁, y₁, φ₁) is
fitted by **cross-position prediction**: reconstruct from one position, predict the other.

  S_{a→b} = (1/|I_b|) Σ_{i ∈ I_b} w_i (r_i − r̄_b)²,  r_i = λ_i − (A x̂_a)_i,

with r̄_b the weighted mean residual, so the predicted view has a free offset.

- Training reconstructions: plain weighted SIRT, no TV, non-negativity on every voxel (a
  two-view support would move with the pose), at most 60 iterations or until χ² = 1, on a 0.4 m
  lattice.
- The objective averages both ordered pairs **over two lattices shifted by half a cell**.
  Without this, a coarse lattice aliases the beam pitch and the objective locks onto it.
- Powell's method, ≤ 60 iterations, bounds ±1 m and ±10° around the prior; spreads from 8
  Poisson replicas.

Result: x₁ = 1.79 ± 0.19 m, y₁ = 0.62 ± 0.05 m, baseline 1.89 m, φ₁ = −0.2 ± 1.0°.
The objective is shallow and rugged along one axis, and the fitted coordinate stays close to its
prior, so the baseline (and with it the scale of every height) rests largely on the prior.
Azimuths below about 1° are invisible, because small rotations leave the binned rows unchanged.
The pose is an internal calibration, not a survey. **For a new project: survey the detector
positions and azimuths.** The pose is the largest single uncertainty of every height here.

---

## 9. Height of the effective ceiling plane

Three estimators, all at the same pose, drawing on different parts of the data.

### 9.1 Parallax scan

Each sky image is reduced to an across-beam profile P_p(s_x) (mean λ over |s_y| < 0.32) and an
along-beam profile (over |s_x| < 0.45). The profiles are projected to a trial plane at height z
through X = x_p + s(z − z_p). The correlation ρ(z) of the mean-subtracted projected profiles of the
two views peaks where the shadows align. Scanning 4–9 m (81 heights) gives 7.06 m for the beams
(ρ = 0.88) and 6.31 m for the features along them (ρ = 0.92). This coarse scan seeds the
triangulation.

### 9.2 Beam-centre triangulation (z_y) and joint triangulation (z)

Shadow peaks are refined by a parabola and matched between positions within 0.6 m at the parallax
height. A peak at tangent t_pk from position p defines a ray; with all beams at one height,

  min over (z, {X_k}, {Y_m}) of
  Σ_{p,k} [((X_k − x_p)/(z − z_p) − t^x_pk)/σ_t]² + Σ_{p,m} [((Y_m − y_p)/(z − z_p) − t^y_pm)/σ_t]²

using Levenberg–Marquardt, with σ_t = 0.0144 (rms angular error of a sky bin). The covariance is
(JᵀJ)⁻¹ scaled by χ²/ν.

- **z_y** (first sum only, 4 beam centres): 6.91 ± 0.73 m. This is the most precise estimator,
  and its budget is dominated by the pose.
- **z** (adding the 3 features along the beams: the transverse member and the room ends):
  6.76 ± 1.61 m, χ²/ν = 0.95. Its large total comes from the half-turned sky reference, under
  which no beam centre is found and the fit rests on the weaker features alone.

### 9.3 Data-driven autofocus (ẑ)

For a trial height z, each position is reconstructed into **a single layer** (0.3 m thick) at
z and used to predict the other position. The score is the trimmed mean (below the 90th
percentile) of w(r − r̄)², averaged over both pairs and two half-shifted lattices. A layer at
the wrong height projects each view's shadows to the wrong places in the other, so the score is
lowest where the views agree. The scan runs over 6–8 m in 0.2 m steps, refined to 0.1 m, and the
height is the vertex of a parabola through the three lowest points.

Result: ẑ = 7.42 ± 0.92 m. It needs no peak finding, matching or feature model. The score is
shallow and has a second, slightly higher minimum. In phantoms with beams injected at known
heights, ẑ lies 0.26 m above the layer centre on average (worst case 0.52 m). This bias is not
corrected.

The three heights agree within their totals. This is a consistency check, not independent
confirmation: they share data and pose.

### 9.4 Angular period and pitch

The across-beam profile over |s_x| < 0.6 is detrended by a cubic, Hann-windowed and Fourier
transformed. The amplitude peak (harmonic ≥ 2) is refined parabolically, f* = f_k + δ·Δf, and the
period is T = 1/f*. The period needs neither pose nor height. Pitch = T̄ · z = 1.56 ± 0.34 m at
the joint height.

### 9.5 Image gate (a check of the voxel field)

The voxel layer nearest the joint height, averaged over |y| < 2 m and smoothed by 0.12 m, is
compared with the beam positions seen from both views. Mean offset: 0.34 m, above the 0.15 m
tolerance, mostly from one outer peak. **The image fails this check**, and the paper says so.

---

## 10. Beam depth

The thickness h = z_top − z_bottom is fitted to the opacity rows in the band |s_y| ≤ 0.32
(864 rows). Each beam is a box (width w, bottom z₀, thickness h) of fixed length along y, with a
smooth polynomial background per position (degree 2 in s_x, s_y).

### 10.1 Flexible matched-beam fit: does not resolve h

The beam term is Σ_k κ_k L̄_ik with free centres X_k and κ_k ≥ 0. The admitted ray midpoints are
uniform over the aperture rectangle, so their across-beam offset is the sum of two uniform
variables of widths W₁ and W₂ (the rectangle projected on the across-beam axis). That sum has a
trapezoidal distribution. With W_> = max, W_< = min and [u]₊ = max(u, 0):

  F(x) = ([x + (W_> + W_<)/2]₊² − [x + (W_> − W_<)/2]₊² − [x − (W_> − W_<)/2]₊² + [x − (W_> + W_<)/2]₊²) / (2 W_> W_<),

and G = ∫F is the corresponding piecewise cubic (denominator 6 W_> W_<). Between
z_lo = max(z₀, z_p) and z_hi = z₀ + h the mean path through beam k is

  L̄_ik = √(1 + s_x² + s_y²) · clip( Σ_{e=±} e [G(u_e) − G(v_e)] / s_x , 0, z_hi − z_lo ),

with u_± = X_k ± w/2 − x_p − s_x(z_lo − z_p) and v_± the same at z_hi. The linear parameters
(κ, background) are eliminated by variable projection (bounded least squares when a κ goes
negative). The non-linear (z₀, w, h, X_k) are fitted by a bounded trust-region method from starts
h ∈ {0.6, 1.2, 1.8} m.

Result: h runs to its lower bound (χ²/ν = 2.84), and a χ² profile up to h = 3 m is minimal at the
thin edge. **This model does not resolve the thickness, and no thickness is reported from it.**

### 10.2 Continued-array conditional fit

Fix the relative beam centres: the 4 triangulated centres are continued at their median spacing by
2 beams at each end, and only a common shift |ξ| ≤ 0.3 m is free. Average **transmission**, not
path, over Q = 32 × 3 aperture offsets, with column opacities C_b ∈ [0, 2] at normal incidence:

  λ_i^beam = −ln [ (1/Q) Σ_q exp( −Σ_b ℓ_iqb C_b / h ) ],

evaluated as a log-sum-exp; the background is projected out at each evaluation. Averaging
transmission rather than path is the correct order: the detector averages counts over its aperture,
and exp is non-linear.

Result: h = 1.46 ± 0.09 (stat) ± 0.94 (total) m, w = 0.475 ± 0.079 m, z₀ = 6.06 ± 0.83 m,
χ²/ν = 2.3. The total of h is about two thirds of its value, dominated by **array completeness**
(how many beams exist beyond those triangulated) and the **background model**. These values are
conditional on the array model. The 1.2 m tape measurement on site was used only as an external
comparison, never as a fit input or target.

**Recovery controls** (simulated band opacities from the array model + noise, 20 replicas per
case): true h = 0.6, 1.2, 1.8 m are recovered with bias ≤ 0.024 m and spread ≤ 0.072 m.
A uniform slab term missing from the model shifts h by −0.013 m; missing outer beams by 0.03 m.

---

## 11. The voxel image and its limits

- **Beam-minus-gap profile:** Π(z) = q̄_on(z) − q̄_off(z), averaging voxel columns on and between
  the fitted beams. Its FWHM is 1.98 m (6.32–8.30 m). This characterises the image, not a
  thickness: it is mostly the two-view height resolution.
- **Height resolution of two views:** δz ≈ √2 σ_t z² / b, about 0.5 m at 6 m here. Use this
  formula at the design stage: halving z or doubling the baseline gains a factor 4 or 2.
- **Coverage:** only the central part of the volume is seen by both positions. The highest voxel
  values sit along the edges of the support, where rows are most oblique, and these values are
  artefacts of the geometry (Section 12).

---

## 12. Where does the solver put opacity that is not there? (support study)

**Phantom:** the measured ceiling (triangulated centres and height, continued-array width and
depth, over a thin uniform slab), projected through the real rows, scaled to the data near the
zenith, with Gaussian noise of the per-row σ. It is empty below z = 5.76 m (1 m under its bottom
face). We measure the fraction of reconstructed opacity in this empty air.

| | Damped (μ = 0.05) | Undamped | Two-view support (nominal) |
|---|---|---|---|
| Phantom air, with noise | 37% | 9% | 11% |
| Phantom air, without noise | 47% | 27% | 13% |
| Data air | 44% | 27% | 18% |
| Data χ² per row | 0.59 | 0.57 | 2.37 |
| Prediction pos0 → pos1 (χ²/row) | 8.3 | 6.3 | 6.8 |
| Prediction pos1 → pos0 (χ²/row) | 10.5 | 8.6 | 9.5 |

Lessons:

- **Coverage damping is harmful here.** It works against the ceiling, where few rows cross each
  voxel, and in favour of the air near the detectors, where many do. It moved opacity into the air
  and worsened cross-position prediction. It is off in production.
- **The two-view support** roughly halves the noiseless air fraction. On the data it raises χ²
  from 0.57 to 2.37, because rows that previously ended in one-view voxels must now be explained
  inside the support. Part of that opacity is an oblique excess seen from pos1 on the side away
  from pos0, which the ceiling does not explain; its origin is open.
- The support was chosen after inspecting renders. The every-voxel solve is kept as a registered
  reconstruction systematic, and its correlation with the nominal image (0.47) is the lowest of
  all variants. **The image depends substantially on the support.**
- The bright voxels at the outskirts of the viewing cone (seen in the viewer) are where rows are
  most oblique and least constrained. Stricter angular filters before the 3D run would remove the
  most oblique rows. That is a change of input, so it has to be registered and run as a variant,
  not tuned by eye.

---

## 13. Internal validation (retrospective pilot)

Run on the same data, so every result here is **descriptive**: no p-values, no significance.

- **Count thinning:** binomial splitting of every histogram into training and held-out counts
  (3 folds). Every row is kept. On commonly covered bins, the held-out Poisson deviance of the
  image is 38% lower than that of a uniform slab.
- **Angular folds:** angular tiles are masked (5 folds). The image does worse than the slab in all
  5 folds. **This test is broken by construction:** the support is built from the training rows,
  so masking tiles removes every voxel that one position sees only through those rows, and the
  held-out rows then cross a ceiling held at zero. The fix is to build the support from the full
  row geometry (not the training rows) and rerun. That fix is open. The test is disclosed as an
  artefact in the paper.
- **Synthetic recovery** (known scenes, 5 count realisations each): lateral centroids are recovered
  closely, but the mean voxel-height error is −0.18 m for a thin and −1.02 m for a thick ceiling.
  Vertical position and depth are not established by the image.
- **Recovery trace:** ten noisy recovery cases and two known-geometry controls were replayed in a
  separate registered run; all 12 reproduce the original outcomes within tolerance.
- **Inner model selection** over TV/damping choices uses training data only, with nuisance fits
  shared across candidates; the selected model refits the pose on all training counts.

---

## 14. Uncertainties

**Statistical:** 50 Poisson resamplings of all three histograms, with rows, weights, pose and
lattice held fixed. The quoted value is the standard deviation about the replica mean; central
values come from the real data. Replica means can differ from the nominal (6.86 vs 6.76 m for z).

**Systematic:** refits with one input changed, each family entering as its largest shift, combined
in quadrature only in the final budget:

- flux scale ±3% and background degree ±1 (no effect on heights by construction);
- Highland multiple scattering above 0.5 GeV/c;
- each pose coordinate ±1σ;
- **registered families** (`experiments/E07_systematics3d/spec.md`, fixed before any variant ran,
  amended before the rerun with the final support):
  - *open-sky reference*: the four alternatives of Section 4.2;
  - *reconstruction*: TV ×½ and ×2, damping 0.01 and 0.05, every-voxel solve, spacing 0.15 and
    0.25 m, iterations halved;
  - *time stability*: early and late halves analysed separately (pos0 by day, pos1 by run). By the
    registered rule, half of a difference larger than twice its expected spread enters the budget.

**Height budget (m)**

| Source | z_y | z | ẑ |
|---|---|---|---|
| Statistics | 0.08 | 0.11 | 0.08 |
| Pose | 0.73 | 0.67 | 0.58 |
| Open-sky reference | 0.03 | 1.46 | 0.00 |
| Reconstruction | 0 | 0 | 0.71 |
| Time stability | 0 | 0 | 0 |
| **Total** | **0.73** | **1.61** | **0.92** |

**Depth budget (m), conditional on the array model.** Statistical spreads are scaled by
√(χ²/ν) = 1.52.

| Source | h | w | z₀ |
|---|---|---|---|
| Statistics (scaled) | 0.14 | 0.02 | 0.09 |
| Relative centres | 0.05 | 0.01 | 0.09 |
| Array completeness | 0.74 | 0.02 | 0.43 |
| Pose | 0.14 | 0.07 | 0.61 |
| Background | 0.44 | 0.01 | 0.31 |
| Open-sky reference | 0.21 | 0.01 | 0.09 |
| Time stability | 0.26 | 0 | 0.14 |
| **Total** | **0.94** | **0.08** | **0.83** |

Not included: absolute scale and height origin, the joint covariance of the pose coordinates, a
vertical offset of pos1, the uncalibrated detector response and any bias of the structural model.

---

## 15. Summary of results

| Quantity | Value | Comment |
|---|---|---|
| Beam-centre height z_y | 6.91 ± 0.73 m | relative to tracker plane; pose-dominated |
| Joint height z | 6.76 ± 1.61 m | sky-reference dominated |
| Autofocus height ẑ | 7.42 ± 0.92 m | +0.26 m bias in phantoms, uncorrected |
| Angular period | 0.2313 in tangent | pose- and height-free |
| Pitch | 1.56 ± 0.34 m | at joint height |
| Beam depth h | 1.46 ± 0.94 m | conditional on array model |
| Beam width w | 0.475 ± 0.079 m | conditional |
| pos1 pose | (1.79 ± 0.19, 0.62 ± 0.05) m, φ = −0.2 ± 1.0° | self-calibrated, prior-dependent |
| Sky dipole | 6.4% peak-to-peak at tan θ = 0.5 | from two roof orientations |

---

## 16. Checklist for a new project

Design and data taking:

1. **Survey every detector position and azimuth**, including the open-sky run. The pose was our
   largest uncertainty, and the roof orientation our largest sky systematic.
2. Choose the baseline from δz ≈ √2 σ_t z²/b. With two views, depth at voxel scale is out of reach
   unless b is comparable to z; plan more than two positions if depth matters.
3. Take the open-sky reference in at least two orientations. It measures the azimuthal sky
   structure without a detector model.
4. Record the run clock and check it against wall time.
5. Keep event-level data with all channel charges, not only the DAQ hit flags.

Analysis:

6. Reproduce the vendor histograms from the event files before changing the selection.
7. Calibrate pedestals and gains per channel from the data themselves.
8. Define opacity against the same detector's open-sky run; fit no per-position offsets.
9. Weight rows by replica spreads, and give zero weight to rows with degenerate replicas.
10. Model the aperture (sub-rays or transmission quadrature), not a central ray.
11. Regularise horizontally only; never smooth along z.
12. Use cross-position prediction to fit unknown poses, with half-shifted twin lattices.
13. Treat voxel vertical extent as resolution, not thickness. Measure depth only with an explicit
    structural model, and report it as conditional on that model.
14. Build any validation support from the full row geometry, never from the training rows.
15. Avoid coverage damping that favours well-covered voxels near the detectors; test any such
    weighting on a phantom with known empty air.

Discipline:

16. Register estimators and variants before running them; report failures and bounds.
17. Never tune configuration to reach an expected value. External tape measurements are
    comparisons, not targets.
18. NaN means "not measured". Errors fail loudly, and no partial outputs are written.
19. Statistical spreads (bootstrap) and systematic shifts stay separate until the final budget.
20. Every number in the paper comes from a generated macro; every figure from a script.

---

## 17. Code map

| Step | Module(s) in `src/cafetomo/` |
|---|---|
| DAQ histogram ingest | `ingest.py` |
| Event rebuild, pedestals, hit selection | `rawdata.py`, `rawcheck.py` |
| Gain calibration (Landau⊗Gauss) | `channelcal.py` |
| Open-sky reference, sky model | `sky.py`, `experiments/E04_sky-orientation/` |
| Opacity rows, weights | `opacity.py`, `angular.py` |
| Detector geometry, acceptance | `detector.py` |
| Forward model (A matrix) | `forward.py`, `raycast.py`, `voxels.py` |
| SIRT + TV solver | `inversion.py`, `reconstruct.py`, `backproject.py` |
| Support, damping | `support.py`, `experiments/E08_support/` |
| Pose self-calibration | `selfcal.py` |
| Parallax, triangulation, pitch | `beams.py`, `beamview.py`, `measure.py` |
| Autofocus | `autofocus.py`, `autofocusstudy.py` |
| Beam depth (flexible, array) | `beamdepth.py`, `arraydepth.py` |
| Resolution, coverage | `resolution.py` |
| Bootstrap, systematics | `bootstrap.py`, `systematics.py`, `robustness.py`, `experiments/E07_systematics3d/` |
| Internal validation, phantoms | `internal_validation.py`, `validation_split.py`, `prediction.py`, `phantom.py`, `recovery.py`, `validation.py` |
| 2D stripe study | `experiments/E05_maps2d-stripes/` |
| Export, viewer | `export.py`, `viewerbuild.py`, `viewer/` |
| Paper macros | `numbers.py`, `production.py` |

Commands are in [PIPELINE.md](PIPELINE.md), reproduction in [REPRODUCE.md](REPRODUCE.md), and the experiments with their run records in [`EXPERIMENTS.md`](../EXPERIMENTS.md).

---

## 18. References

- P. Gilbert, *J. Theor. Biol.* 36 (1972) 105 — SIRT.
- A. C. Kak and M. Slaney, *Principles of Computerized Tomographic Imaging* (1988).
- J. Gregor and T. Benson, *IEEE TMI* 27 (2008) 918 — SIRT convergence and weighting.
- P. C. Hansen and M. Saxild-Hansen, *J. Comput. Appl. Math.* 236 (2012) 2167 — AIR Tools, semi-convergence.
- A. H. Andersen and A. C. Kak, *Ultrason. Imaging* 6 (1984) 81 — SART.
- L. Rudin, S. Osher and E. Fatemi, *Physica D* 60 (1992) 259 — total variation.
- A. Chambolle, *J. Math. Imaging Vis.* 20 (2004) 89 — dual projection for TV.
- E. Y. Sidky and X. Pan, *Phys. Med. Biol.* 53 (2008) 4777 — ASD-POCS.
- M. J. D. Powell, *Comput. J.* 7 (1964) 155 — derivative-free minimisation.
- G. H. Golub and V. Pereyra, *SIAM J. Numer. Anal.* 10 (1973) 413 — variable projection.
- J. J. Moré, *Lecture Notes in Math.* 630 (1978) 105 — Levenberg–Marquardt.
- F. J. Harris, *Proc. IEEE* 66 (1978) 51 — windows for spectral analysis.
- V. L. Highland, *Nucl. Instrum. Meth.* 129 (1975) 497 — multiple scattering.
- T. H. Johnson, *Phys. Rev.* 43 (1933) 834 — east–west effect.
- L. W. Alvarez et al., *Science* 167 (1970) 832 — muon radiography of the Second Pyramid.
