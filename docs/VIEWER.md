# Interactive viewers

Two self-contained HTML viewers show the reconstructed voxel field of an exported run
(`cafetomo export`). Both embed the run; display settings never change the reconstruction.

| Viewer | Build | Library | Use |
|---|---|---|---|
| WebGL viewer (`viewer/src`, `viewer/shell.html`) | `make viewer` | none (works offline) | reference viewer, tested in `viewer/test` and `tests/viewer`; paper render |
| Studio (`viewer/studio`) | `make studio RUNS=<run>` | three.js 0.169 from unpkg | presentation and exploration: voxel blocks down to 5 cm display grid, threshold control, volume/surface/MIP modes, sections, oblique cut, fields of view, fitted beams |

## Studio

```bash
make studio RUNS=runs/joint3d-2026-10-30/baseline   # needs RUNS/export
xdg-open runs/joint3d-2026-10-30/baseline/studio.html
```

- **Render modes:** Voxels (default, blocks at 80% opacity), Volume (lit emission–absorption
  ray march), Surface (shaded iso-surface with flat caps where the crop cuts solid), Max
  projection.
- **Threshold:** typed value, log slider, ±5/20/25% buttons, keys `[` `]`, or drag on the
  histogram; the card counts the gated voxels above it in the crop.
- **Voxel grid:** 80/60/40 cm average 4³/3³/2³ solved voxels; 20 cm is the solve; 10/6.7/5 cm
  draw the trilinearly interpolated field (display only; each sub-block is hidden with its
  parent voxel's gates). Block size shrinks blocks inside their cells.
- **Gates:** minimum views (2 by default, as the production solve), SNR, maximum σ, minimum rays.
- **Crop box, oblique cut plane, section planes** (x, y, z, with contours at 1× and 2× the
  threshold), **fields of view** (pos0, pos1 or their overlap, brightness = acceptance per solid
  angle), **fitted beams** (model, number shown from the middle, window shift).
- Hover reads out position, ρ ± σ, SNR and views of the voxel under the cursor. `?` lists the
  keys. `#draft` after the file name renders at half resolution for slow GPUs.

## WebGL viewer

### Build and open

```bash
make viewer
xdg-open runs/viewer.html
```

The HTML embeds its data and can be opened directly in a WebGL-capable browser.
Alternatively, serve the generated directory:

```bash
uv run python -m http.server 8000 --bind 127.0.0.1 --directory runs
```

Open [http://localhost:8000/viewer.html](http://localhost:8000/viewer.html).
Stop the server with Ctrl+C. This serves the file; it does not rerun the analysis.

To rebuild only the HTML from an existing export, bypassing upstream Make targets:

```bash
uv run cafetomo viewer --export runs/export --out runs/viewer.html
```

To rebuild the viewer of the published baseline (the nominal full-data volume in
the paper) without refitting anything, export the archived volume with the
canonical `results/` into a fresh directory, then build the HTML:

```bash
uv run cafetomo export --config configs/cafeteria.yaml --pose results/pose.json \
  --voxels runs/response-aware-2026-10-07/voxels \
  --bootstrap runs/response-aware-2026-10-07/bootstrap \
  --results results --out runs/viewer-baseline/export
uv run cafetomo viewer --export runs/viewer-baseline/export --out runs/viewer.html
xdg-open runs/viewer.html
```

Choose a new `--out` directory rather than writing into the archived
`runs/response-aware-2026-10-07/export/`.

The viewer opens with the clip box set by `volume.viewer_clip_m` in
`configs/cafeteria.yaml` (x, y, z in world metres; display-only, read by no
analysis): the ceiling region over both positions, clip fractions
x 0.32–0.68, y 0.31–0.67, z 0.54–0.90 on the baseline grid. Re-export to apply a
change. Without it, the x/y `viewer_crop_xy_m` box is used. Note that
`viewer_crop_xy_m` also sets the beam parallax-scan range, so it is not a pure
display setting.

The viewer displays the reconstructed room and toggleable fitted-beam bodies and outlines.
Overlays sit in cards under **Camera & view**. Use **Fitted beams** to show/hide
the overlay, its **opacity** slider to fade it (0% hides both faces and edges),
and its round color swatch to choose its color (defaults: gray, 50%). These controls are
independent of voxel opacity, thresholds and the fitted dimensions. The PNG
export includes the currently displayed overlays and the legend panel (colour
bar and every visible legend line); uncheck **Fitted beams** or set the beam
opacity to 0% for a voxel-only room image.

**smoothing** (Transfer section, **Voxel cubes** at cube size 1× only) is a
display-only interpolation of the solved voxels; it adds no information and
never changes the reconstruction (the 0.2 m grid is a grid, not a resolution:
the banner reports a vertical depth resolution of about 0.27 m).

- **Off** (default) draws each solved voxel as a block, exactly as before.
- **2×**, **4×** and **8×** sample the trilinearly interpolated density on a
  0.1 m, 0.05 m or 0.025 m sub-grid and draw the samples at or above
  **cube threshold** as cubes of that size, with the same face shading, rim and
  opacity as Off.
- **Isosurface** draws the smooth surface of the interpolated field at
  **cube threshold**, shaded by its gradient like the fog and coloured by the
  interpolated density just inside it.

Every sub-sample or surface point belongs to one solved parent voxel and is
hidden exactly when that voxel is: the sigma, coverage and SNR gates, the clip
box, the clip plane and the slice decide per solved voxel, and gate fields are
never interpolated. At cube size > 1 the control is disabled, because merged
cubes bake their gates into block means and would have no single solved
parent. Fast preview while interacting drops to Off and the idle render restores
the chosen mode. Hover still reports the solved voxel and its solved value. The
legend (and the PNG) adds a line such as `display: trilinear 4× (solved 0.2 m)`.

**Fields of view** (off by default) draws each detector position's geometric
acceptance as a translucent square frustum rising to the top of the volume.
A track is accepted when it crosses both outer planes of the active square
(width W, layer gap D), so the frustum starts as the W×W detector square and
widens by W/D per metre of height (|tan θ| ≤ W/D per detector axis, ≈ 0.91);
each frustum is rotated by its fitted azimuth. **show** selects **Separate views**
(every frustum) or **Intersection only** (the region all positions see,
outlined by horizontal contour rings up to the shared ceiling footprint; offered
only when the views overlap). **Shade by acceptance** (on by default) fills the
region with a glow whose brightness follows the tracker's relative acceptance
per solid angle for the direction from each detector centre, the same formula
as `Detector.acceptance`: (1 − |tx|/T)(1 − |ty|/T)(1 + tx² + ty²)^−1.5 with
T = W/D, normalised to 1 at the zenith. It is brightest straight above each
detector and falls to zero at the acceptance edge. Separate views add their
weights; the intersection takes their geometric mean, which vanishes wherever any
view is blind. Unchecked, separate views draw flat translucent walls and the
intersection a uniform fill. **opacity** defaults to 60%, which draws the
overlay as designed; lower values fade it (0% hides it) and 100% saturates it to
a solid fill. The color swatch recolors it. The
frusta come from `detector_geometry` in `meta.json`; exports made before that
field existed hide the control. Like the beams, this is display-only context.

**Beam fit** selects the geometry shown. When available, the default is the
**Conditional continued array (z depth)**: its vertical extent is
`ztop - zbottom = h`, currently 1.45 m. The legend marks it conditional and labels
the 0.11 m spread as counting variation under fixed array/pose assumptions.
**Matched-beam baseline** remains selectable: its roughly 0.067 m vertical extent
is a bound optimizer result, labelled physically unresolved. Older exports with
only one fit still work.

Depth always means **z-axis thickness**, not the long y-axis span or transverse
x width. The earlier flat overlay displayed the unresolved baseline, not the
1.45 m conditional estimate. Switching fits changes only the displayed boxes;
it does not stretch the voxel field or rerun the inference. The color and opacity
controls affect filled faces and outlines in either model. For presentation, the
conditional overlay hides its leftmost and rightmost boxes, and displayed boxes
use 80% of the fitted y span, centred on the same midpoint. These display crops
do not alter the exported fits or their vertical z thickness.

