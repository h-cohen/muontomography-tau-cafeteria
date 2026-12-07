"""Build the self-contained three.js studio viewer from an exported run.

    uv run python viewer/studio/build.py EXPORT_DIR OUT.html [--label LABEL]

EXPORT_DIR is the output of `cafetomo export` (meta.json, volume/sigma/snr/views/rays.npy).
The arrays are reordered x-fastest for WebGL 3D textures and embedded as base64; three.js
itself loads from unpkg, so the page needs internet access for the library only.
"""

import argparse
import base64
import json
from pathlib import Path

import numpy as np

TEMPLATE = Path(__file__).with_name("studio.html")
PLACEHOLDER = "/*__RUN__*/null"
FIT_INFO_KEYS = ("best_chi2", "n_iter_used", "best_iter", "n_rows_used", "algorithm")


def x_fastest(array):
    # numpy C order of shape [nx, ny, nz] is z-fastest; WebGL 3D textures are x-fastest.
    return np.ascontiguousarray(np.transpose(array, (2, 1, 0)))


def payload(export_dir, label):
    export_dir = Path(export_dir)
    meta = json.loads((export_dir / "meta.json").read_text())
    fit = meta.get("fit_info", {})
    meta["fit_info"] = {k: fit[k] for k in FIT_INFO_KEYS if k in fit}
    meta["run_label"] = label

    def layer(name, dtype, nan=None):
        data = np.load(export_dir / f"{name}.npy")
        if nan is not None:
            data = np.nan_to_num(data, nan=nan)
        data = x_fastest(data.astype(dtype))
        if data.shape[::-1] != tuple(meta["shape"]):
            raise ValueError(
                f"{name}.npy has shape {data.shape[::-1]}, meta.json says {meta['shape']}"
            )
        return base64.b64encode(data.tobytes()).decode()

    return {
        "meta": meta,
        "volume": layer("volume", np.float32),
        "sigma": layer("sigma", np.float32),
        "snr": layer("snr", np.float16, nan=0.0),
        "views": layer("views", np.uint8),
        "rays": layer("rays", np.uint16),
    }


def build(export_dir, out, label):
    page = TEMPLATE.read_text()
    if page.count(PLACEHOLDER) != 1:
        raise ValueError(f"{TEMPLATE} must contain the run placeholder exactly once")
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page.replace(PLACEHOLDER, json.dumps(payload(export_dir, label))))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("export_dir")
    parser.add_argument("out")
    parser.add_argument("--label", help="run name shown in the viewer (default: from the path)")
    args = parser.parse_args()
    run = Path(args.export_dir).resolve().parent
    label = args.label or f"{run.parent.name} / {run.name}"
    print(build(args.export_dir, args.out, label))


if __name__ == "__main__":
    main()
