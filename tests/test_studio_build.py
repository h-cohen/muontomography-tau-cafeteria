"""The studio viewer embeds an export with its arrays reordered x-fastest."""

import base64
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest

BUILD = Path(__file__).resolve().parents[1] / "viewer" / "studio" / "build.py"
spec = importlib.util.spec_from_file_location("studio_build", BUILD)
studio = importlib.util.module_from_spec(spec)
spec.loader.exec_module(studio)

SHAPE = (3, 4, 5)


def write_export(directory, shape=SHAPE):
    directory.mkdir()
    meta = {
        "shape": list(shape),
        "spacing_m": 0.2,
        "fit_info": {"best_chi2": 2.0, "chi2_history": [9, 2]},
    }
    (directory / "meta.json").write_text(json.dumps(meta))
    n = int(np.prod(shape))
    volume = np.arange(n, dtype=np.float32).reshape(shape)
    np.save(directory / "volume.npy", volume)
    np.save(directory / "sigma.npy", volume / 10)
    snr = np.ones(shape)
    snr[0, 0, 0] = np.nan
    np.save(directory / "snr.npy", snr)
    np.save(directory / "views.npy", np.full(shape, 2, dtype=np.int16))
    np.save(directory / "rays.npy", np.full(shape, 7, dtype=np.int32))
    return volume


def embedded(page):
    text = page.split('<script id="run-data" type="application/json">', 1)[1].split("</script>", 1)[
        0
    ]
    return json.loads(text)


def test_arrays_are_embedded_x_fastest(tmp_path):
    volume = write_export(tmp_path / "export")
    out = studio.build(tmp_path / "export", tmp_path / "studio.html", "run-a")
    run = embedded(out.read_text())
    flat = np.frombuffer(base64.b64decode(run["volume"]), dtype=np.float32)
    nx, ny, nz = SHAPE
    i, j, k = 2, 1, 3
    assert flat[i + nx * (j + ny * k)] == volume[i, j, k]
    snr = np.frombuffer(base64.b64decode(run["snr"]), dtype=np.float16)
    assert snr[0] == 0.0  # NaN SNR is embedded as 0, below every gate
    assert run["meta"]["run_label"] == "run-a"
    assert run["meta"]["fit_info"] == {"best_chi2": 2.0}


def test_shape_mismatch_fails(tmp_path):
    write_export(tmp_path / "export")
    meta = json.loads((tmp_path / "export" / "meta.json").read_text())
    meta["shape"] = [5, 4, 3]
    (tmp_path / "export" / "meta.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="shape"):
        studio.build(tmp_path / "export", tmp_path / "studio.html", "run-a")
