"""make devset: importing the external dev set (section 6.6) on a fake Roboflow export."""

from __future__ import annotations

import io
import zipfile
from pathlib import Path

import pandas as pd
import pytest
from conftest import run_script
from PIL import Image
from synth import cup_photo

from latte.io import cfg_path, has_metadata

def jpeg_bytes(with_gps: bool = False, size: tuple[int, int] | None = None) -> bytes:
    img, _ = cup_photo()
    im = Image.fromarray(img)
    if size:
        im = im.resize(size)
    buf = io.BytesIO()
    if with_gps:
        exif = Image.Exif()
        exif[0x010F] = "PhoneMaker"                    # Make
        exif.get_ifd(0x8825)[2] = (49.0, 56.0, 21.0)   # GPSLatitude
        im.save(buf, "JPEG", exif=exif.tobytes())
    else:
        im.save(buf, "JPEG")
    return buf.getvalue()


def fake_export(path: Path) -> Path:
    """A Roboflow-style classification export: split/class/<name>_<ext>.rf.<hash>.<ext>."""
    files = {
        "README.roboflow.txt": b"exported from roboflow",
        "train/7/istockphoto-1234567-612x612_jpg.rf.aaaa1111.jpg": jpeg_bytes(),
        "train/9/gettyimages-998877_jpg.rf.bbbb.jpg": jpeg_bytes(),
        "train/3/heart02_jpg.rf.cccc2222.jpg": jpeg_bytes(with_gps=True),
        "train/3/heart02_jpg.rf.dddd3333.jpg": jpeg_bytes(),             # augmented copy
        "valid/5/0f3e9c1a-2b4d-4e5f-8a9b-1c2d3e4f5a6b_jpeg.rf.eeee.jpg": jpeg_bytes(size=(2048, 1536)),
        "test/4/heart14_png.rf.ffff.jpg": jpeg_bytes(),
        "test/4/broken_jpg.rf.0000.jpg": b"not a jpeg",
        "test/4/../../../escape_jpg.rf.1111.jpg": jpeg_bytes(),         # zip-slip name: never extracted
        "__MACOSX/train/3/._heart02_jpg.rf.cccc2222.jpg": b"resource fork",
    }
    with zipfile.ZipFile(path, "w") as zf:
        for name, data in files.items():
            zf.writestr(name, data)
    return path


def manifest(cfg) -> pd.DataFrame:
    return pd.read_csv(cfg_path(cfg, "dev_external") / "latte-art-hearts" / "MANIFEST.csv", dtype=str,
                       keep_default_na=False).set_index("source_file")


def test_import_drops_stock_duplicates_and_metadata(project, cfg, tmp_path):
    (tmp_path / "dl").mkdir()
    z = fake_export(tmp_path / "dl" / "latte-art-hearts.zip")
    r = run_script("scripts/import_dev.py", project, str(z))
    assert r.returncode == 0, r.stderr + r.stdout
    out = cfg_path(cfg, "dev_external") / "latte-art-hearts"
    kept = sorted(p.name for p in out.glob("*.jpg"))
    assert kept == ["0f3e9c1a-2b4d-4e5f-8a9b-1c2d3e4f5a6b.jpg", "heart02.jpg", "heart14.jpg"]
    for p in out.glob("*.jpg"):
        assert not has_metadata(p)
        with Image.open(p) as im:
            assert max(im.size) == int(cfg["ingest"]["max_side"])
    m = manifest(cfg)
    assert m.at["train/7/istockphoto-1234567-612x612_jpg.rf.aaaa1111.jpg", "status"] == "dropped_stock"
    assert m.at["train/7/istockphoto-1234567-612x612_jpg.rf.aaaa1111.jpg", "original_name"] == "istockphoto-1234567-612x612.jpg"
    assert m.at["train/9/gettyimages-998877_jpg.rf.bbbb.jpg", "status"] == "dropped_stock"
    assert m.at["train/3/heart02_jpg.rf.dddd3333.jpg", "status"] == "dropped_duplicate"
    assert m.at["test/4/broken_jpg.rf.0000.jpg", "status"] == "dropped_unreadable"
    assert "__MACOSX/train/3/._heart02_jpg.rf.cccc2222.jpg" not in m.index
    assert "split" in m.columns and m.at["valid/5/0f3e9c1a-2b4d-4e5f-8a9b-1c2d3e4f5a6b_jpeg.rf.eeee.jpg", "split"] == "valid"
    assert not any("class" in c or "label" in c or "score" in c for c in m.columns)  # labels are never kept
    assert not any("escape" in f for f in m.index)  # a ".." path is skipped, never written anywhere
    assert not list(tmp_path.rglob("escape*"))
    prov = (out / "PROVENANCE.txt").read_text()
    assert "CC BY 4.0" in prov and "universe.roboflow.com/home-r23oa/latte-art-hearts" in prov
    assert "dropped_stock: 2" in prov


def test_import_refuses_to_overwrite_then_replaces_with_exclusions(project, cfg, tmp_path):
    z = fake_export(tmp_path / "export.zip")
    assert run_script("scripts/import_dev.py", project, str(z)).returncode == 0
    r = run_script("scripts/import_dev.py", project, str(z))
    assert r.returncode == 1 and "--replace" in r.stderr
    drop = tmp_path / "drop.txt"
    drop.write_text("# watermarked\nheart14.png\nnot-there.jpg\n")
    r = run_script("scripts/import_dev.py", project, str(z), "--replace", "--exclude-list", str(drop))
    assert r.returncode == 0, r.stderr
    out = cfg_path(cfg, "dev_external") / "latte-art-hearts"
    assert not (out / "heart14.jpg").exists() and (out / "heart02.jpg").exists()
    assert manifest(cfg).at["test/4/heart14_png.rf.ffff.jpg", "status"] == "dropped_excluded"
    assert "matched nothing: not-there.jpg" in r.stdout


def test_import_from_unzipped_folder_then_qa_dev(project, cfg, tmp_path):
    z = fake_export(tmp_path / "export.zip")
    folder = tmp_path / "latte-art-hearts"
    with zipfile.ZipFile(z) as zf:
        for i in zf.infolist():
            if ".." in i.filename:
                continue
            target = folder / i.filename
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(zf.read(i))
    r = run_script("scripts/import_dev.py", project, str(folder))
    assert r.returncode == 0, r.stderr
    out = cfg_path(cfg, "dev_external") / "latte-art-hearts"
    assert sorted(p.stem for p in out.glob("*.jpg")) == ["0f3e9c1a-2b4d-4e5f-8a9b-1c2d3e4f5a6b", "heart02", "heart14"]
    q = run_script("scripts/qa_sheets.py", project, "--dev")
    assert q.returncode == 0, q.stderr
    st = pd.read_csv(cfg_path(cfg, "qa_dir") / "dev" / "circles.csv", dtype=str, keep_default_na=False)
    assert sorted(st["cup_id"]) == ["latte-art-hearts/0f3e9c1a-2b4d-4e5f-8a9b-1c2d3e4f5a6b",
                                    "latte-art-hearts/heart02", "latte-art-hearts/heart14"]


@pytest.mark.parametrize("bad", ["missing.zip", "notzip.txt"])
def test_import_rejects_bad_sources(project, tmp_path, bad):
    if bad == "notzip.txt":
        (tmp_path / bad).write_text("hello")
    r = run_script("scripts/import_dev.py", project, str(tmp_path / bad))
    assert r.returncode == 1


def test_import_with_nothing_usable_fails(project, tmp_path):
    z = tmp_path / "stock.zip"
    with zipfile.ZipFile(z, "w") as zf:
        zf.writestr("train/1/istockphoto-1-612x612_jpg.rf.a.jpg", jpeg_bytes())
    r = run_script("scripts/import_dev.py", project, str(z))
    assert r.returncode == 1 and "nothing was imported" in r.stderr


def test_keep_scores_writes_class_folder_scores(project, cfg, tmp_path):
    z = fake_export(tmp_path / "export.zip")
    r = run_script("scripts/import_dev.py", project, str(z), "--keep-scores")
    assert r.returncode == 0, r.stderr
    out = cfg_path(cfg, "dev_external") / "latte-art-hearts"
    s = pd.read_csv(out / "SCORES.csv", dtype={"dev_id": str}).set_index("dev_id")
    assert s["score"].to_dict() == {"heart02": 3, "0f3e9c1a-2b4d-4e5f-8a9b-1c2d3e4f5a6b": 5, "heart14": 4}
    assert "SCORES.csv" in (out / "PROVENANCE.txt").read_text()


def test_scores_not_kept_by_default(project, cfg, tmp_path):
    z = fake_export(tmp_path / "export.zip")
    assert run_script("scripts/import_dev.py", project, str(z)).returncode == 0
    assert not (cfg_path(cfg, "dev_external") / "latte-art-hearts" / "SCORES.csv").exists()


def test_own_mode_refuses_keep_scores(project, tmp_path):
    z = fake_export(tmp_path / "export.zip")
    r = run_script("scripts/import_dev.py", project, str(z), "--own", "--keep-scores")
    assert r.returncode == 1 and "own_test_scores" in r.stderr
