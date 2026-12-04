"""Import an external development image set into data/dev_external/ (section 6.6).

    make devset SRC=~/Downloads/latte-art-hearts.zip
    make devset SRC=~/Downloads/latte-art-hearts          # a folder works too (Safari unzips downloads)
    make devset SRC=... ARGS="--replace --exclude-list dev_drop.txt"
    make owntest SRC=~/Pictures/latte-test                 # add your own test photos -> data/own_test (committed)

With --own (``make owntest``) the photos are the team's own test set: each is
named own_<hash of its pixels> (so no file names, folders or capture times are
kept, and re-importing the same photo never changes its id), stripped and
resized as below, and added to data/own_test. Run it again with new photos to
add them; ARGS=--replace starts over. The stock, duplicate-name and exclude
rules below are for the external set only.

The only set the brief allows is the Roboflow Universe "latte-art-hearts" set,
originally only for developing rim detection and segmentation. The folder is
gitignored: the images are never committed or redistributed.

What it does, for every .jpg/.jpeg/.png in the export (a zip is read in
memory and never extracted, so no path inside it can write anywhere):

- **Drops stock photos.** Files whose original name marks them as commercial
  stock (iStock, Getty, Shutterstock, Adobe Stock, Dreamstime, ...). The
  uploader can't relicense those under CC BY, so we don't use them at all.
- **Drops names you list** with ``--exclude-list FILE`` (one original file
  name per line, ``#`` for comments), e.g. watermarked images found in QA.
- **Keeps one copy per original image.** Roboflow renames files to
  ``<name>_<ext>.rf.<hash>.<ext>``, and augmented copies share ``<name>``.
- **Strips all metadata** (EXIF incl. GPS, XMP, ICC) and resizes to 1024 px,
  exactly like ``make ingest``.
- **Ignores the class folders** unless ``--keep-scores`` is given. Then the
  set's 1-10 score for each kept image (its class folder) goes in
  ``SCORES.csv``, for ``make train-ext`` (the students' decision of 2026-12-02
  to train a good / not-good classifier on this set; see CLAUDE.md section 17).

It writes ``data/dev_external/<name>/<id>.jpg``, plus ``MANIFEST.csv`` (one row
per file in the export: what was kept or dropped, and why) and
``PROVENANCE.txt`` (source, licence, attribution, the rules above).
Then run ``make qa ARGS=--dev`` and ``make features ARGS=--dev``.
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import io
import re
import shutil
import sys
import warnings
import zipfile
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Callable, Iterator

import pandas as pd
from PIL import Image

from latte.io import DEFAULT_CONFIG, _atomic_write_csv, cfg_path, has_metadata, load_config, strip_and_resize

DEFAULT_NAME = "latte-art-hearts"
DEFAULT_URL = "https://universe.roboflow.com/home-r23oa/latte-art-hearts"
DEFAULT_LICENSE = "CC BY 4.0"
DEFAULT_CREDIT = 'Roboflow Universe workspace "Home" (home-r23oa)'

# Commercial stock libraries: an uploader can't relicense these images.
STOCK = re.compile(
    r"istock|getty|shutterstock|adobe[-_ ]?stock|dreamstime|depositphotos|123rf|alamy|bigstock|canstock"
    r"|stock[-_ ]?photo|pond5|agefotostock|masterfile|superstock|fotolia|colourbox|panthermedia",
    re.IGNORECASE,
)
ROBOFLOW_NAME = re.compile(r"^(?P<orig>.+)_(?P<ext>jpe?g|png|webp|bmp|gif|tiff?|heic)\.rf\.[0-9a-zA-Z]+$", re.IGNORECASE)
SPLITS = ("train", "valid", "test")
MAX_MEMBER_BYTES = 50 * 1024 * 1024     # one image
MAX_TOTAL_BYTES = 2 * 1024 * 1024 * 1024  # the whole export, uncompressed
MAX_PIXELS = 60_000_000

MANIFEST_COLUMNS = ["dev_id", "source_file", "original_name", "split", "status", "sha256"]


@dataclass
class Member:
    path: str          # path inside the export, POSIX style
    size: int
    read: Callable[[], bytes]


def original_name(member_path: str) -> str:
    """The file name before Roboflow renamed it (``heart02_jpg.rf.ab12.jpg`` -> ``heart02.jpg``)."""
    p = PurePosixPath(member_path)
    m = ROBOFLOW_NAME.match(p.stem)
    return f"{m['orig']}.{m['ext'].lower()}" if m else p.name


def split_of(member_path: str) -> str:
    parts = [s.lower() for s in PurePosixPath(member_path).parts[:-1]]
    return next((s for s in parts if s in SPLITS), "")


def is_stock(name: str) -> bool:
    return bool(STOCK.search(name))


def safe_id(name: str) -> str:
    stem = PurePosixPath(name).stem
    s = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_-")[:80]
    return s or "image"


def _skip(path: str) -> bool:
    parts = PurePosixPath(path).parts
    return any(p.startswith(".") or p == "__MACOSX" for p in parts)


@contextmanager
def open_source(src: Path, exts: set[str]) -> Iterator[list[Member]]:
    """Image files in a zip (read in memory, never extracted) or a folder, in a stable order."""
    if src.is_dir():
        found = []
        for f in sorted(src.rglob("*")):
            rel = f.relative_to(src).as_posix()
            if f.is_file() and not f.is_symlink() and f.suffix.lower() in exts and not _skip(rel):
                found.append(Member(rel, f.stat().st_size, f.read_bytes))
        yield found
        return
    with zipfile.ZipFile(src) as zf:
        infos = [i for i in zf.infolist() if not i.is_dir()]
        total = sum(i.file_size for i in infos)
        if total > MAX_TOTAL_BYTES:
            raise ValueError(f"{src.name} unpacks to {total / 1e9:.1f} GB; that is not a 115-image export")
        found = []
        for i in sorted(infos, key=lambda i: i.filename):
            name = i.filename.replace("\\", "/")
            if PurePosixPath(name).suffix.lower() in exts and not _skip(name):
                found.append(Member(name, i.file_size, lambda i=i: zf.read(i)))
        yield found


def decode_check(data: bytes) -> None:
    """Raise if the bytes aren't a readable image of sane size."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", Image.DecompressionBombWarning)
        with Image.open(io.BytesIO(data)) as im:
            if im.width * im.height > MAX_PIXELS:
                raise ValueError(f"{im.width}x{im.height} is too large")
            im.verify()
        with Image.open(io.BytesIO(data)) as im:
            im.load()


def read_exclude_list(path: Path | None) -> set[str]:
    if path is None:
        return set()
    names = set()
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            names.add(line.lower())
    return names


def import_all(items: list[Member], out: Path, exclude: set[str], max_side: int, quality: int,
               rows: list[dict[str, str]]) -> None:
    """Write the kept images to out/ and append one manifest row per file to rows."""
    seen: dict[str, str] = {}   # original name (lower case) -> dev_id
    used_ids: set[str] = set()
    # Original images before augmented copies: train, then valid, then test, then anything else.
    order = {s: i for i, s in enumerate(SPLITS)}
    for m in sorted(items, key=lambda m: (order.get(split_of(m.path), len(SPLITS)), m.path)):
        orig = original_name(m.path)
        row = {"dev_id": "", "source_file": m.path, "original_name": orig, "split": split_of(m.path),
               "status": "", "sha256": ""}
        rows.append(row)
        if is_stock(orig) or is_stock(m.path):
            row["status"] = "dropped_stock"
            continue
        if orig.lower() in exclude:
            row["status"] = "dropped_excluded"
            continue
        if orig.lower() in seen:
            row["status"], row["dev_id"] = "dropped_duplicate", seen[orig.lower()]
            continue
        if m.size > MAX_MEMBER_BYTES:
            row["status"] = "dropped_unreadable"
            continue
        try:
            data = m.read()
            decode_check(data)
        except Exception:  # noqa: BLE001 -- any decoder failure means we skip the file
            row["status"] = "dropped_unreadable"
            continue
        row["sha256"] = hashlib.sha256(data).hexdigest()
        base = dev_id = safe_id(orig)
        k = 2
        while dev_id.lower() in used_ids:
            dev_id, k = f"{base}-{k}", k + 1
        dst = out / f"{dev_id}.jpg"
        strip_and_resize(io.BytesIO(data), dst, max_side, quality)
        if has_metadata(dst):
            dst.unlink()
            row["status"] = "dropped_metadata"
            continue
        used_ids.add(dev_id.lower())
        seen[orig.lower()] = dev_id
        row["status"], row["dev_id"] = "kept", dev_id


def pixel_id(data: bytes) -> str:
    """own_<10 hex>: a hash of the decoded pixels only, so it ignores metadata and file names."""
    with Image.open(io.BytesIO(data)) as im:
        arr = im.convert("RGB").tobytes()
        size = f"{im.width}x{im.height}".encode()
    return "own_" + hashlib.sha256(size + arr).hexdigest()[:10]


def import_own(items: list[Member], out: Path, max_side: int, quality: int) -> list[dict[str, str]]:
    """The team's own test photos: anonymous content-based ids, no name-based de-duplication.

    Returns one row per file (dev_id, status, source); the source path is only
    printed, never written to disk.
    """
    rows: list[dict[str, str]] = []
    have = {f.stem for f in out.glob("own_*.jpg")}
    seen: set[str] = set()
    for m in sorted(items, key=lambda m: m.path):
        row = {"dev_id": "", "status": "", "source": m.path}
        rows.append(row)
        if m.size > MAX_MEMBER_BYTES:
            row["status"] = "dropped_unreadable"
            continue
        try:
            data = m.read()
            decode_check(data)
            dev_id = pixel_id(data)
        except Exception:  # noqa: BLE001 -- any decoder failure means we skip the file
            row["status"] = "dropped_unreadable"
            continue
        row["dev_id"] = dev_id
        if dev_id in seen:
            row["status"] = "dropped_duplicate"
            continue
        seen.add(dev_id)
        if dev_id in have:
            row["status"] = "already_imported"
            continue
        dst = out / f"{dev_id}.jpg"
        strip_and_resize(io.BytesIO(data), dst, max_side, quality)
        if has_metadata(dst):
            dst.unlink()
            row["status"] = "dropped_metadata"
            continue
        row["status"] = "kept"
    return rows


def scores_table(manifest: pd.DataFrame) -> pd.DataFrame:
    """dev_id, score for kept images whose parent folder (the Roboflow class) is an integer."""
    rows = []
    for r in manifest[manifest["status"] == "kept"].itertuples():
        cls = PurePosixPath(r.source_file).parent.name
        if cls.isdigit():
            rows.append({"dev_id": r.dev_id, "score": int(cls), "split": r.split})
    return pd.DataFrame(rows, columns=["dev_id", "score", "split"])


def provenance_text(args: argparse.Namespace, src: Path, kept: int, counts: dict[str, int]) -> str:
    if args.own:
        dropped = "\n".join(f"  {k}: {v}" for k, v in sorted(counts.items()) if k != "kept")
        return f"""Own test photos (taken by the team)
Last import: {dt.date.today().isoformat()}
Photos:      {kept}
Last import, not added:
{dropped or "  none"}

A held-out test set for the classifier trained on the Roboflow set only (make test-ext). make
train-own trains a separate model (models/latte_good.joblib) on the scored ones. Metadata (EXIF incl. GPS, XMP, ICC) was stripped and images resized like make ingest.
Photos are named own_<hash of their pixels>, so no file names, folders or capture times are kept.
Scores go in labels/own_test_scores.csv.
"""
    use = ("- The set's 1-10 scores were kept in SCORES.csv, to train a good / not-good classifier\n"
           "  (make train-ext). They are a single unknown rater's scores, not the team's labels."
           if args.keep_scores else
           "- Used ONLY to develop and QA rim detection and segmentation; the set's class labels are not kept.")
    dropped = "\n".join(f"  {k}: {v}" for k, v in sorted(counts.items()) if k != "kept")
    return f"""External development images: {args.name}
Source:      {args.url}
Licence:     {args.license}
Credit:      {args.credit}
Imported:    {dt.date.today().isoformat()} from {src.name}
Kept:        {kept} image(s)
Not used:
{dropped or "  none"}

Rules (CLAUDE.md sections 6.6 and 17):
{use}
- Never committed or redistributed (data/dev_external/ is gitignored).
- Files named as commercial stock photos (iStock, Getty, ...) were dropped: the uploader can't
  relicense them, so the CC BY licence can't be relied on for them.
- Metadata (EXIF incl. GPS, XMP, ICC) was stripped and images resized to the ingest size.
See MANIFEST.csv for every file and what happened to it.
"""


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("source", help="the export: a .zip, or the folder it unpacked to")
    ap.add_argument("--config", default=str(DEFAULT_CONFIG))
    ap.add_argument("--name", default=DEFAULT_NAME, help=f"subfolder of data/dev_external (default {DEFAULT_NAME})")
    ap.add_argument("--url", default=DEFAULT_URL)
    ap.add_argument("--license", default=DEFAULT_LICENSE)
    ap.add_argument("--credit", default=DEFAULT_CREDIT)
    ap.add_argument("--exclude-list", type=Path, help="file of original file names to drop, one per line")
    ap.add_argument("--replace", action="store_true",
                    help="delete the output folder first (data/dev_external/<name>, or data/own_test with --own; "
                         "without --replace, --own adds photos)")
    ap.add_argument("--own", action="store_true",
                    help="the team's own test photos: add them to data/own_test (committed) with anonymous ids")
    ap.add_argument("--keep-scores", action="store_true",
                    help="write each kept image's class-folder score to SCORES.csv (for make train-ext)")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    src = Path(args.source).expanduser().resolve()
    if not src.exists():
        print(f"ERROR: {src} doesn't exist.", file=sys.stderr)
        return 1
    if not src.is_dir() and not zipfile.is_zipfile(src):
        print(f"ERROR: {src} is neither a folder nor a zip file.", file=sys.stderr)
        return 1
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", args.name):
        print(f"ERROR: --name must be letters, digits, '-' or '_', got {args.name!r}", file=sys.stderr)
        return 1
    if args.own and args.keep_scores:
        print("ERROR: --own photos are scored in labels/own_test_scores.csv, not by folder; drop --keep-scores.",
              file=sys.stderr)
        return 1
    out = cfg_path(cfg, "own_test").resolve() if args.own else cfg_path(cfg, "dev_external").resolve() / args.name
    if src == out or out in src.parents:
        print(f"ERROR: the source is inside {out}; download it somewhere else first.", file=sys.stderr)
        return 1
    if args.own:
        return main_own(args, cfg, src, out)
    if out.exists() and any(out.iterdir()):
        if not args.replace:
            print(f"ERROR: {out} already has files. Pass --replace (ARGS=--replace) to import again.",
                  file=sys.stderr)
            return 1
        shutil.rmtree(out)
    if src.is_dir():
        heic = [f.name for f in src.rglob("*") if f.suffix.lower() in (".heic", ".heif")]
        if heic:
            print(f"WARNING: {len(heic)} HEIC photo(s) can't be read and are skipped ({', '.join(heic[:3])} ...). "
                  "Set the iPhone to Settings > Camera > Formats > Most Compatible, or export them as JPEG.")
    try:
        exclude = read_exclude_list(args.exclude_list)
    except OSError as e:
        print(f"ERROR: can't read the exclude list: {e}", file=sys.stderr)
        return 1

    exts = {e.lower() for e in cfg["ingest"]["extensions"]}
    max_side, quality = int(cfg["ingest"]["max_side"]), int(cfg["ingest"]["jpeg_quality"])
    rows: list[dict[str, str]] = []
    try:
        with open_source(src, exts) as items:
            n_files = len(items)
            out.mkdir(parents=True, exist_ok=True)
            import_all(items, out, exclude, max_side, quality, rows)
    except (zipfile.BadZipFile, ValueError, OSError) as e:
        print(f"ERROR: can't read {src.name}: {e}", file=sys.stderr)
        return 1
    excluded_hit = {r["original_name"].lower() for r in rows if r["status"] == "dropped_excluded"}

    manifest = pd.DataFrame(rows, columns=MANIFEST_COLUMNS)
    _atomic_write_csv(manifest, out / "MANIFEST.csv")
    if args.keep_scores:
        scores = scores_table(manifest)
        if scores.empty:
            print("ERROR: --keep-scores, but no kept image sits in a numeric class folder.", file=sys.stderr)
            return 1
        _atomic_write_csv(scores, out / "SCORES.csv")
    counts = manifest["status"].value_counts().to_dict()
    kept = int(counts.get("kept", 0))
    (out / "PROVENANCE.txt").write_text(provenance_text(args, src, kept, counts))

    print(f"Imported {kept} image(s) into {out} from {n_files} file(s) in {src.name}.")
    for status in ("dropped_stock", "dropped_excluded", "dropped_duplicate", "dropped_unreadable", "dropped_metadata"):
        if counts.get(status):
            print(f"  {status.replace('_', ' ')}: {counts[status]}")
    missing = sorted(exclude - excluded_hit)
    if missing:
        print(f"WARNING: {len(missing)} name(s) in the exclude list matched nothing: {', '.join(missing[:5])}")
    if not kept:
        print("ERROR: nothing was imported.", file=sys.stderr)
        return 1
    print("Next: make qa ARGS=--dev   and   make features ARGS=--dev   (output in results/qa/dev/, gitignored)")
    return 0


def main_own(args: argparse.Namespace, cfg: dict, src: Path, out: Path) -> int:
    """--own: add the team's test photos to data/own_test (or start over with --replace)."""
    dev_root = cfg_path(cfg, "dev_external").resolve()
    if src == dev_root or dev_root in src.parents:
        print("ERROR: that is the external (Roboflow) set; --own is for photos the team took.", file=sys.stderr)
        return 1
    field = (Path(cfg["_root"]) / (cfg.get("paths") or {}).get("field_test", "data/field_test")).resolve()
    if src == field or field in src.parents or src in field.parents:
        print("ERROR: that folder is or contains the field-test photos (data/field_test); they must stay new cups "
              "the model never trained on.", file=sys.stderr)
        return 1
    if args.exclude_list:
        print("ERROR: --exclude-list isn't used with --own; just leave those photos out of the folder.",
              file=sys.stderr)
        return 1
    if args.replace and out.exists():
        shutil.rmtree(out)
    if src.is_dir():
        heic = [f.name for f in src.rglob("*") if f.suffix.lower() in (".heic", ".heif")]
        if heic:
            print(f"WARNING: {len(heic)} HEIC photo(s) can't be read and are skipped. Set the iPhone to "
                  "Settings > Camera > Formats > Most Compatible, or export them as JPEG.")
    exts = {e.lower() for e in cfg["ingest"]["extensions"]}
    max_side, quality = int(cfg["ingest"]["max_side"]), int(cfg["ingest"]["jpeg_quality"])
    try:
        with open_source(src, exts) as items:
            roboflow = [m.path for m in items if ROBOFLOW_NAME.match(PurePosixPath(m.path).stem)]
            if roboflow:
                print(f"ERROR: {len(roboflow)} file(s) look like a Roboflow export ({roboflow[0]}); "
                      "--own is for photos the team took.", file=sys.stderr)
                return 1
            out.mkdir(parents=True, exist_ok=True)
            rows = import_own(items, out, max_side, quality)
    except (zipfile.BadZipFile, ValueError, OSError) as e:
        print(f"ERROR: can't read {src.name}: {e}", file=sys.stderr)
        return 1
    counts = pd.Series([r["status"] for r in rows], dtype=str).value_counts().to_dict()
    ids = sorted(f.stem for f in out.glob("own_*.jpg"))
    # The committed manifest holds only the anonymous ids: no file names, folders or capture times.
    _atomic_write_csv(pd.DataFrame({"dev_id": ids}), out / "MANIFEST.csv")
    (out / "PROVENANCE.txt").write_text(provenance_text(args, src, len(ids), counts))
    print(f"Added {counts.get('kept', 0)} photo(s) to {out}; it now holds {len(ids)}.")
    for status in ("already_imported", "dropped_duplicate", "dropped_unreadable", "dropped_metadata"):
        if counts.get(status):
            print(f"  {status.replace('_', ' ')}: {counts[status]}")
    for r in rows:
        if r["status"] == "kept":
            print(f"  {r['source']} -> {r['dev_id']}.jpg")
    if not ids:
        print("ERROR: nothing was imported.", file=sys.stderr)
        return 1
    print("Next: make test-ext (adds a row per photo to labels/own_test_scores.csv), score each photo 1-10, "
          "then make test-ext again.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
