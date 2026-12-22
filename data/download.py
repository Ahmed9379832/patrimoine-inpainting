"""Téléchargement des données (à lancer sur Colab / Kaggle, pas en local si le réseau est filtré).

Usage :
    # 1) jeu principal recommandé par le sujet : Moroccan Zellige (Kaggle, ~1 560 fichiers, ~37,5 Mo)
    python data/download.py kaggle --out data/raw/zellige

    # 2) complément facultatif : Wikimedia Commons (licences libres uniquement, CSV auteur/URL/licence)
    python data/download.py wikimedia --out data/raw/wikimedia --max-files 500 --patches-per-image 4

    # 3) secours / tests sans réseau : zelliges procéduraux (synthétiques)
    python data/download.py procedural --out data/raw/procedural --n 400

Chaque commande écrit / complète data/sources.csv : fichier, source, auteur, url, licence.
Les images NE SONT PAS versionnées dans Git (voir .gitignore) : seul ce script l'est.
"""
from __future__ import annotations

import argparse
import csv
import json
import shutil
import sys
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

SOURCES_CSV = ROOT / "data" / "sources.csv"
FIELDS = ["file", "source", "author", "url", "license", "license_url", "note"]
KAGGLE_SLUG = "anassiguedmi/moroccan-zellige"
FREE_LICENSES = ("cc0", "cc by", "cc-by", "public domain", "pd")
UA = "EMSI-patrimoine-inpainting/1.0 (projet etudiant; contact: voir README)"


def append_sources(rows: list[dict]):
    new = not SOURCES_CSV.exists()
    SOURCES_CSV.parent.mkdir(parents=True, exist_ok=True)
    with SOURCES_CSV.open("a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in FIELDS})


# ----------------------------------------------------------------------------- Kaggle
def download_kaggle(out: Path, classe: str = "true", damaged_out: Path | None = None):
    """Nécessite un jeton Kaggle (kaggle.json) ou, sur Kaggle, d'ajouter le jeu au notebook.

    Le jeu est organisé en {train,validation,test}/{true,false} :
      - true  = zelliges intacts  -> données d'entraînement/évaluation (on crée les trous nous-mêmes)
      - false = zelliges abîmés   -> pas de vérité terrain ; copiés à part pour la démo
    On ignore le découpage d'origine et on refait notre propre 70/15/15 (data/splits.json).
    """
    out.mkdir(parents=True, exist_ok=True)
    try:
        import kagglehub
        src = Path(kagglehub.dataset_download(KAGGLE_SLUG))
    except Exception as e:  # repli : chemin standard d'un notebook Kaggle avec le jeu attaché
        cand = list(Path("/kaggle/input").glob("*zellige*"))
        if not cand:
            raise SystemExit(f"Échec du téléchargement Kaggle ({e}). Configurez kaggle.json "
                             f"ou ajoutez le jeu '{KAGGLE_SLUG}' au notebook.")
        src = cand[0]
    from src.data import IMG_EXT
    all_files = [p for p in src.rglob("*") if p.suffix.lower() in IMG_EXT]
    files = [p for p in all_files if classe in p.relative_to(src).parts] if classe else all_files
    damaged = [p for p in all_files if "false" in p.relative_to(src).parts]
    print(f"{len(all_files)} images au total, {len(files)} retenues (classe '{classe}'), {len(damaged)} abîmées")
    if damaged_out is not None and damaged:
        damaged_out.mkdir(parents=True, exist_ok=True)
        for p in damaged:
            shutil.copy2(p, damaged_out / "__".join(p.relative_to(src).parts))
    rows = []
    for p in files:
        rel = p.relative_to(src)
        dst = out / "__".join(rel.parts)  # aplatit les sous-dossiers sans collision de noms
        shutil.copy2(p, dst)
        rows.append({"file": str(dst.relative_to(ROOT)), "source": "kaggle",
                     "author": "Anass Iguedmi (Kaggle)",
                     "url": f"https://www.kaggle.com/datasets/{KAGGLE_SLUG}",
                     "license": _kaggle_license(),
                     "note": f"original: {rel}"})
    append_sources(rows)
    print(f"{len(files)} images copiées dans {out}")


def _kaggle_license() -> str:
    try:
        from kaggle.api.kaggle_api_extended import KaggleApi
        api = KaggleApi()
        api.authenticate()
        tmp = Path("/tmp/kmeta")
        tmp.mkdir(exist_ok=True)
        api.dataset_metadata(KAGGLE_SLUG, path=str(tmp))
        meta = json.loads((tmp / "dataset-metadata.json").read_text())
        meta = json.loads(meta) if isinstance(meta, str) else meta
        return ";".join(l.get("name", "") for l in meta.get("licenses", [])) or "VOIR PAGE KAGGLE"
    except Exception:
        return "A VERIFIER SUR LA PAGE KAGGLE"


# ----------------------------------------------------------------------------- Wikimedia
API = "https://commons.wikimedia.org/w/api.php"


def _api(params: dict) -> dict:
    params = {**params, "format": "json"}
    req = urllib.request.Request(API + "?" + urllib.parse.urlencode(params), headers={"User-Agent": UA})
    with urllib.request.urlopen(req, timeout=30) as r:
        return json.loads(r.read())


def _category_files(cat: str, depth: int, seen: set) -> list[str]:
    if cat in seen:
        return []
    seen.add(cat)
    titles, cont = [], {}
    while True:
        d = _api({"action": "query", "list": "categorymembers", "cmtitle": f"Category:{cat}",
                  "cmtype": "file|subcat", "cmlimit": 500, **cont})
        for m in d.get("query", {}).get("categorymembers", []):
            if m["ns"] == 6:
                titles.append(m["title"])
            elif m["ns"] == 14 and depth > 0:
                titles += _category_files(m["title"].split(":", 1)[1], depth - 1, seen)
        if "continue" not in d:
            return titles
        cont = d["continue"]


def download_wikimedia(out: Path, categories: list[str], max_files: int, thumb: int,
                       patches_per_image: int, patch_size: int, depth: int):
    import cv2
    import numpy as np

    out.mkdir(parents=True, exist_ok=True)
    titles, seen = [], set()
    for c in categories:
        try:
            titles += _category_files(c, depth, seen)
        except Exception as e:
            print("catégorie ignorée", c, e)
    titles = list(dict.fromkeys(titles))[: max_files * 2]
    rows, kept, rng = [], 0, np.random.default_rng(0)
    for i in range(0, len(titles), 40):
        if kept >= max_files:
            break
        d = _api({"action": "query", "titles": "|".join(titles[i:i + 40]), "prop": "imageinfo",
                  "iiprop": "url|extmetadata|mime", "iiurlwidth": thumb})
        for page in d.get("query", {}).get("pages", {}).values():
            info = (page.get("imageinfo") or [{}])[0]
            meta = info.get("extmetadata", {})
            lic = meta.get("LicenseShortName", {}).get("value", "")
            if not lic.lower().startswith(FREE_LICENSES) or info.get("mime") not in ("image/jpeg", "image/png"):
                continue
            url = info.get("thumburl") or info.get("url")
            try:
                req = urllib.request.Request(url, headers={"User-Agent": UA})
                buf = np.frombuffer(urllib.request.urlopen(req, timeout=30).read(), np.uint8)
                img = cv2.imdecode(buf, cv2.IMREAD_COLOR)
            except Exception:
                continue
            if img is None or min(img.shape[:2]) < patch_size:
                continue
            author = urllib.parse.unquote(
                __import__("re").sub("<[^>]+>", "", meta.get("Artist", {}).get("value", ""))).strip()
            stem = f"wm_{kept:04d}"
            h, w = img.shape[:2]
            for k in range(patches_per_image):  # extraction de plusieurs patches par image source
                t, l = int(rng.integers(0, h - patch_size + 1)), int(rng.integers(0, w - patch_size + 1))
                f = out / f"{stem}_p{k}.png"
                cv2.imwrite(str(f), img[t:t + patch_size, l:l + patch_size])
                rows.append({"file": str(f.relative_to(ROOT)), "source": "wikimedia_commons", "author": author,
                             "url": info.get("descriptionurl", ""), "license": lic,
                             "license_url": meta.get("LicenseUrl", {}).get("value", ""),
                             "note": f"patch {k} de {page['title']}"})
            kept += 1
            time.sleep(0.2)  # politesse envers l'API
    append_sources(rows)
    print(f"{kept} images sources -> {len(rows)} patches dans {out}")


# ----------------------------------------------------------------------------- Procédural
def make_procedural(out: Path, n: int, size: int):
    from src.procedural import generate_folder
    paths = generate_folder(out, n, size)
    append_sources([{"file": str(p.relative_to(ROOT)), "source": "procedural", "author": "équipe (code)",
                     "url": "src/procedural.py", "license": "MIT (code du projet)",
                     "note": "SYNTHÉTIQUE - pour tests du pipeline"} for p in paths])
    print(f"{n} images procédurales dans {out}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("kaggle"); k.add_argument("--out", default="data/raw/zellige")
    k.add_argument("--classe", default="true", help="sous-dossier à garder ('true' = intacts ; '' = tout)")
    k.add_argument("--abimes", default="data/raw/zellige_abimes", help="où copier les images 'false' (abîmées)")
    w = sub.add_parser("wikimedia")
    w.add_argument("--out", default="data/raw/wikimedia")
    w.add_argument("--categories", nargs="+", default=["Zellij", "Zellige in Morocco", "Zellij in Fez"])
    w.add_argument("--max-files", type=int, default=500)
    w.add_argument("--thumb", type=int, default=1024)
    w.add_argument("--patches-per-image", type=int, default=4)
    w.add_argument("--patch-size", type=int, default=256)
    w.add_argument("--depth", type=int, default=1)
    p = sub.add_parser("procedural")
    p.add_argument("--out", default="data/raw/procedural"); p.add_argument("--n", type=int, default=400)
    p.add_argument("--size", type=int, default=128)
    a = ap.parse_args()
    out = ROOT / a.out if not Path(a.out).is_absolute() else Path(a.out)
    if a.cmd == "kaggle":
        ab = ROOT / a.abimes if a.abimes else None
        download_kaggle(out, a.classe, ab)
    elif a.cmd == "wikimedia":
        download_wikimedia(out, a.categories, a.max_files, a.thumb, a.patches_per_image, a.patch_size, a.depth)
    else:
        make_procedural(out, a.n, a.size)
