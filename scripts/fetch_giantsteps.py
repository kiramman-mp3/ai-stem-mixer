"""Descarga el dataset GiantSteps+ EDM Key (Zenodo 1095691) para medir la tonalidad.

600 fragmentos de 2 minutos de Beatport con su tonalidad anotada a mano
(Daniel G. Camhi, revisión de Ángel Faraldo). Licencia CC BY-SA 4.0:
https://doi.org/10.5281/zenodo.1095691. Se guarda en `data/giantsteps/`, que no
entra en git; el audio ocupa unos 856 MB.

    python -m scripts.fetch_giantsteps            # anotaciones y audio
    python -m scripts.fetch_giantsteps --keys-only
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Sequence

from src.config import DATA_DIR

RECORD_URL = "https://zenodo.org/records/1095691/files"
# Nombre -> MD5 publicado en la página del registro.
FILES: dict[str, str] = {
    "keys.zip": "775b7d17e009f5818544cf505b6a96fd",
    "audio.zip": "8ec9ade888d5a88ce435d7fda031929b",
}
DEFAULT_DIR: Path = DATA_DIR / "giantsteps"
# Caracteres que Windows no admite en nombres de archivo (algunos títulos traen '*').
_INVALID = str.maketrans({c: "_" for c in '<>:"|?*'})


def safe_name(filename: str) -> str:
    """Ruta del zip con los caracteres no válidos en Windows cambiados por '_'."""
    return "/".join(part.translate(_INVALID) for part in filename.split("/"))


def md5sum(path: Path) -> str:
    digest = hashlib.md5()  # noqa: S324 - solo para comprobar la descarga
    with path.open("rb") as fh:
        while chunk := fh.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest()


def download(name: str, target: Path) -> None:
    """Descarga `name` a `target` si falta o no coincide su MD5."""
    expected = FILES[name]
    if target.is_file() and md5sum(target) == expected:
        print(f"  = {name} ya descargado")
        return
    url = f"{RECORD_URL}/{name}?download=1"
    tmp = target.with_suffix(target.suffix + ".part")
    print(f"  > descargando {url}")
    request = urllib.request.Request(url, headers={"User-Agent": "ai-stem-mixer-dataset-fetch"})
    with urllib.request.urlopen(request, timeout=60) as resp, tmp.open("wb") as out:
        shutil.copyfileobj(resp, out, length=1 << 20)
    actual = md5sum(tmp)
    if actual != expected:
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"MD5 de {name} no coincide ({actual} != {expected}).")
    tmp.replace(target)


def safe_extract(archive: Path, dest: Path) -> int:
    """Extrae el zip sin dejar que ninguna entrada salga de `dest`; devuelve cuántas."""
    root = dest.resolve()
    count = 0
    with zipfile.ZipFile(archive) as zf:
        # Se validan todas las entradas antes de escribir nada.
        plan = []
        for member in zf.infolist():
            out = (root / safe_name(member.filename)).resolve()
            if root not in out.parents and not (member.is_dir() and out == root):
                raise RuntimeError(f"Entrada fuera de la carpeta: {member.filename}")
            plan.append((member, out))
        for member, out in plan:
            if member.is_dir():
                out.mkdir(parents=True, exist_ok=True)
                continue
            out.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(member) as src, out.open("wb") as dst:
                shutil.copyfileobj(src, dst)
            count += 1
    return count


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dir", type=Path, default=DEFAULT_DIR)
    parser.add_argument("--keys-only", action="store_true", help="Solo las anotaciones")
    args = parser.parse_args(argv)

    args.dir.mkdir(parents=True, exist_ok=True)
    names = ["keys.zip"] if args.keys_only else list(FILES)
    for name in names:
        archive = args.dir / name
        download(name, archive)
        n = safe_extract(archive, args.dir)
        print(f"  + {name}: {n} archivos extraídos en {args.dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
