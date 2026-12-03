"""Download cresci-2017 / cresci-2015 and extract only the three sources we use.

Output: data/raw/<dataset>/<source>/{users,tweets}.csv. Skips everything already on disk.
The archives are nested: cresci-2017.zip > <source>.csv.zip > <source>.csv/users.csv,
cresci-2015.tar.gz > E13.csv.zip > users.csv. Files are written to fixed names only
(never to archive-supplied paths), so a hostile archive cannot write elsewhere.
"""
import io
import shutil
import ssl
import tarfile
import urllib.request
import zipfile

import certifi  # python.org builds on macOS ship no CA bundle, so urllib needs one explicitly

import config

WANTED = ("users.csv", "tweets.csv")


def have(source):
    return all((config.SOURCES[source]["raw"] / f).exists() for f in WANTED)


def download(url, dest):
    if dest.exists():
        print(f"archive exists, skipping download: {dest.name}")
        return
    print(f"downloading {url}")
    tmp = dest.with_suffix(dest.suffix + ".part")
    ctx = ssl.create_default_context(cafile=certifi.where())
    with urllib.request.urlopen(url, context=ctx) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    tmp.rename(dest)


def extract_inner_zip(zip_bytes, source):
    out = config.SOURCES[source]["raw"]
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as z:
        for member in z.namelist():
            name = member.rsplit("/", 1)[-1]
            if name in WANTED and not member.startswith("__MACOSX") and not member.startswith("._"):
                (out / name).write_bytes(z.read(member))
    assert have(source), f"{source}: users.csv/tweets.csv not found in archive"


def main():
    config.RAW.mkdir(parents=True, exist_ok=True)
    todo_2017 = [s for s in ("genuine_accounts", "social_spambots_1") if not have(s)]
    if todo_2017:
        download(config.URL_2017, config.ARCHIVE_2017)
        with zipfile.ZipFile(config.ARCHIVE_2017) as z:
            for s in todo_2017:
                extract_inner_zip(z.read(f"datasets_full.csv/{s}.csv.zip"), s)
    if not have("E13"):
        download(config.URL_2015, config.ARCHIVE_2015)
        with tarfile.open(config.ARCHIVE_2015) as t:
            extract_inner_zip(t.extractfile("E13.csv.zip").read(), "E13")
    for s in config.SOURCES:
        print(f"ok: {s}: {[str(config.SOURCES[s]['raw'] / f) for f in WANTED]}")


if __name__ == "__main__":
    main()
