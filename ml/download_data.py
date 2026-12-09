"""Download the real datasets into data/.

Run from the project root:   python -m ml.download_data

1. Strabismus eye photos (Kaggle "ananthamoorthya/strabismus"): 509 two-eye
   photographs in five classes (normal, esotropia, exotropia, hypertropia,
   hypotropia) -> data/strabismus/<CLASS>/. Public, no Kaggle account needed.
2. Amblyopia gaze coordinates (Zenodo record 17046553, CC-BY 4.0): binocular
   gaze recordings of five children with diagnosed amblyopia plus their
   clinical data -> data/amblyopia_gaze/. The archive is a .rar, so this step
   needs WinRAR/UnRAR or 7-Zip and is skipped with a message if neither exists.
"""
import os
import shutil
import subprocess
import tempfile
import urllib.request

from .strabismus import DATA_DIR, STRAB_CLASSES, STRAB_DIR

GAZE_DIR = os.path.join(DATA_DIR, "amblyopia_gaze")
KAGGLE_ID = "ananthamoorthya/strabismus"
ZENODO_URL = ("https://zenodo.org/api/records/17046553/files/"
              "Eye-tracking%20records%20of%20patients%20with%20visual%20disorders.rar/content")
_UNRAR = [r"C:\Program Files\WinRAR\UnRAR.exe", "unrar", r"C:\Program Files\7-Zip\7z.exe", "7z"]


def download_strabismus():
    import kagglehub
    src = os.path.join(kagglehub.dataset_download(KAGGLE_ID), "STRABISMUS")
    for name in STRAB_CLASSES:
        dst = os.path.join(STRAB_DIR, name.upper())
        os.makedirs(dst, exist_ok=True)
        for f in os.listdir(os.path.join(src, name.upper())):
            shutil.copy2(os.path.join(src, name.upper(), f), os.path.join(dst, f))
        print(f"  {name:12s} {len(os.listdir(dst))} images")


def download_amblyopia_gaze():
    tool = next((t for t in _UNRAR if shutil.which(t) or os.path.exists(t)), None)
    if tool is None:
        print("  skipped: install WinRAR or 7-Zip to unpack the Zenodo .rar archive")
        return
    with tempfile.TemporaryDirectory() as tmp:
        rar = os.path.join(tmp, "zenodo.rar")
        urllib.request.urlretrieve(ZENODO_URL, rar)
        subprocess.run([tool, "x", "-y", rar, tmp + os.sep], check=True, stdout=subprocess.DEVNULL)
        os.makedirs(GAZE_DIR, exist_ok=True)
        # keep the amblyopia recordings and clinical sheet; the 280 MB of Tobii
        # files in the archive are a tracker-comparison study on other people
        for root, _, files in os.walk(tmp):
            for f in files:
                if f.endswith("_Socks.csv") or f in ("clinical_data_A.xlsx", "eye_tracking_data_description.txt"):
                    shutil.copy2(os.path.join(root, f), os.path.join(GAZE_DIR, f))
    print(f"  {len(os.listdir(GAZE_DIR))} files")


if __name__ == "__main__":
    print("Strabismus eye photos ->", STRAB_DIR)
    download_strabismus()
    print("Amblyopia gaze coordinates ->", GAZE_DIR)
    download_amblyopia_gaze()
