"""Tạo data/raw/yelpzip/yelpzip_sub.csv trực tiếp từ Yelp_Dataset.zip (không sửa file zip).
Cài:  pip install pandas numpy scipy openpyxl
Chạy: python scripts/make_sub_from_zip.py [đường_dẫn_zip] [đường_dẫn_csv_đích]
Zip cần chứa (ở thư mục nào cũng được, kể cả trong zip con):
  yelpzip.csv, Yelp Metadata.xlsx, Yelp dataset.xlsx"""
import shutil, sys, tempfile, zipfile
from pathlib import Path, PurePosixPath
import numpy as np, pandas as pd
from scipy import sparse

sys.stdout.reconfigure(encoding="utf-8", errors="replace")
NAMES = ["yelpzip.csv", "Yelp Metadata.xlsx", "Yelp dataset.xlsx"]
TARGET = 67395

def extract(zpath, out, found):
    with zipfile.ZipFile(zpath) as z:
        for info in z.infolist():
            name = PurePosixPath(info.filename).name
            want = next((n for n in NAMES if n.lower() == name.lower()), None)
            nested = name.lower().endswith(".zip")
            if info.is_dir() or name.startswith("._") or not (want or nested) or want in found:
                continue
            dest = out / (want or f"nested_{len(list(out.iterdir()))}.zip")
            with z.open(info) as src, open(dest, "wb") as dst:
                shutil.copyfileobj(src, dst)
            if want:
                found[want] = dest
            else:
                extract(dest, out, found)

def lower(df):
    return df.rename(columns=lambda c: str(c).strip().lower())

def key(date, rating, text):
    d = pd.to_datetime(date, format="mixed").dt.strftime("%Y-%m-%d")
    r = rating.astype(float).astype(int).astype(str)
    t = text.fillna("").str.lower().str.replace(r"[^a-z0-9]+", "", regex=True)
    return d + "|" + r + "|" + t

ROOT = Path(__file__).resolve().parents[1]
ZIP_PATH = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "data" / "raw" / "yelpzip" / "Yelp_Dataset.zip"
OUT_PATH = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "data" / "raw" / "yelpzip" / "yelpzip_sub.csv"

with tempfile.TemporaryDirectory() as tmp:
    found = {}
    print("1/4 Giải nén...", flush=True)
    extract(ZIP_PATH, Path(tmp), found)
    missing = [n for n in NAMES if n not in found]
    if missing:
        sys.exit(f"Trong zip thiếu: {missing}")
    print("2/4 Đọc dữ liệu (Excel mất vài phút)...", flush=True)
    m = lower(pd.read_excel(found["Yelp Metadata.xlsx"], dtype=str))
    t = lower(pd.read_excel(found["Yelp dataset.xlsx"], dtype=str))
    full = lower(pd.read_csv(found["yelpzip.csv"], dtype=str))

assert (m.review_id.values == t.review_id.values).all(), "hai file Excel không khớp dòng"
print("3/4 Lọc phần dính YelpNYC...", flush=True)
dup = key(full.date, full.rating, full.text).isin(set(key(m.review_date, m.rating, t.review_text)))
users, prods = set(full[dup].user_id), set(full[dup].prod_id)
pool = full[~full.user_id.isin(users) & ~full.prod_id.isin(prods)]
print(f"    Zip gốc {len(full):,} | trùng NYC {dup.sum():,} | sau khi bỏ user và nhà hàng {len(pool):,}")
assert len(pool) >= TARGET, "không đủ review để cắt"

print("4/4 Cắt bộ nhỏ...", flush=True)
u = pd.factorize(pool.user_id)[0]
p, ids = pd.factorize(pool.prod_id)
M = sparse.csr_matrix((np.ones(len(pool), np.int32), (u, p))); M.data[:] = 1
C = M.tocsc()
size = np.bincount(p)
score = np.zeros(len(ids)); chosen = np.zeros(len(ids), bool); seen = np.zeros(M.shape[0], bool)
total = 0
while total < TARGET:
    j = int(np.argmax(np.where(chosen, -1.0, score + size / (size.max() + 1))))
    chosen[j] = True; total += size[j]
    members = C.indices[C.indptr[j]:C.indptr[j + 1]]
    new = members[~seen[members]]; seen[new] = True
    if len(new):
        score += np.asarray(M[new].sum(axis=0)).ravel()
sub = pool[chosen[p]]
OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
sub.to_csv(OUT_PATH, index=False, encoding="utf-8")
print(f"Xong: {OUT_PATH} | {len(sub):,} review | {sub.user_id.nunique():,} user | "
      f"{sub.prod_id.nunique():,} nhà hàng | bị lọc {(sub.label.str.strip() == '-1').mean():.2%}")
