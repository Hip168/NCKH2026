"""B4 — Tính đặc trưng đồ thị theo thời gian (code của Huy, nhánh huy: src/fraudfl/data/dac_trung_do_thi.py).

Chỉ dùng giao dịch TRƯỚC thời điểm t. Hai phạm vi:
  global   thấy toàn mạng (14 cột phía gửi FL-safe + 12 cột phía nhận thấy toàn mạng, chỉ dùng cho gộp chung)
  country  mỗi nước chỉ thấy giao dịch có ít nhất một đầu thuộc nước mình (12 cột phía nhận dùng được trong FL theo nước)

    python scripts/b4_tinh_do_thi.py --raw <HI-Small_Trans.csv> [--scope global country]
Ra  data/processed/HI-Small_graph_<scope>.parquet  (TX_ID = thứ tự dòng của file gốc, khớp *_features_bank.parquet)
"""
import argparse
import time
from pathlib import Path

import _bootstrap  # noqa: F401
import pandas as pd

from fraudfl.config import DATA_PROCESSED, DATA_SPLITS
from fraudfl.data.dac_trung_do_thi import build_graph_features
from fraudfl.data.ibm_aml import load_raw

ap = argparse.ArgumentParser()
ap.add_argument("--raw", type=Path, required=True)
ap.add_argument("--stem", default="HI-Small")
ap.add_argument("--scope", nargs="+", default=["global", "country"], choices=["global", "bank", "country"])
args = ap.parse_args()
df = load_raw(args.raw)
b2c = pd.read_csv(DATA_SPLITS / "ibm_ngan_hang_quoc_gia.csv", dtype=str).set_index("BANK")["NUOC"]
for s in args.scope:
    t0 = time.time()
    g = build_graph_features(df, scope=s, bank_to_country=b2c if s == "country" else None)
    p = DATA_PROCESSED / f"{args.stem}_graph_{s}.parquet"
    g.to_parquet(p, index=False)
    print(f"{p.name}: {len(g):,} dòng, {g.shape[1] - 1} cột, {time.time() - t0:.0f}s", flush=True)
