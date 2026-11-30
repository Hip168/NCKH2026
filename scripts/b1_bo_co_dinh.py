"""B1 — Bộ dữ liệu cố định ("đóng khung"): chọn một lần, lưu lại, mọi thí nghiệm dùng đúng bộ này (góp ý 16/11).

Cách chọn (viết trước, không đổi theo kết quả):
- Giữ TOÀN BỘ ca rửa tiền (ngày 0–9, 4.522 ca).
- Bốc ca bình thường cho đủ --co bản ghi, PHÂN TẦNG theo (client theo nước × ngày): mỗi tầng giữ đúng tỷ lệ của nó
  trong dữ liệu gốc (chia theo phần dư lớn nhất để tổng khớp đúng --co). Bốc một lần với seed cố định.
- Không tạo cách chia mới: vai trò fit / val / test lấy từ B0 (data/splits/ibm_hi_small_chia.parquet), nên có 2 cách dùng:
    A "test thật":  học trên (bộ cố định ∩ phần fit của B0); val/test là toàn bộ phần val/test của B0 (tỷ lệ thật 0,089%)
    B "trong bộ":   cả fit, val, test đều chỉ lấy trong bộ cố định (tỷ lệ rửa tiền cao hơn gốc)
  Bảng phân bố in ra cho cả hai cách để chọn.

    python scripts/b1_bo_co_dinh.py --co 1000000          # tạo bộ (từ chối ghi đè nếu đã có)
    python scripts/b1_bo_co_dinh.py --co 1000000 --kiem-tra
Ra  data/splits/ibm_bo_co_dinh_n<co>.parquet   TX_ID (sắp tăng dần)
    data/splits/ibm_bo_co_dinh_n<co>.json      cách chọn + mã băm
    results/b1_bo_co_dinh_n<co>/               bảng phân bố: theo_nuoc, theo_ngay, theo_loai, theo_fold, tom_tat.md
"""

from __future__ import annotations

import argparse
import hashlib
import json

import _bootstrap  # noqa: F401

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from fraudfl.config import DATA_PROCESSED, DATA_SPLITS, IBM_MAX_DAY, RESULTS
from fraudfl.data.quoc_gia import client_theo_nuoc
from fraudfl.khung import SEEDS, gan_fold, vai_tro

SEED_BOC = 2026


def ma_bam(tx: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(np.sort(tx).astype(np.int64)).tobytes()).hexdigest()


def doc(stem: str) -> pd.DataFrame:
    file = DATA_PROCESSED / f"{stem}_features_bank.parquet"
    pf = [c for c in pq.read_schema(file).names if c.startswith("PF_")]
    f = pd.read_parquet(file, columns=["TX_ID", "FROM_BANK", "TX_TIME_DAYS", "LABEL", *pf])
    f = f[f["TX_TIME_DAYS"] <= IBM_MAX_DAY].reset_index(drop=True)
    nuoc = pd.read_csv(DATA_SPLITS / "ibm_ngan_hang_quoc_gia.csv", dtype=str).set_index("BANK")["NUOC"]
    nc = nuoc.reindex(f["FROM_BANK"].astype(str)).reset_index(drop=True)
    if nc.isna().any():
        raise SystemExit("Có giao dịch không tra được nước — chạy lại b0_chia_co_dinh.py --kiem-tra")
    f["CLIENT"] = nc.map(client_theo_nuoc(nc).set_index("NUOC")["CLIENT"]).to_numpy()
    f["NGAY"] = np.floor(f["TX_TIME_DAYS"]).astype(int)
    f["LOAI"] = pd.Series(np.array(pf)[f[pf].to_numpy().argmax(1)]).str.replace("PF_", "", regex=False).to_numpy()
    return f.drop(columns=pf)


def chon(f: pd.DataFrame, co: int, seed: int = SEED_BOC) -> np.ndarray:
    """TX_ID của bộ cố định: mọi ca dương + ca âm phân tầng theo (CLIENT, NGAY), tổng đúng `co`."""
    duong = f.loc[f["LABEL"] == 1, "TX_ID"].to_numpy()
    am = f[f["LABEL"] == 0]
    can = co - len(duong)
    if can <= 0 or can > len(am):
        raise SystemExit(f"--co {co} không hợp lệ (có {len(duong):,} ca dương, {len(am):,} ca âm)")
    tang = am.groupby(["CLIENT", "NGAY"]).size()
    ky_vong = tang / tang.sum() * can
    so = np.floor(ky_vong).astype(int)
    thieu = can - int(so.sum())
    so.loc[(ky_vong - so).sort_values(ascending=False, kind="stable").index[:thieu]] += 1   # phần dư lớn nhất
    rng = np.random.default_rng(seed)
    lay = []
    for (c, d), g in am.groupby(["CLIENT", "NGAY"], sort=True):
        k = int(so.loc[(c, d)])
        if k:
            lay.append(rng.choice(g["TX_ID"].to_numpy(), size=k, replace=False))
    tx = np.sort(np.concatenate([duong, *lay]).astype(np.int64))
    assert len(tx) == co and len(np.unique(tx)) == co
    return tx


def bang_phan_bo(f: pd.DataFrame, m: np.ndarray, theo: str) -> pd.DataFrame:
    def dem(d):
        g = d.groupby(theo)["LABEL"].agg(gd="size", ca="sum")
        g["pct_gd"] = 100 * g["gd"] / g["gd"].sum()
        g["ty_le_pct"] = 100 * g["ca"] / g["gd"]
        return g
    goc, bo = dem(f), dem(f[m])
    out = goc.join(bo, lsuffix="_goc", rsuffix="_bo", how="left").fillna(0)
    out["lech_pct_gd"] = out["pct_gd_bo"] - out["pct_gd_goc"]
    return out.sort_values("gd_goc", ascending=False).reset_index()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stem", default="HI-Small")
    ap.add_argument("--co", type=int, required=True, help="tổng số bản ghi của bộ cố định")
    ap.add_argument("--kiem-tra", action="store_true")
    ap.add_argument("--ghi-de", action="store_true")
    args = ap.parse_args()
    p_bo = DATA_SPLITS / f"ibm_bo_co_dinh_n{args.co}.parquet"
    p_tt = p_bo.with_suffix(".json")

    f = doc(args.stem)
    if args.kiem_tra:
        tt = json.loads(p_tt.read_text())
        tx = pd.read_parquet(p_bo)["TX_ID"].to_numpy()
        dung_file = ma_bam(tx) == tt["ma_bam"]
        dung_lai = ma_bam(chon(f, args.co, tt["seed_boc"])) == tt["ma_bam"]
        print(f"{p_bo.name}: {'KHỚP' if dung_file else 'KHÁC — file bị đổi!'}")
        print(f"chọn lại từ dữ liệu gốc: {'KHỚP' if dung_lai else 'KHÁC — dữ liệu/đặc trưng khác bản đã chốt!'} "
              f"({len(tx):,} bản ghi, {int(f.loc[f.TX_ID.isin(tx), 'LABEL'].sum()):,} ca)")
        raise SystemExit(0 if dung_file and dung_lai else 1)
    if p_bo.exists() and not args.ghi_de:
        raise SystemExit(f"{p_bo} đã có — bộ cố định không được đổi. Muốn kiểm tra: --kiem-tra")

    tx = chon(f, args.co)
    pd.DataFrame({"TX_ID": tx}).to_parquet(p_bo, index=False, compression="zstd", compression_level=19)
    m = f["TX_ID"].isin(tx).to_numpy()
    out = RESULTS / f"b1_bo_co_dinh_n{args.co}"
    out.mkdir(parents=True, exist_ok=True)
    bang = {t: bang_phan_bo(f, m, c) for t, c in (("theo_nuoc", "CLIENT"), ("theo_ngay", "NGAY"), ("theo_loai", "LOAI"))}
    for t, b in bang.items():
        b.to_csv(out / f"{t}.csv", index=False, float_format="%.4f")

    # vai trò theo B0 cho 2 cách dùng, seed 42 fold 0..4
    rows = []
    for s in SEEDS[:1]:
        fold = gan_fold(f["TX_ID"].to_numpy(), s)
        for k in range(5):
            vt = vai_tro(fold, k)
            for cach, mm in (("A_test_that", {"fit": vt["fit"] & m, "val": vt["val"], "test": vt["test"]}),
                             ("B_trong_bo", {r: vt[r] & m for r in ("fit", "val", "test")})):
                for r, x in mm.items():
                    n, ca = int(x.sum()), int(f["LABEL"].to_numpy()[x].sum())
                    rows.append({"cach": cach, "seed": s, "fold": k, "vai_tro": r, "so_ban_ghi": n, "so_ca": ca,
                                 "ty_le_pct": 100 * ca / n})
    vf = pd.DataFrame(rows)
    vf.to_csv(out / "theo_fold.csv", index=False, float_format="%.4f")

    y = f["LABEL"].to_numpy()
    tt = {"co": args.co, "seed_boc": SEED_BOC, "so_ca": int(y[m].sum()), "ty_le_pct": round(100 * y[m].mean(), 4),
          "cach_chon": "giữ mọi ca dương; ca âm phân tầng theo (client theo nước × ngày), phần dư lớn nhất",
          "nguon": f"{args.stem}_features_bank.parquet, ngày 0–{IBM_MAX_DAY}", "ma_bam": ma_bam(tx)}
    p_tt.write_text(json.dumps(tt, ensure_ascii=False, indent=1), encoding="utf-8")

    f0 = vf[(vf.fold == 0)].pivot_table(index=["cach", "vai_tro"], values=["so_ban_ghi", "so_ca", "ty_le_pct"], aggfunc="first")
    lech = {t: float(b["lech_pct_gd"].abs().max()) for t, b in bang.items()}
    md = [f"# Bộ dữ liệu cố định {args.co:,} bản ghi".replace(",", "."), "",
          f"- {args.co:_} bản ghi, **{tt['so_ca']:_} ca rửa tiền ({tt['ty_le_pct']:.3f}%)**, gốc 0,089%".replace(".", ",").replace("_", "."),
          f"- Lệch tỷ trọng giao dịch lớn nhất so với gốc: theo nước {lech['theo_nuoc']:.3f} điểm %, theo ngày {lech['theo_ngay']:.3f}, "
          f"theo loại thanh toán {lech['theo_loai']:.2f} (loại không dùng để phân tầng).",
          f"- Mã băm: `{tt['ma_bam'][:16]}…`", "", "## Fold 0 (seed 42) theo 2 cách dùng", "",
          "| Cách | Vai trò | Bản ghi | Ca | Tỷ lệ % |", "|---|---|---|---|---|"]
    for (c, r), v in f0.reindex([(c, r) for c in ("A_test_that", "B_trong_bo") for r in ("fit", "val", "test")]).iterrows():
        md.append(f"| {c} | {r} | {int(v.so_ban_ghi):,} | {int(v.so_ca):,} | {v.ty_le_pct:.3f} |".replace(",", "."))
    (out / "tom_tat.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))
    print(f"\nĐã ghi {p_bo.name} ({p_bo.stat().st_size / 2**20:.1f} MB), {p_tt.name}, {out}")


if __name__ == "__main__":
    main()
