"""B3 (sơ bộ) — LightGBM trên cách chia B0: dạng bảng thuần vs thêm đặc trưng đồ thị; gộp chung vs tự học theo nước.

Trả lời 2 ý góp ý 11/11:
- "phương pháp không cần bước trung gian": cây tăng cường (LightGBM) học thẳng trên dữ liệu đủ, không cần lấy mẫu con,
  không cần chuẩn hóa → so với MLP.
- "học theo đồ thị hay dạng bảng": cùng mô hình, đổi bộ đặc trưng:
    bang      13 cột của riêng giao dịch (số tiền, loại thanh toán, giờ, đổi tiền tệ, …) — không dùng quan hệ tài khoản
    do_thi_1p bang + 9 cột đồ thị 1 bước phía tài khoản GỬI (số giao dịch / tổng tiền vào-ra 1 và 7 ngày) — thứ một
              ngân hàng tự tính được trong FL (view "bank", dùng cho mọi thí nghiệm FL)
    do_thi_2p do_thi_1p + đặc trưng tài khoản NHẬN (view "global") — chỉ có khi gộp chung, ngân hàng gửi không thấy
Chế độ:
    chung     một mô hình trên toàn bộ phần fit (cận trên)
    tu_hoc    mỗi nước (27 client, như 09 --client nuoc) một mô hình riêng trên dữ liệu của mình

Cần: data/processed/HI-Small_features_bank.parquet; với do_thi_2p thêm HI-Small_features_global.parquet
(python scripts/06_ibm_features.py --input <HI-Small_Trans.csv> --view global).

    python scripts/b3_lightgbm.py                                   # 3 seed × 5 fold, mọi bộ đặc trưng, cả 2 chế độ
    python scripts/b3_lightgbm.py --seeds 42 --folds 0 --tag thu    # thử nhanh
Ra  results/b3_lightgbm[_tag]/per_fold.csv, tom_tat.csv
"""

from __future__ import annotations

import argparse
import time

import _bootstrap  # noqa: F401

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from fraudfl.config import DATA_PROCESSED, DATA_SPLITS, IBM_MAX_DAY, RESULTS
from fraudfl.data.ibm_features import feature_columns
from fraudfl.data.quoc_gia import client_theo_nuoc
from fraudfl.eval.metrics import evaluate
from fraudfl.khung import SEEDS, gan_fold, vai_tro

THAM_SO = dict(objective="binary", learning_rate=0.05, num_leaves=63, min_child_samples=50, feature_fraction=0.8,
               bagging_fraction=0.8, bagging_freq=1, lambda_l2=1.0, verbose=-1)
MAX_CAY, DUNG_SOM, CAY_KHI_KHONG_CO_VAL = 3000, 100, 300


def doc(stem: str):
    f = pd.read_parquet(DATA_PROCESSED / f"{stem}_features_bank.parquet")
    f = f[f["TX_TIME_DAYS"] <= IBM_MAX_DAY].reset_index(drop=True)
    fc = feature_columns(f)
    bang = [c for c in fc if not c.startswith(("SND_", "RCV_"))]
    nhom = {"bang": bang, "do_thi_1p": fc}
    g_file = DATA_PROCESSED / f"{stem}_features_global.parquet"
    if g_file.exists():
        g = pd.read_parquet(g_file)
        g = g[g["TX_TIME_DAYS"] <= IBM_MAX_DAY].set_index("TX_ID")
        rcv = [c for c in feature_columns(g.reset_index()) if c.startswith("RCV_")]
        f = f.join(g[rcv], on="TX_ID")
        if f[rcv].isna().any().any():
            raise SystemExit("View global không khớp TX_ID với view bank")
        nhom["do_thi_2p"] = fc + rcv
    nuoc = pd.read_csv(DATA_SPLITS / "ibm_ngan_hang_quoc_gia.csv", dtype=str).set_index("BANK")["NUOC"]
    nc = nuoc.reindex(f["FROM_BANK"].astype(str)).reset_index(drop=True)
    client = nc.map(client_theo_nuoc(nc).set_index("NUOC")["CLIENT"]).to_numpy()
    return f, nhom, client


def hoc(X, y, Xv, yv, seed, threads):
    p = {**THAM_SO, "seed": seed, "num_threads": threads}
    dtr = lgb.Dataset(X, y, free_raw_data=False)
    if yv.sum() == 0:                                   # không có ca trong val → không dừng sớm được
        return lgb.train(p, dtr, CAY_KHI_KHONG_CO_VAL), CAY_KHI_KHONG_CO_VAL
    p["metric"] = "average_precision"
    m = lgb.train(p, dtr, MAX_CAY, valid_sets=[lgb.Dataset(Xv, yv, reference=dtr)],
                  callbacks=[lgb.early_stopping(DUNG_SOM, verbose=False)])
    return m, m.best_iteration


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stem", default="HI-Small")
    ap.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    ap.add_argument("--folds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--dac-trung", nargs="+", default=["bang", "do_thi_1p", "do_thi_2p"])
    ap.add_argument("--che-do", nargs="+", default=["chung", "tu_hoc"])
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--tag", default="")
    args = ap.parse_args()
    out = RESULTS / ("b3_lightgbm" + (f"_{args.tag}" if args.tag else ""))
    out.mkdir(parents=True, exist_ok=True)

    f, nhom, client = doc(args.stem)
    y = f["LABEL"].to_numpy()
    amt, day = f["AMOUNT_USD"].to_numpy(), f["TX_TIME_DAYS"].to_numpy()
    ten_client = sorted(set(client))
    print(f"{len(f):,} giao dịch, {int(y.sum()):,} ca; bộ đặc trưng: " +
          ", ".join(f"{k} ({len(v)} cột)" for k, v in nhom.items()) + f"; {len(ten_client)} client theo nước", flush=True)

    rows = []
    p_file = out / "per_fold.csv"
    if p_file.exists():
        rows = pd.read_csv(p_file).to_dict("records")
    xong = {(r["seed"], r["fold"], r["dac_trung"], r["che_do"]) for r in rows}
    for s in args.seeds:
        fold = gan_fold(f["TX_ID"].to_numpy(), s)
        for k in args.folds:
            vt = vai_tro(fold, k)
            fit, val, te = (np.flatnonzero(vt[r]) for r in ("fit", "val", "test"))
            for dt in args.dac_trung:
                if dt not in nhom:
                    print(f"  bỏ {dt}: thiếu file view global")
                    continue
                X = f[nhom[dt]].to_numpy(np.float32)
                for cd in args.che_do:
                    if (s, k, dt, cd) in xong:
                        continue
                    t0 = time.time()
                    diem = np.empty(len(te))
                    so_cay = []
                    if cd == "chung":
                        m, n = hoc(X[fit], y[fit], X[val], y[val], s, args.threads)
                        diem[:] = m.predict(X[te], num_iteration=n)
                        so_cay.append(n)
                    else:
                        for c in ten_client:
                            mf, mv, mt = fit[client[fit] == c], val[client[val] == c], client[te] == c
                            if y[mf].sum() == 0:                     # client không có ca nào để học
                                diem[mt] = 0.0
                                continue
                            m, n = hoc(X[mf], y[mf], X[mv], y[mv], s, args.threads)
                            diem[mt] = m.predict(X[te[mt]], num_iteration=n)
                            so_cay.append(n)
                    r = evaluate(y[te], diem, amt[te], day[te])
                    yt, ct = y[te], client[te]
                    pc = [average_precision_score(yt[ct == c], diem[ct == c]) for c in ten_client if yt[ct == c].sum() > 0]
                    row = {"seed": s, "fold": k, "dac_trung": dt, "che_do": cd, "so_cot": len(nhom[dt]),
                           "pr_auc": r["pr_auc"], "pr_auc_tb_nuoc": float(np.mean(pc)), "recall@1%": r["recall@1%"],
                           "vdr@1%": r["vdr@1%"], "so_cay_tv": float(np.median(so_cay)), "giay": round(time.time() - t0)}
                    rows.append(row)
                    pd.DataFrame(rows).to_csv(p_file, index=False, float_format="%.5f")
                    print(f"  seed {s} fold {k} {dt:10s} {cd:6s} PR-AUC {r['pr_auc']:.4f} | TB nước {row['pr_auc_tb_nuoc']:.4f} | "
                          f"Recall@1% {r['recall@1%']:.4f} | {row['so_cay_tv']:.0f} cây | {row['giay']}s", flush=True)

    d = pd.DataFrame(rows)
    tt = d.groupby(["dac_trung", "che_do"]).agg(so_lan=("pr_auc", "size"), pr_auc=("pr_auc", "mean"),
                                                pr_auc_sd=("pr_auc", "std"), pr_auc_tb_nuoc=("pr_auc_tb_nuoc", "mean"),
                                                recall_1=("recall@1%", "mean"), giay=("giay", "mean")).reset_index()
    chung = tt[tt["che_do"] == "chung"].set_index("dac_trung")["pr_auc"]
    tt["pct_so_voi_chung"] = 100 * tt["pr_auc"] / tt["dac_trung"].map(chung)
    tt.to_csv(out / "tom_tat.csv", index=False, float_format="%.4f")
    print("\n" + tt.round(4).to_string(index=False))
    print(f"Đã ghi {out}")


if __name__ == "__main__":
    main()
