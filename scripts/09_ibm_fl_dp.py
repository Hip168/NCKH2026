"""FL + DP mức client trên IBM HI-Small với nhiều ngân hàng (D19). Mô hình MLP dạng bảng ("cách B").

Thiết lập:
- Dữ liệu: đặc trưng chế độ `bank` (06_ibm_features.py --view bank), ngày 0–9 (D18).
- Client: các ngân hàng có >= --min-cases ca rửa tiền trong ngày 0–9 (mặc định 20 → 27 ngân hàng) + 1 client gộp
  mọi ngân hàng còn lại ("_nho"). Lưu ý: danh sách client chọn theo số ca trên toàn bộ ngày 0–9 (chỉ để chọn bên tham
  gia, không dùng cho huấn luyện).
- Chia: 5 fold phân tầng theo (client × nhãn), seed 42. Trong phần train của fold: 20% làm VALIDATION ĐẦY ĐỦ, 80% còn
  lại lấy mẫu r = --rate ca bình thường trong từng client (D17). TEST giữ đầy đủ.
- Chuẩn hóa z-score riêng từng client trên phần fit (D8).
- Các cách huấn luyện:
    central   gộp chung mọi client (cận trên)
    local     mỗi client tự học (cận dưới)
    fedavg    FedAvg không DP (trung bình theo số mẫu)
    dp        FedAvg + DP mức client: client chỉ cắt Δ về C, server cộng nhiễu một lần (trung bình đều, std = zC/K);
              ε tính bằng RDP, mọi client tham gia mọi vòng (sample_rate = 1, steps = số vòng)
- Chỉ số trên test đầy đủ: PR-AUC, Recall@1%, VDR@1% tổng; và PR-AUC trung bình theo client (chỉ client có ca xấu
  trong test).

Chạy:  python scripts/09_ibm_fl_dp.py [--folds 0] [--eps 8 4 2 1] [--rounds 30] [--min-cases 20]
Ra:    results/ibm_fl_dp[_<tag>]/per_fold.csv, per_client.csv, history.csv, log.txt (+ lưu trữ)
"""

import argparse
import copy
import math
import time

import _bootstrap  # noqa: F401

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score
from sklearn.model_selection import StratifiedKFold, train_test_split

from fraudfl.config import DATA_PROCESSED, DATA_SPLITS, IBM_MAX_DAY, RESULTS, SEED
from fraudfl.data.ibm_features import feature_columns
from fraudfl.data.quoc_gia import TEN_GOP, client_theo_nuoc
from fraudfl.data.sampling import SMALL_GROUP, subsample_negatives
from fraudfl.eval.metrics import evaluate
from fraudfl.models import TabMLP
from fraudfl.khung import SEEDS as B0_SEEDS, gan_fold, vai_tro
from fraudfl.privacy import CLIP, DELTA, add_server_noise, dpsgd_steps, noise_multiplier, privatize_update
from fraudfl.runlog import archive_run
from fraudfl.train import GraphData, fedavg, predict, train_full_batch

LR, LOCAL_EPOCHS, MAX_EPOCHS, PATIENCE = 5e-3, 3, 300, 30


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stem", default="HI-Small")
    ap.add_argument("--folds", type=int, nargs="+", default=[0])
    ap.add_argument("--eps", type=float, nargs="+", default=[8.0, 4.0, 2.0, 1.0])
    ap.add_argument("--settings", nargs="+", default=["central", "local", "fedavg", "dp"])
    ap.add_argument("--rounds", type=int, default=30)
    ap.add_argument("--rate", type=float, default=0.02)
    ap.add_argument("--min-cases", type=int, default=20)
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--tag", default="")
    ap.add_argument("--batch-size", type=int, default=None, help="mini-batch cho MLP (mặc định full-batch như bản đầu)")
    ap.add_argument("--pos-weight", type=float, default=None, help="trọng số lớp rửa tiền (mặc định = neg/pos)")
    ap.add_argument("--local-epochs", type=int, default=LOCAL_EPOCHS)
    ap.add_argument("--lr", type=float, default=LR)
    ap.add_argument("--min-tx", type=int, default=None,
                    help="D20: client = ngân hàng có >= min_tx giao dịch (ngày 0–9); ngân hàng nhỏ hơn BỎ khỏi FL")
    ap.add_argument("--max-clients", type=int, default=None, help="chỉ lấy K ngân hàng lớn nhất (quét K)")
    ap.add_argument("--clients-per-round", type=int, default=None, help="m ngân hàng chọn ngẫu nhiên mỗi vòng")
    ap.add_argument("--clip", type=float, default=CLIP, help="ngưỡng cắt C cho DP mức client (mặc định 1)")
    ap.add_argument("--log-norms", action="store_true", help="ghi độ lớn cập nhật của từng client (FedAvg) → update_norms.csv")
    ap.add_argument("--prox-mu", type=float, default=0.0, help="FedProx μ (0 = tắt)")
    ap.add_argument("--server-lr", type=float, default=1.0, help="learning rate ở server (FedAvgM)")
    ap.add_argument("--server-momentum", type=float, default=0.0, help="momentum ở server β (0 = tắt)")
    ap.add_argument("--bounded-cap-q", type=float, default=None,
                    help="trọng số bị chặn (McMahan 2018): mức chặn ŵ = phân vị q của n_fit; w_k = min(n_k/ŵ, 1). "
                         "Áp cho setting fedavg_chan và dp")
    ap.add_argument("--chia", choices=["cu", "b0"], default="cu",
                    help="cu = tự chia như trước 11/11; b0 = chia cố định của khung (D25), dùng cho mọi số chính thức mới")
    ap.add_argument("--client", choices=["ngan_hang", "nuoc"], default="ngan_hang",
                    help="đơn vị client: ngân hàng gửi (như cũ) hoặc nước của ngân hàng gửi (data/splits/ibm_ngan_hang_quoc_gia.csv)")
    ap.add_argument("--gop-nuoc-nho", type=int, default=10_000,
                    help="--client nuoc: nước có ít giao dịch hơn mức này gộp thành một client '_khac'")
    # DP mức bản ghi (DP-SGD trong từng client, setting dp_banghi; fedavg_sgd = cùng cách học nhưng không cắt, không nhiễu)
    ap.add_argument("--dp-lr", type=float, default=0.5, help="DP-SGD: lr SGD (D13: SGD momentum, không dùng Adam)")
    ap.add_argument("--dp-momentum", type=float, default=0.9)
    ap.add_argument("--dp-clip", type=float, default=1.0, help="DP-SGD: ngưỡng cắt gradient từng giao dịch")
    ap.add_argument("--dp-cat-khi-khong-nhieu", action="store_true",
                    help="fedavg_sgd vẫn cắt gradient (không nhiễu) để tách ảnh hưởng của cắt và của nhiễu")
    ap.add_argument("--dp-batch", type=int, default=1024, help="DP-SGD: cỡ lô kỳ vọng (lấy mẫu Poisson q = lô / n_fit)")
    ap.add_argument("--dp-local-epochs", type=float, default=1.0, help="DP-SGD: số epoch mỗi vòng")
    ap.add_argument("--dp-pos-weight", type=float, default=10.0, help="DP-SGD: hằng số công khai (D13)")
    ap.add_argument("--ca-nhan", action="store_true",
                    help="cá nhân hóa sau FL: mỗi client tinh chỉnh mô hình chung trên dữ liệu của mình (+tc) và trộn điểm "
                         "với mô hình tự học (+tron, cần setting local). Chỉ dùng dữ liệu của chính client, mô hình cá nhân "
                         "không gửi đi nên không tốn thêm ε cho mô hình chung")
    ap.add_argument("--tc-lr", type=float, default=1e-3, help="lr Adam khi tinh chỉnh")
    ap.add_argument("--tc-epochs", type=int, default=30, help="số epoch tinh chỉnh tối đa (dừng sớm theo val của client)")
    ap.add_argument("--dac-trung", choices=["bang", "do_thi", "ket_hop"], default="bang",
                    help="bang = 22 cột hiện có; do_thi = 26 cột đồ thị theo thời gian dùng được trong FL theo nước "
                         "(14 phía gửi + 12 phía nhận phạm vi nước, scripts/b4_tinh_do_thi.py); ket_hop = cả hai (48 cột)")
    ap.add_argument("--bo-co-dinh", type=int, default=None,
                    help="dùng bộ dữ liệu cố định N bản ghi (scripts/b1_bo_co_dinh.py), cách A: học trên (bộ ∩ fit của B0), "
                         "val/test là toàn bộ val/test của B0 (tỷ lệ thật). Cần --chia b0; nên đặt --rate 1")
    args = ap.parse_args()
    if args.bo_co_dinh and args.chia != "b0":
        raise SystemExit("--bo-co-dinh cần --chia b0")
    if args.chia == "b0" and args.seed not in B0_SEEDS:
        raise SystemExit(f"--chia b0 chỉ có seed {B0_SEEDS}")
    out = RESULTS / ("ibm_fl_dp" + (f"_{args.tag}" if args.tag else ""))
    out.mkdir(parents=True, exist_ok=True)
    (out / "log.txt").write_text("", encoding="utf-8")

    def log(msg):
        print(msg, flush=True)
        with open(out / "log.txt", "a", encoding="utf-8") as f:
            f.write(msg + "\n")

    f = pd.read_parquet(DATA_PROCESSED / f"{args.stem}_features_bank.parquet")
    f = f[f["TX_TIME_DAYS"] <= IBM_MAX_DAY].reset_index(drop=True)
    fc = feature_columns(f)
    if args.dac_trung != "bang":
        from fraudfl.data.dac_trung_do_thi import GRAPH_FEATURES_FL, GRAPH_FEATURES_RCV
        g = pd.read_parquet(DATA_PROCESSED / f"{args.stem}_graph_country.parquet").set_index("TX_ID").reindex(f["TX_ID"])
        if g.isna().any().any():
            raise SystemExit("Đặc trưng đồ thị thiếu dòng — chạy lại scripts/b4_tinh_do_thi.py")
        gc_ = GRAPH_FEATURES_FL + GRAPH_FEATURES_RCV
        for c in gc_:
            f[c] = g[c].to_numpy(np.float32)
        fc = gc_ if args.dac_trung == "do_thi" else list(fc) + gc_
    X = f[fc].to_numpy(np.float32)
    trong_bo = None
    if args.bo_co_dinh:
        import json
        p_bo = DATA_SPLITS / f"ibm_bo_co_dinh_n{args.bo_co_dinh}.parquet"
        trong_bo = f["TX_ID"].isin(pd.read_parquet(p_bo)["TX_ID"]).to_numpy()
        tt = json.loads(p_bo.with_suffix(".json").read_text())
        assert int(trong_bo.sum()) == tt["co"], "bộ cố định không khớp dữ liệu"
    y = f["LABEL"].to_numpy().astype(np.int64)
    amt, day = f["AMOUNT_USD"].to_numpy(), f["TX_TIME_DAYS"].to_numpy()

    if args.client == "nuoc":        # client = nước của ngân hàng gửi; giữ mọi giao dịch, nước nhỏ gộp '_khac'
        nuoc = pd.read_csv(DATA_SPLITS / "ibm_ngan_hang_quoc_gia.csv", dtype=str).set_index("BANK")["NUOC"]
        nc = nuoc.reindex(f["FROM_BANK"].astype(str)).reset_index(drop=True)
        bang = client_theo_nuoc(nc, args.gop_nuoc_nho)          # cùng bảng với scripts/b2_client_theo_nuoc.py
        client_name = nc.map(bang.set_index("NUOC")["CLIENT"]).to_numpy()
        names = list(bang.drop_duplicates("CLIENT").sort_values("MA_CLIENT")["CLIENT"])
        nho = set(bang.loc[bang["CLIENT"] == TEN_GOP, "NUOC"])
        desc = f"nước ({len(nho)} nước < {args.gop_nuoc_nho:,} giao dịch gộp '_khac')"
    elif args.min_tx is None:          # cách cũ (D19): NH >= min_cases ca + 1 client gộp
        cases = f.groupby("FROM_BANK")["LABEL"].sum()
        big = sorted(cases[cases >= args.min_cases].index, key=lambda b: -cases[b])
        client_name = np.where(f["FROM_BANK"].isin(big), f["FROM_BANK"], SMALL_GROUP)
        names = big + [SMALL_GROUP]
        desc = f"{len(big)} ngân hàng >= {args.min_cases} ca + '{SMALL_GROUP}'"
    else:                            # D20: mỗi client là một ngân hàng thật; ngân hàng nhỏ bị bỏ
        size = f.groupby("FROM_BANK").size().sort_values(ascending=False, kind="stable")
        names = list(size[size >= args.min_tx].index[: args.max_clients])
        f = f[f["FROM_BANK"].isin(names)].reset_index(drop=True)
        X, y = f[fc].to_numpy(np.float32), f["LABEL"].to_numpy().astype(np.int64)
        amt, day = f["AMOUNT_USD"].to_numpy(), f["TX_TIME_DAYS"].to_numpy()
        client_name = f["FROM_BANK"].to_numpy()
        desc = f"ngân hàng >= {args.min_tx} giao dịch" + (f", {args.max_clients} lớn nhất" if args.max_clients else "")
    cid = pd.Series(range(len(names)), index=names)[client_name].to_numpy()
    K = len(names)
    m_round = min(args.clients_per_round or K, K)
    log(f"{args.stem} ngày 0–{IBM_MAX_DAY}: {len(f):,} gd, {y.sum():,} ca; {len(fc)} đặc trưng ({args.dac_trung}); bộ cố định {args.bo_co_dinh or 'không'}; "
        f"K = {K} client ({desc}); {m_round} client/vòng; r = {args.rate}; "
        f"{args.rounds} vòng × {args.local_epochs} epoch; lr {args.lr}; batch {args.batch_size}; pos_weight {args.pos_weight}; "
        f"ε {args.eps}; seed {args.seed}; FedProx μ {args.prox_mu}; server lr {args.server_lr}, momentum {args.server_momentum}; C {args.clip}")
    cc = np.bincount(cid, weights=y, minlength=K)
    log(f"Ca rửa tiền: {int(y.sum()):,} trên {K} client; client không có ca nào: {(cc == 0).sum()}; "
        f"nhiều nhất {int(cc.max())}; trung vị {np.median(cc):.0f}")

    rows, per_client_rows, history = [], [], []
    skf = StratifiedKFold(5, shuffle=True, random_state=args.seed)
    # Phân tầng theo (client × nhãn) chỉ với client có >= 10 ca; client ít ca hơn phân tầng chung theo nhãn
    # (StratifiedKFold / train_test_split cần đủ thành viên mỗi lớp)
    cc_all = np.bincount(cid, weights=y, minlength=K)
    strat = np.where(cc_all[cid] >= 10, cid * 2 + y, -(y + 1))
    if args.chia == "b0":             # vai trò từng dòng lấy từ file chia đã chốt (D25)
        fold_b0 = gan_fold(f["TX_ID"].to_numpy(), args.seed)
        chia = []
        for k in range(5):
            m = vai_tro(fold_b0, k)
            fit_m = m["fit"] & trong_bo if trong_bo is not None else m["fit"]
            chia.append((np.flatnonzero(fit_m), np.flatnonzero(m["val"]), np.flatnonzero(m["test"])))
    else:
        chia = []
        for k, (tr_all, te) in enumerate(skf.split(X, strat)):
            fit_all, val = train_test_split(tr_all, test_size=0.2, stratify=strat[tr_all], random_state=args.seed + k)
            chia.append((fit_all, val, te))
    for k, (fit_all, val, te) in enumerate(chia):
        if k not in args.folds:
            continue
        s = subsample_negatives(fit_all, y[fit_all], cid[fit_all], args.rate, args.seed + k)
        fit = s["TX_ID"].to_numpy()
        log(f"\n=== Fold {k}: fit (lấy mẫu) {len(fit):,} | val {len(val):,} | test {len(te):,} ===")

        # chuẩn hóa riêng từng client trên phần fit
        Xs = np.empty_like(X)
        used = np.concatenate([fit, val, te])
        for i in range(K):
            m_fit = fit[cid[fit] == i]
            mu, sd = X[m_fit].mean(0), X[m_fit].std(0)
            rows_i = used[cid[used] == i]
            Xs[rows_i] = (X[rows_i] - mu) / np.where(sd > 0, sd, 1.0)

        def client_data(i):
            nodes = np.concatenate([fit[cid[fit] == i], val[cid[val] == i], te[cid[te] == i]])
            nf, nv = (cid[fit] == i).sum(), (cid[val] == i).sum()
            mask = lambda a, b: torch.from_numpy(np.r_[np.zeros(a, bool), np.ones(b - a, bool), np.zeros(len(nodes) - b, bool)])
            return GraphData(torch.from_numpy(Xs[nodes]), None, torch.from_numpy(y[nodes].astype(np.float32)),
                             mask(0, nf), mask(nf, nf + nv), mask(nf + nv, len(nodes)), nodes)
        clients = [client_data(i) for i in range(K)]
        bw = denom = None
        if args.bounded_cap_q is not None:   # trọng số bị chặn theo kích cỡ phần fit của từng ngân hàng
            n_fit = np.array([c.n_fit for c in clients], dtype=float)
            cap = float(np.quantile(n_fit, args.bounded_cap_q))
            bw = list(np.minimum(n_fit / cap, 1.0))
            denom = (m_round / K) * float(np.sum(bw))
            log(f"  Trọng số bị chặn: ŵ = phân vị {args.bounded_cap_q} của n_fit = {cap:.0f}; W = Σw = {np.sum(bw):.1f}/{K}; "
                f"mẫu số q·W = {denom:.1f} (trung bình đều: {m_round}); {int(np.sum(np.array(bw) >= 1))} ngân hàng có w = 1")

        def report(setting, score, extra=None):
            r = evaluate(y[te], score[te], amt[te], day[te])
            pc = []
            for i, n in enumerate(names):
                t = te[cid[te] == i]
                if y[t].sum() > 0:
                    ap_i = float(average_precision_score(y[t], score[t]))
                    pc.append(ap_i)
                    per_client_rows.append({"fold": k, "setting": setting, "client": n, "n_test": len(t),
                                            "ca_xau_test": int(y[t].sum()), "pr_auc": ap_i})
            row = {"fold": k, "setting": setting, "pr_auc": r["pr_auc"], "macro_pr_auc": float(np.mean(pc)),
                   "recall@1%": r["recall@1%"], "vdr@1%": r["vdr@1%"], **(extra or {})}
            rows.append(row)
            log(f"  {setting:14s} PR-AUC {row['pr_auc']:.4f} | TB theo client {row['macro_pr_auc']:.4f} | "
                f"Recall@1% {row['recall@1%']:.4f} | VDR@1% {row['vdr@1%']:.4f}"
                + (f" | z={extra['z']:.2f}, nhiễu/tham số={extra['noise_std']:.4f}" if extra and "z" in extra else ""))
            pd.DataFrame(rows).to_csv(out / "per_fold.csv", index=False, float_format="%.5f")
            pd.DataFrame(per_client_rows).to_csv(out / "per_client.csv", index=False, float_format="%.5f")

        def full_score(model, datas):
            sc = np.full(len(y), np.nan)
            for d in datas:
                sc[d.node_ids] = predict(model, d)
            return sc

        sc_local = None                     # điểm của mô hình tự học (cho +tron)
        if "central" in args.settings:
            t0 = time.time()
            nodes = np.concatenate([d.node_ids for d in clients])
            cat = lambda a: torch.cat([getattr(d, a) for d in clients])
            d_all = GraphData(cat("x"), None, cat("y"), cat("fit"), cat("val"), cat("test"), nodes)
            torch.manual_seed(args.seed)
            m = train_full_batch(TabMLP(len(fc)), d_all, args.lr, MAX_EPOCHS, PATIENCE, batch_size=args.batch_size,
                                 pos_weight=args.pos_weight)
            report("central", full_score(m, [d_all]), {"seconds": round(time.time() - t0)})

        if "local" in args.settings:
            t0 = time.time()
            sc = np.full(len(y), np.nan)
            for d in clients:
                torch.manual_seed(args.seed)
                m = train_full_batch(TabMLP(len(fc)), d, args.lr, MAX_EPOCHS, PATIENCE, batch_size=args.batch_size,
                                     pos_weight=args.pos_weight)
                sc[d.node_ids] = predict(m, d)
            sc_local = sc
            report("local", sc, {"seconds": round(time.time() - t0)})

        def ca_nhan(ten, m_chung):
            """Cá nhân hóa một mô hình chung: +tc = tinh chỉnh trên dữ liệu client, giữ nếu val tốt hơn;
            +tron = trộn α·điểm(+tc) + (1−α)·điểm(local), α chọn trên val của client trong {0, .25, .5, .75, 1}."""
            if not args.ca_nhan:
                return
            t0 = time.time()
            sc_tc = np.full(len(y), np.nan)
            n_doi = 0
            for d in clients:
                p0 = predict(m_chung, d)
                sc_tc[d.node_ids] = p0
                yv = d.y[d.val].numpy()
                if yv.sum() == 0 or d.n_fit == 0:          # không có ca ở val → không có căn cứ tinh chỉnh, giữ mô hình chung
                    continue
                torch.manual_seed(args.seed)
                mi = train_full_batch(copy.deepcopy(m_chung), d, args.tc_lr, args.tc_epochs, 10, eval_every=2,
                                      batch_size=args.batch_size, pos_weight=args.pos_weight)
                p1 = predict(mi, d)
                vm = d.val.numpy()
                if average_precision_score(yv, p1[vm]) > average_precision_score(yv, p0[vm]):
                    sc_tc[d.node_ids] = p1
                    n_doi += 1
            report(f"{ten} +tc", sc_tc, {"seconds": round(time.time() - t0), "so_client_doi": n_doi})
            if sc_local is None:
                return
            sc_tr = np.full(len(y), np.nan)
            alphas = []
            for d in clients:
                g, l = sc_tc[d.node_ids], sc_local[d.node_ids]
                yv, vm = d.y[d.val].numpy(), d.val.numpy()
                a_tot = 1.0
                if yv.sum() > 0:
                    a_tot = max((0.0, 0.25, 0.5, 0.75, 1.0),
                                key=lambda a: (average_precision_score(yv, (a * g + (1 - a) * l)[vm]), a))
                alphas.append(a_tot)
                sc_tr[d.node_ids] = a_tot * g + (1 - a_tot) * l
            report(f"{ten} +tron", sc_tr, {"alpha_tb": float(np.mean(alphas))})

        norms = []
        if "fedavg" in args.settings:
            t0 = time.time()
            torch.manual_seed(args.seed)
            m, hist = fedavg(TabMLP(len(fc)), clients, args.lr, args.rounds, args.local_epochs,
                             batch_size=args.batch_size, pos_weight=args.pos_weight, prox_mu=args.prox_mu,
                             server_lr=args.server_lr, server_momentum=args.server_momentum, clients_per_round=m_round,
                             sample_gen=torch.Generator().manual_seed(args.seed + 1000 + k),
                             update_norms=norms if args.log_norms else None)
            history += [{"fold": k, "setting": "fedavg", **h} for h in hist]
            if args.log_norms:
                nr = pd.DataFrame(norms)
                nr.to_csv(out / "update_norms.csv", index=False, float_format="%.5f")
                q = nr["norm"].quantile([0.1, 0.25, 0.5, 0.75, 0.9]).round(3).tolist()
                log(f"  Độ lớn cập nhật (FedAvg, mọi vòng × client): p10/p25/p50/p75/p90 = {q}; "
                    f"vòng 1 trung vị {nr[nr['round'] == 1]['norm'].median():.3f}, vòng cuối {nr[nr['round'] == nr['round'].max()]['norm'].median():.3f}")
            report("fedavg", full_score(m, clients), {"seconds": round(time.time() - t0)})
            ca_nhan("fedavg", m)

        if "fedavg_deu" in args.settings:   # FedAvg trung bình ĐỀU (như DP) nhưng không cắt, không nhiễu — để tách nguyên nhân
            t0 = time.time()
            torch.manual_seed(args.seed)
            m, hist = fedavg(TabMLP(len(fc)), clients, args.lr, args.rounds, args.local_epochs,
                             batch_size=args.batch_size, pos_weight=args.pos_weight, prox_mu=args.prox_mu,
                             server_lr=args.server_lr, server_momentum=args.server_momentum, clients_per_round=m_round,
                             sample_gen=torch.Generator().manual_seed(args.seed + 1000 + k), uniform_weights=True)
            history += [{"fold": k, "setting": "fedavg_deu", **h} for h in hist]
            report("fedavg_deu", full_score(m, clients), {"seconds": round(time.time() - t0)})

        if "fedavg_chan" in args.settings:   # trọng số bị chặn, không cắt, không nhiễu
            if bw is None:
                raise SystemExit("fedavg_chan cần --bounded-cap-q")
            t0 = time.time()
            torch.manual_seed(args.seed)
            m, hist = fedavg(TabMLP(len(fc)), clients, args.lr, args.rounds, args.local_epochs,
                             batch_size=args.batch_size, pos_weight=args.pos_weight, prox_mu=args.prox_mu,
                             server_lr=args.server_lr, server_momentum=args.server_momentum, clients_per_round=m_round,
                             sample_gen=torch.Generator().manual_seed(args.seed + 1000 + k),
                             client_weights=bw, fixed_denom=denom)
            history += [{"fold": k, "setting": "fedavg_chan", **h} for h in hist]
            report("fedavg_chan", full_score(m, clients), {"seconds": round(time.time() - t0)})

        if "dp" in args.settings:
            for eps in args.eps:
                t0 = time.time()
                gen = torch.Generator().manual_seed(args.seed + k)
                # m client/vòng chọn ngẫu nhiên trong K → lấy mẫu con q = m/K; trung bình đều trên m → std = zC/m
                q = m_round / K
                z = noise_multiplier(eps, sample_rate=q, steps=args.rounds)
                std = z * args.clip / (denom if bw is not None else m_round)   # độ nhạy C/mẫu số
                torch.manual_seed(args.seed)
                m, hist = fedavg(TabMLP(len(fc)), clients, args.lr, args.rounds, args.local_epochs,
                                 batch_size=args.batch_size, pos_weight=args.pos_weight, prox_mu=args.prox_mu,
                             server_lr=args.server_lr, server_momentum=args.server_momentum,
                                 privatize=lambda loc, glo: privatize_update(loc, glo, args.clip, 0.0, gen),
                                 server_privatize=lambda avg, glo: add_server_noise(avg, glo, std, gen),
                                 uniform_weights=True, clients_per_round=m_round,
                                 sample_gen=torch.Generator().manual_seed(args.seed + 1000 + k),
                                 client_weights=bw, fixed_denom=denom)
                history += [{"fold": k, "setting": f"dp_eps{eps:g}", **h} for h in hist]
                report(f"dp ε={eps:g}", full_score(m, clients),
                       {"epsilon": eps, "z": z, "q": q, "noise_std": std, "seconds": round(time.time() - t0)})
                ca_nhan(f"dp ε={eps:g}", m)
        if "fedavg_sgd" in args.settings or "dp_banghi" in args.settings:
            # DP mức bản ghi (Abadi et al., 2016): mỗi client học bằng DP-SGD trên dữ liệu của mình; bảo vệ TỪNG giao dịch.
            # Không cần trung bình đều (độ nhạy theo giao dịch, không theo client) → FedAvg theo số mẫu.
            # ε của mỗi client tính riêng theo q = lô / n_fit và tổng số bước, coi như client tham gia MỌI vòng (cận trên).
            eps_list = ([float("inf")] if "fedavg_sgd" in args.settings else []) + \
                       (list(args.eps) if "dp_banghi" in args.settings else [])
            for eps in eps_list:
                t0 = time.time()
                gen = torch.Generator().manual_seed(args.seed + k)
                plan = {}
                for i, c in enumerate(clients):
                    q = min(1.0, args.dp_batch / max(c.n_fit, 1))
                    steps = max(1, round(args.dp_local_epochs / q))
                    z = 0.0 if math.isinf(eps) else noise_multiplier(eps, sample_rate=q, steps=steps * args.rounds)
                    plan[id(c)] = (q, steps, z)

                def local_train(model, c):
                    q, steps, z = plan[id(c)]
                    opt = torch.optim.SGD(model.parameters(), lr=args.dp_lr, momentum=args.dp_momentum)
                    dpsgd_steps(model, c.x[c.fit], c.y[c.fit], opt, steps, q,
                                clip=args.dp_clip if (z > 0 or args.dp_cat_khi_khong_nhieu) else float("inf"), z=z, pos_weight=args.dp_pos_weight, gen=gen)

                torch.manual_seed(args.seed)
                m, hist = fedavg(TabMLP(len(fc)), clients, args.dp_lr, args.rounds, 1, local_train=local_train,
                                 clients_per_round=m_round, sample_gen=torch.Generator().manual_seed(args.seed + 1000 + k))
                ten = "fedavg_sgd" if math.isinf(eps) else f"dp_banghi ε={eps:g}"
                history += [{"fold": k, "setting": ten, **h} for h in hist]
                zs = np.array([p[2] for p in plan.values()])
                report(ten, full_score(m, clients), {"epsilon": eps, "z_trung_vi": float(np.median(zs)),
                                                     "z_lon_nhat": float(zs.max()), "seconds": round(time.time() - t0)})
                ca_nhan(ten, m)
        pd.DataFrame(history).to_csv(out / "history.csv", index=False, float_format="%.5f")

    df = pd.DataFrame(rows)
    log("\n=== Trung bình qua các fold ===")
    log(df.groupby("setting", sort=False)[["pr_auc", "macro_pr_auc", "recall@1%", "vdr@1%"]].mean().round(4).to_string())
    log(f"Đã lưu trữ: {archive_run(out, note=f'FL+DP mức client IBM {args.stem}, K={K}, C={args.clip}, chặn q={args.bounded_cap_q}, folds {args.folds}, ε {args.eps}, {args.rounds} vòng')}")


if __name__ == "__main__":
    main()
