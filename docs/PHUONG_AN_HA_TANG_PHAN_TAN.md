# Phương án: mỗi máy là một nước, nối về một server trung tâm (yêu cầu 7, họp 16/11)

> Bản phương án để nhóm và anh Hùng duyệt. **Chưa code.** Duyệt xong mới làm.

## 1. Anh Hùng yêu cầu gì

Không để một máy chạy hết. Mỗi laptop đóng vai một nước (hoặc một cụm nước). Các máy nối với nhau qua VPN và gửi
mô hình về **một máy trung tâm**. Anh cũng nói rõ: **số chính thức** cần hạ tầng ổn định, nên chạy phân tán trước
hết là để chứng minh hệ thống chạy được. Số trong bài lấy từ bản chạy ổn định.

## 2. Đã có gì

- Flower 1.42: `fl_app/` (ServerApp/ClientApp), `src/fraudfl/fl/` (task, partition), `infra/` (Docker, cấu hình).
- Đã chạy qua Docker trên **một máy**, 3–5 "ngân hàng" giả, dữ liệu synthetic. PR-AUC qua Flower khớp vòng lặp mô
  phỏng (0,7188 so với 0,7168). Xem `docs/ha_tang.md`.
- Dữ liệu IBM theo nước: `client_theo_nuoc` (27 client), chia B0 cố định, bộ cố định 1 triệu / 500 nghìn
  (`scripts/b1_bo_co_dinh.py`).

**Còn thiếu:** chạy trên nhiều máy thật, client theo nước trên dữ liệu IBM, kênh truyền có mã hóa.

## 3. Thiết kế đề xuất

```
  Laptop A (server)          Laptop B            Laptop C            Laptop D
  SuperLink + ServerApp      SuperNode           SuperNode           SuperNode
  (không giữ dữ liệu)        USA                 cụm châu Âu         cụm còn lại
        ▲                      │                   │                   │
        └────────── Tailscale (VPN, IP 100.x, có mã hóa) ──────────────┘
```

| Phần | Chọn | Lý do |
|---|---|---|
| VPN | **Tailscale** (gói miễn phí, tối đa 3 người dùng / 100 thiết bị) | Cài 1 lệnh trên Mac/Windows, không cần mở cổng router, đã mã hóa WireGuard. Phương án dự phòng: ZeroTier |
| Khung FL | Flower 1.42 có sẵn | Đã có code và đã đối chiếu số |
| Server | SuperLink trên một máy (máy khỏe nhất, hoặc 1 VM) | Cổng 9092 (SuperNode nối vào), 9093 (gửi lệnh `flwr run`) |
| Client | Mỗi laptop chạy `flower-supernode`, trỏ `--superlink <IP Tailscale>:9092` | Mỗi máy chỉ có file dữ liệu của nước mình |
| Dữ liệu | Script cắt bộ cố định thành từng file `data/nuoc/<client>/` | Máy nào chỉ nhận file của máy đó |
| DP | DP-SGD mức bản ghi, chạy trong client | Đã có trong `src/fraudfl/fl/task.py` |

### Chia 27 client cho 3–4 máy

Mỗi máy chạy **nhiều SuperNode**, mỗi SuperNode là một nước, nên vẫn giữ đủ 27 client như mô phỏng. Ví dụ với
4 máy, chia sao cho số giao dịch mỗi máy gần bằng nhau. USA chiếm 45%, nên máy giữ USA ít nước hơn. Bảng chia cụ thể
sẽ sinh tự động từ `results/b2_client/client.csv`.

## 3b. Cụ thể cho nhóm 5 người, mỗi người 1 máy

### Vai trò từng máy

| Máy | Chạy gì | Nước (chia theo số giao dịch, tính từ `results/b2_client/client.csv`) | % giao dịch | Ca |
|---|---|---|---|---|
| **A, host** (máy ổn định nhất, cắm sạc, mạng tốt) | **SuperLink** (server) + 1 SuperNode | USA | 45,3% | 2.090 |
| B | 6 SuperNode | Germany, Israel, Spain, Brazil, Austria, Ireland | 13,7% | 611 |
| C | 6 SuperNode | China, Japan, Canada, Mexico, Belgium, Greece | 13,5% | 590 |
| D | 7 SuperNode | Switzerland, France, Australia, Russia, Netherlands, Portugal, Slovakia | 13,7% | 529 |
| E | 7 SuperNode | India, UK, Italy, Crypto, Saudi Arabia, Finland, _khac | 13,8% | 702 |

- USA chiếm 45% nên **đứng riêng một máy**. Đây là máy học lâu nhất mỗi vòng, nên chọn máy khoẻ nhất. Server chỉ
  cộng trung bình mô hình (vài chục KB), rất nhẹ, nên đặt chung với USA trên máy A được.
- Vẫn đủ **27 client** như mô phỏng, nên số so sánh được với bảng kết quả.
- **Host:** máy A mở cổng SuperLink (`--host 0.0.0.0 --port 9091`, như `infra/docker-compose.yml`). Các máy khác nối
  tới `<IP Tailscale của A>:9091`. Không cần IP công khai, không cần mở cổng router.
- **Người ra lệnh chạy** (`flwr run`) có thể là bất kỳ máy nào trong mạng Tailscale. Mặc định là máy A.
- **Dự phòng host:** nếu máy A hay tắt hoặc ngủ, dùng một VM miễn phí luôn bật (ví dụ Oracle Cloud Free) làm server.
  USA khi đó vẫn chạy ở máy A.

### Mạng

- **Tailscale gói Personal miễn phí**: giới hạn theo số **người dùng** (tháng 4/2026 nâng lên 6 người), thiết bị
  không giới hạn. Nhóm 5 người vừa đủ. Cách gọn hơn là một tài khoản nhóm, đăng nhập trên cả 5 máy.
  Cần kiểm tra lại tại tailscale.com/pricing trước khi dùng.
- Kiểm tra: từ mỗi máy `ping <IP 100.x của A>` và `nc -z <IP A> 9091`.
- Máy Windows: cài Python + Flower trong **WSL2** (Ubuntu) cho giống Mac. Tailscale cài ở Windows là WSL2 dùng chung được.

### Lệnh (dạng, sẽ chốt khi làm H2)

```bash
# Máy A — server
flower-superlink --insecure --host 0.0.0.0 --port 9091 --database state.db
# Mỗi nước trên mỗi máy — một SuperNode, cổng riêng
flower-supernode --insecure --superlink <IP_A>:9091 --port 19100 --node-config 'partition="Germany"'
# Người ra lệnh
flwr run fl_app nhom --run-config 'min-nodes=27 num-rounds=30 epsilon=8.0'
```

Script `infra/chay_fl_tren_may.sh` đã làm đúng việc này trên một máy (127.0.0.1). Bản nhiều máy chỉ đổi địa chỉ và
chia danh sách nước theo máy. Bước H6 bỏ `--insecure`, dùng TLS: SuperLink nhận `--ssl-ca-certfile/--ssl-certfile/
--ssl-keyfile`, SuperNode nhận `--root-certificates` (theo tài liệu TLS của Flower).

### Buổi chạy chung (khoảng 2 tiếng, hẹn giờ cả nhóm)

1. Trước buổi: mỗi người cài xong Tailscale + môi trường Python, nhận file dữ liệu các nước của mình. Chạy
   `--kiem-tra` mã băm trên máy mình.
2. 15 phút: A bật server, từng máy bật SuperNode, A xem đủ 27 node.
3. Chạy thử 2 vòng FedAvg, rồi chạy đủ 30 vòng FedAvg và FL + DP ε = 8.
4. Ghi: thời gian mỗi vòng, dung lượng gửi nhận, máy nào rớt. Rồi so PR-AUC với bản mô phỏng cùng seed.
5. Không để laptop ngủ: Mac dùng `caffeinate -i`, Windows chỉnh Power → Never sleep khi cắm sạc.

## 4. Các bước làm (đề xuất)

| Bước | Việc | Kiểm tra xong |
|---|---|---|
| H1 | Cài Tailscale trên 2 máy, ping IP 100.x | ping được |
| H2 | Server + 1 client ở máy khác, dữ liệu synthetic có sẵn | Chạy hết 3 vòng |
| H3 | Script cắt bộ cố định IBM thành file theo nước (+ chuẩn hóa riêng mỗi nước) | Tổng số dòng các file = bộ cố định |
| H4 | Client Flower đọc đặc trưng IBM 22 cột thay cho 16 cột synthetic | Test so số với `09_ibm_fl_dp.py` mô phỏng, cùng seed |
| H5 | 3–4 máy thật, mỗi máy vài nước, chạy FedAvg rồi DP | Ghi thời gian mỗi vòng, dung lượng gửi, máy rớt mạng thì sao |
| H6 | Bật TLS của Flower (bỏ `--insecure`) | Chạy lại H5 có TLS |

H1–H2 làm được trong 1 buổi khi có 2 máy. H3–H4 làm trên một máy trước. H5 cần cả nhóm hẹn giờ.

## 5. Rủi ro

- **Máy Windows** của 2 bạn: Flower và Tailscale đều chạy được, nhưng nên dùng WSL2 hoặc Docker Desktop để giống máy Mac.
- **Máy rớt mạng giữa vòng:** cấu hình Flower chờ tối thiểu `min-nodes` client. Nếu thiếu, vòng đó bỏ qua.
  Cần ghi lại để không làm sai cách tính ε. ε hiện tính theo giả định mọi client có mặt mọi vòng, tức là cận trên.
- **Kết quả khác mô phỏng:** thứ tự ngẫu nhiên khác nhau giữa các máy. Vì vậy số chính thức vẫn lấy từ mô phỏng,
  bản phân tán dùng để chứng minh chạy được và đo chi phí truyền.
- **Tài khoản Tailscale:** dùng một tài khoản nhóm, không dùng tài khoản cá nhân.

## 6. Cần anh Hùng / nhóm chốt

1. Số máy tham gia, và máy nào làm server?
2. Dùng Tailscale được không, hay trường có sẵn VPN?
3. Số chính thức lấy từ mô phỏng, còn bản phân tán để chứng minh hệ thống. Cách này được không?
