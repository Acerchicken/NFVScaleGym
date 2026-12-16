"""Mỗi file là một forecaster. Danh sách tên model và file tương ứng nằm ở nfvscale/forecast/registry.py.

Loại "simple" (naive, seasonal, holt_winters): hàm point(Y, H, **params) trả về dự báo điểm F[s, i, k] cho bước
  i + k, làm tại origin i, chỉ dùng dữ liệu tới bước i - 1. Y có dạng (chuỗi, thời gian). Model cần chọn tham số
  trên train set thì có thêm hàm fit(Y, train_end) trả về dict tham số. P10, P90 do simple_common.py suy ra.
Loại "neural" (lstm, tft): build_net(...) tạo mạng, net_class() để nạp checkpoint, forward_quantiles(net, x) trả về
  P10/P50/P90. Phần dataset, train, predict dùng chung ở neural_common.py.
Loại "foundation" (timesfm): hàm predict(df, origins, H, context, log) trả về bảng dự báo.
"""
