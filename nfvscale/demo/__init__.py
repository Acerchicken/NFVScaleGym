"""Màn hình demo (lệnh demo): một trang web chạy trên máy mình, cho thấy tải vào, TFT dự báo, instance được thêm bớt
và hàng đợi của từng instance, so HPA với policy dùng dự báo trên cùng một tải.

  live.py      TFT dự báo trực tiếp ở từng bước (không đọc cache), nên thấy được cả phần tải bơm thêm
  session.py   một phiên demo: chạy simulator từng bước cho các policy
  server.py    web server nhỏ ở 127.0.0.1, chỉ dùng thư viện chuẩn của Python
  index.html   trang demo
Đây vẫn là mô phỏng: tải là số liệu CESNET thật, instance là mô hình hàng đợi M/M/1, không có gói tin thật đi qua.
"""
