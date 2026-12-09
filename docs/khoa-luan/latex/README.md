# Bản LaTeX của bản nháp khóa luận

Thư mục này là bản LaTeX của `ban-nhap-khoa-luan.docx`, cùng nội dung và cùng số hình, số bảng, số công thức.
Định dạng lấy từ template [uet-graduation-latex](https://github.com/leduyquang753/uet-graduation-latex)
của Lê Duy Quang (giấy phép MIT, xem `LICENSE.txt`). Ba tệp của template được giữ nguyên, không sửa:
`uetgraduation.cls`, `sizes.clo`, `UET logo.pdf`.

## Cấu trúc thư mục

| Tệp / thư mục | Nội dung |
|---|---|
| `main.tex` | tệp chính: thông tin bìa (tên, ngành, giáo viên hướng dẫn, năm), thứ tự các phần |
| `noi-dung/trang-dau.tex` | Tóm tắt, Abstract, Lời cam đoan |
| `noi-dung/ky-hieu.tex` | Bảng ký hiệu và chữ viết tắt |
| `noi-dung/mo-dau.tex` | Mở đầu |
| `noi-dung/chuong1.tex` … `chuong4.tex` | bốn chương |
| `noi-dung/ket-luan.tex` | Kết luận |
| `noi-dung/phu-luc.tex` | Phụ lục A, B, C |
| `noi-dung/tai-lieu-tham-khao.tex` | Tài liệu tham khảo (32 tài liệu, đã sắp theo họ tác giả) |
| `figures/` | các hình |

Chỗ tô vàng là chỗ còn phải điền (họ tên, ngành, giáo viên hướng dẫn, năm bảo vệ) hoặc phần "đang thực hiện".
Trong mã nguồn, chúng nằm trong lệnh `\hl{...}`. Khi điền xong, xóa `\hl{` và dấu `}` tương ứng.
Ví dụ trong `main.tex`: `\studentname{\hl{<Họ và tên sinh viên>}}` sửa thành `\studentname{Nguyễn Văn A}`.

## Cách biên dịch ra PDF

Template bắt buộc dùng **LuaLaTeX** (không dùng pdfLaTeX hay XeLaTeX), và cần phông Times New Roman có sẵn trên Windows.

1. Cài một bản TeX nếu máy chưa có: [MiKTeX](https://miktex.org/download) (nhẹ, tự tải gói thiếu khi chạy lần đầu)
   hoặc [TeX Live](https://tug.org/texlive/) (đầy đủ, khoảng 7 GB).
2. Mở PowerShell, chuyển vào thư mục này:

   ```powershell
   cd D:\Git_repo\NFVScaleGym\docs\khoa-luan\latex
   ```

   Lệnh `cd` đổi thư mục làm việc để các lệnh sau tìm thấy `main.tex` và các tệp của template.
3. Chạy LuaLaTeX **hai lần**:

   ```powershell
   lualatex main.tex
   lualatex main.tex
   ```

   - Lần 1 dàn trang và ghi tên mục, số trang, số trích dẫn vào các tệp phụ `main.aux`, `main.toc`, `main.lof`, `main.lot`.
   - Lần 2 đọc lại các tệp phụ đó để in Mục lục, Danh sách hình, Danh sách bảng và số [n] của trích dẫn cho đúng.
     Nếu chỉ chạy một lần, Mục lục sẽ trống và trích dẫn hiện `[?]`.
   - Kết quả là `main.pdf` nằm ngay trong thư mục này. Các tệp `.aux .log .toc .lof .lot .out` là tệp tạm,
     có thể xóa (đã có `.gitignore` để git bỏ qua chúng).
   - Lần đầu chạy trên MiKTeX có thể hiện cửa sổ hỏi cài gói (`mathfont`, `lua-ul`, `luacolor`...): chọn Install.
4. Nếu dùng VS Code với extension LaTeX Workshop, chọn recipe "lualatex" (hoặc "latexmk (lualatex)") rồi bấm Build.

Overleaf cũng chạy được (Menu → Compiler → LuaLaTeX), nhưng Overleaf không có phông Times New Roman nên sẽ báo lỗi
phông; nên biên dịch trên máy Windows.

## Khác biệt so với bản Word

- Lề dưới: template đặt 2 cm cộng 1 cm cho số trang (quy định ghi 3 cm), các lề khác giống quy định.
- Mở đầu và Kết luận không đánh số chương. Template chỉ có `\chapter` (luôn đánh số), nên `main.tex` thêm hai lệnh
  `\unnumberedchapter` và `\unnumberedsection` cùng cỡ chữ với template. Số trang 1 bắt đầu từ Mở đầu, như bản Word.
- Bảng trong phụ lục đánh số `Bảng A.1`, `Bảng B.1`... theo template (bản Word ghi `Bảng PL.x`).
- Trích dẫn nhiều tài liệu in dạng `[3, 12]` thay vì `[3], [12]`.

## Nguồn sinh tự động

Các tệp trong `noi-dung/` được sinh bằng `make_latex.py` (nằm cùng các script dựng bản Word trong
`/mnt/project-files/reports/khoa-luan/src/`). Từ nay nếu Dương chỉ sửa bản LaTeX thì cứ sửa trực tiếp các tệp `.tex`.
