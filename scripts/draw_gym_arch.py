"""Vẽ lại Hình 3.1 (Kiến trúc tổng quan thuật toán NFVScaleGym) chuẩn trình bày luận văn / slide.

Xuất ảnh độ phân giải cao 3200x1800 px (300 DPI) bằng Pillow với font Segoe UI / Cambria Math,
đổ bóng mềm, đường nối vuông góc 90 độ không giao cắt và cỡ chữ lớn dễ đọc khi in lẫn chiếu slide.
"""
from __future__ import annotations

import math
from pathlib import Path
from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
OUT_PATH = ROOT / "docs" / "khoa-luan" / "latex" / "figures" / "gym_arch.png"
FONT_DIR = Path(r"C:\Windows\Fonts")

W, H = 1480, 594
SCALE = 2          # Xuất 2960 x 1188 px
AA = 2             # Khử răng cưa 2x bổ sung cho nét vẽ & mũi tên (tổng 4x so với tọa độ logic)


def load_font(candidates: list[str], size: int) -> ImageFont.FreeTypeFont:
    for name in candidates:
        p = FONT_DIR / name
        if p.exists():
            return ImageFont.truetype(str(p), size)
    return ImageFont.load_default()


def font_sans(size: float, weight: str = "regular") -> ImageFont.FreeTypeFont:
    px = int(round(size * SCALE))
    if weight == "bold":
        return load_font(["segoeuib.ttf", "arialbd.ttf"], px)
    if weight == "semibold":
        return load_font(["seguisb.ttf", "segoeuib.ttf", "segoeui.ttf"], px)
    return load_font(["segoeui.ttf", "arial.ttf"], px)


def font_math(size: float, bold: bool = False) -> ImageFont.FreeTypeFont:
    px = int(round(size * SCALE))
    if bold:
        return load_font(["cambriaz.ttf", "segoeuiz.ttf", "timesbi.ttf"], px)
    return load_font(["cambriai.ttf", "segoeuii.ttf", "timesi.ttf"], px)


def hex_rgba(h: str, a: int = 255) -> tuple[int, int, int, int]:
    h = h.lstrip("#")
    return (int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16), a)


def s(v: float, mul: int = SCALE) -> float:
    return v * mul


def draw_shadow_rect(base: Image.Image, x: float, y: float, w: float, h: float, r: float,
                     blur: float = 10, dy: float = 4, alpha: int = 24) -> None:
    layer = Image.new("RGBA", base.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.rounded_rectangle(
        [s(x), s(y + dy), s(x + w), s(y + h + dy)],
        radius=s(r),
        fill=(15, 23, 42, alpha),
    )
    layer = layer.filter(ImageFilter.GaussianBlur(radius=s(blur)))
    base.alpha_composite(layer)


def draw_dashed_rounded_rect(draw_aa: ImageDraw.ImageDraw, x: float, y: float, w: float, h: float,
                             r: float, color: str, width: float = 2.5,
                             dash: float = 11, gap: float = 7) -> None:
    """Vẽ khung chữ nhật bo góc nét đứt mịn trên canvas AA."""
    M = SCALE * AA
    # Tạo chuỗi điểm dọc theo chu vi bo góc
    pts: list[tuple[float, float]] = []
    arc_steps = 16

    def add_arc(cx: float, cy: float, rad: float, a0: float, a1: float) -> None:
        for i in range(arc_steps + 1):
            a = a0 + (a1 - a0) * i / arc_steps
            pts.append((cx + rad * math.cos(a), cy + rad * math.sin(a)))

    add_arc(x + w - r, y + r, r, -math.pi / 2, 0)
    add_arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    add_arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    add_arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
    pts.append(pts[0])

    # Cắt thành đoạn dash/gap đều nhau theo độ dài cung
    rgba = hex_rgba(color)
    lw = max(1, int(round(width * M)))
    drawing = True
    remain = dash
    for i in range(len(pts) - 1):
        x0, y0 = pts[i]
        x1, y1 = pts[i + 1]
        seg_len = math.hypot(x1 - x0, y1 - y0)
        if seg_len < 1e-6:
            continue
        pos = 0.0
        while pos < seg_len:
            step = min(remain, seg_len - pos)
            t0 = pos / seg_len
            t1 = (pos + step) / seg_len
            if drawing:
                ax, ay = x0 + (x1 - x0) * t0, y0 + (y1 - y0) * t0
                bx, by = x0 + (x1 - x0) * t1, y0 + (y1 - y0) * t1
                draw_aa.line([(ax * M, ay * M), (bx * M, by * M)], fill=rgba, width=lw)
            pos += step
            remain -= step
            if remain <= 1e-6:
                drawing = not drawing
                remain = dash if drawing else gap


def draw_card(base: Image.Image, x: float, y: float, w: float, h: float, r: float,
              fill_color: str, border_color: str) -> None:
    draw_shadow_rect(base, x, y, w, h, r, blur=9, dy=4, alpha=20)

    card = Image.new("RGBA", base.size, (0, 0, 0, 0))
    cd = ImageDraw.Draw(card)
    cd.rounded_rectangle(
        [s(x), s(y), s(x + w), s(y + h)],
        radius=s(r),
        fill=hex_rgba(fill_color),
        outline=hex_rgba(border_color),
        width=int(round(2.0 * SCALE)),
    )
    base.alpha_composite(card)


def draw_rich_line(draw: ImageDraw.ImageDraw, cx: float, cy: float,
                   segments: list[tuple[str, ImageFont.FreeTypeFont, str, float]]) -> float:
    """Vẽ 1 dòng căn giữa gồm nhiều đoạn (text, font, color, dy_logic). Trả về tổng rộng (logic)."""
    widths = [draw.textlength(txt, font=fnt) for txt, fnt, _, _ in segments]
    total_w = sum(widths)
    cur_x = s(cx) - total_w / 2.0
    for (txt, fnt, color, dy), w in zip(segments, widths):
        draw.text((cur_x, s(cy + dy)), txt, font=fnt, fill=hex_rgba(color), anchor="lm")
        cur_x += w
    return total_w / SCALE


def draw_step_badge(base: Image.Image, cx: float, cy: float, text: str, fg: str, bg: str) -> None:
    d = ImageDraw.Draw(base)
    fnt = font_sans(15.5, "bold")
    tw = d.textlength(text, font=fnt) / SCALE
    bw = tw + 28
    bh = 30
    d.rounded_rectangle(
        [s(cx - bw / 2), s(cy - bh / 2), s(cx + bw / 2), s(cy + bh / 2)],
        radius=s(bh / 2),
        fill=hex_rgba(bg),
    )
    d.text((s(cx), s(cy)), text, font=fnt, fill=hex_rgba(fg), anchor="mm")


def draw_pill_label(base: Image.Image, cx: float, cy: float,
                    segments: list[tuple[str, ImageFont.FreeTypeFont, str, float]],
                    border_color: str, bg_color: str = "#FFFFFF") -> None:
    d = ImageDraw.Draw(base)
    tw = sum(d.textlength(txt, font=fnt) for txt, fnt, _, _ in segments) / SCALE
    pw = tw + 28
    ph = 38
    draw_shadow_rect(base, cx - pw / 2, cy - ph / 2, pw, ph, ph / 2, blur=4, dy=2, alpha=18)
    d = ImageDraw.Draw(base)
    d.rounded_rectangle(
        [s(cx - pw / 2), s(cy - ph / 2), s(cx + pw / 2), s(cy + ph / 2)],
        radius=s(ph / 2),
        fill=hex_rgba(bg_color),
        outline=hex_rgba(border_color),
        width=int(round(1.8 * SCALE)),
    )
    draw_rich_line(d, cx, cy, segments)


def draw_ortho_arrow(draw_aa: ImageDraw.ImageDraw, pts: list[tuple[float, float]],
                     color: str, width: float = 2.8, radius: float = 14,
                     arrow_end: bool = True, arrow_size: float = 13.5) -> None:
    """Vẽ đường gấp khúc vuông góc bo tròn góc 90 độ + đầu mũi tên sắc nét trên canvas AA."""
    M = SCALE * AA
    rgba = hex_rgba(color)
    lw = max(1, int(round(width * M)))

    # Tạo polyline mịn cho các góc bo quadratic Bezier
    dense: list[tuple[float, float]] = [pts[0]]
    for i in range(1, len(pts) - 1):
        p0, p1, p2 = pts[i - 1], pts[i], pts[i + 1]
        v1x, v1y = p1[0] - p0[0], p1[1] - p0[1]
        v2x, v2y = p2[0] - p1[0], p2[1] - p1[1]
        d1 = math.hypot(v1x, v1y)
        d2 = math.hypot(v2x, v2y)
        r = min(radius, d1 / 2.0, d2 / 2.0)
        if r > 0.5:
            ax, ay = p1[0] - (v1x / d1) * r, p1[1] - (v1y / d1) * r
            bx, by = p1[0] + (v2x / d2) * r, p1[1] + (v2y / d2) * r
            dense.append((ax, ay))
            steps = 12
            for k in range(1, steps + 1):
                t = k / steps
                u = 1 - t
                qx = u * u * ax + 2 * u * t * p1[0] + t * t * bx
                qy = u * u * ay + 2 * u * t * p1[1] + t * t * by
                dense.append((qx, qy))
        else:
            dense.append(p1)

    last = pts[-1]
    prev = pts[-2]
    angle = math.atan2(last[1] - prev[1], last[0] - prev[0])
    trim = arrow_size * 0.68 if arrow_end else 0.0
    end_pt = (last[0] - math.cos(angle) * trim, last[1] - math.sin(angle) * trim)
    dense.append(end_pt)

    scaled_pts = [(px * M, py * M) for px, py in dense]
    draw_aa.line(scaled_pts, fill=rgba, width=lw, joint="curve")

    # Bo tròn 2 đầu nét cho mịn
    cap_r = lw / 2.0
    for px, py in (scaled_pts[0], scaled_pts[-1]):
        draw_aa.ellipse([px - cap_r, py - cap_r, px + cap_r, py + cap_r], fill=rgba)

    if arrow_end:
        tip = (last[0] * M, last[1] * M)
        sz = arrow_size * M
        ca, sa = math.cos(angle), math.sin(angle)

        def rot(lx: float, ly: float) -> tuple[float, float]:
            return (tip[0] + lx * ca - ly * sa, tip[1] + lx * sa + ly * ca)

        poly = [
            rot(0, 0),
            rot(-sz, -sz * 0.52),
            rot(-sz * 0.78, 0),
            rot(-sz, sz * 0.52),
        ]
        draw_aa.polygon(poly, fill=rgba)


def draw_dot(draw_aa: ImageDraw.ImageDraw, x: float, y: float, r: float, color: str) -> None:
    M = SCALE * AA
    draw_aa.ellipse(
        [(x - r) * M, (y - r) * M, (x + r) * M, (y + r) * M],
        fill=hex_rgba(color),
    )


def main() -> None:
    img = Image.new("RGBA", (W * SCALE, H * SCALE), hex_rgba("#FFFFFF"))
    aa_layer = Image.new("RGBA", (W * SCALE * AA, H * SCALE * AA), (0, 0, 0, 0))
    draw_aa = ImageDraw.Draw(aa_layer)
    d = ImageDraw.Draw(img)

    # =========================================================================
    # 1. KHUNG NHÓM TRÁI: ĐẦU VÀO THỰC NGHIỆM
    # =========================================================================
    d.rounded_rectangle(
        [s(18), s(16), s(438), s(578)],
        radius=s(16),
        fill=hex_rgba("#F8FAFC"),
        outline=hex_rgba("#CBD5E1"),
        width=int(round(2.0 * SCALE)),
    )
    draw_rich_line(d, 228, 50, [
        ("Đầu vào thực nghiệm", font_sans(26, "bold"), "#1E293B", 0),
    ])

    # Thẻ 1: Dữ liệu tải thực tế (y = 84..220, h = 136, center Y = 152)
    draw_card(img, 36, 84, 384, 136, 14, "#EDF8F4", "#6FB39E")
    d = ImageDraw.Draw(img)
    draw_rich_line(d, 228, 128, [
        ("Dữ liệu tải thực tế", font_sans(29, "bold"), "#0F172A", 0),
    ])
    draw_rich_line(d, 228, 174, [
        ("CESNET-TimeSeries24 (bước 10 phút)", font_sans(19.5, "regular"), "#334155", 0),
    ])

    # Thẻ 2: Biến động tải từng phút (y = 254..390, h = 136, center Y = 322)
    draw_card(img, 36, 254, 384, 136, 14, "#EDF8F4", "#6FB39E")
    d = ImageDraw.Draw(img)
    draw_rich_line(d, 228, 322, [
        ("Biến động tải từng phút", font_sans(29, "bold"), "#0F172A", 0),
    ])

    # Thẻ 3: Thông số VNF (y = 424..560, h = 136, center Y = 492)
    draw_card(img, 36, 424, 384, 136, 14, "#FEF6EA", "#D8A15D")
    d = ImageDraw.Draw(img)
    draw_rich_line(d, 228, 492, [
        ("Thông số VNF", font_sans(31, "bold"), "#0F172A", 0),
    ])

    # =========================================================================
    # 2. KHUNG NHÓM PHẢI TRÊN: THUẬT TOÁN CO GIÃN NFVScaleGym
    # =========================================================================
    d.rounded_rectangle(
        [s(516), s(16), s(1462), s(310)],
        radius=s(16),
        fill=hex_rgba("#FFFCFC"),
    )
    draw_dashed_rounded_rect(draw_aa, 516, 16, 946, 294, 16, "#991B1B", width=2.6, dash=12, gap=7)
    draw_rich_line(d, 989, 50, [
        ("Thuật toán co giãn NFVScaleGym", font_sans(26, "bold"), "#991B1B", 0),
    ])

    # Bước 1: Dự báo tải (y = 84..294, h = 210, center Y = 189)
    draw_card(img, 534, 84, 394, 210, 14, "#F2F4FF", "#8C97E6")
    draw_step_badge(img, 731, 116, "BƯỚC 1", "#3730A3", "#E0E7FF")
    d = ImageDraw.Draw(img)
    draw_rich_line(d, 731, 158, [
        ("Dự báo tải", font_sans(30, "bold"), "#0F172A", 0),
    ])
    draw_rich_line(d, 731, 210, [
        ("Dự báo phân vị P10, P50, P90", font_sans(20, "regular"), "#334155", 0),
    ])
    draw_rich_line(d, 731, 242, [
        ("cho 6 bước tới", font_sans(20, "regular"), "#334155", 0),
    ])

    # Bước 2: Co giãn ngang (y = 84..294, h = 210, center Y = 189)
    draw_card(img, 1050, 84, 394, 210, 14, "#FFF1F3", "#DF8A9B")
    draw_step_badge(img, 1247, 116, "BƯỚC 2", "#9F1239", "#FFE4E6")
    d = ImageDraw.Draw(img)
    draw_rich_line(d, 1247, 158, [
        ("Co giãn ngang", font_sans(30, "bold"), "#0F172A", 0),
    ])
    draw_rich_line(d, 1247, 202, [
        ("Agent PPO chọn hệ số ", font_sans(19.5, "regular"), "#334155", 0),
        ("m", font_math(22, bold=True), "#334155", 0),
    ])
    draw_rich_line(d, 1247, 232, [
        ("từ đó chốt được số lượng", font_sans(19.5, "regular"), "#334155", 0),
    ])
    draw_rich_line(d, 1247, 262, [
        ("instance cần dùng", font_sans(19.5, "regular"), "#334155", 0),
    ])

    # =========================================================================
    # 3. HAI KHỐI PHẢI DƯỚI: BỘ MÔ PHỎNG & ĐÁNH GIÁ HIỆU NĂNG
    # =========================================================================
    # Bộ mô phỏng hàng đợi (y = 424..560, h = 136, center Y = 492)
    draw_card(img, 534, 424, 394, 136, 14, "#EEF5FF", "#7BA8E6")
    d = ImageDraw.Draw(img)
    draw_rich_line(d, 731, 458, [
        ("Bộ mô phỏng hàng đợi", font_sans(28.5, "bold"), "#0F172A", 0),
    ])
    draw_rich_line(d, 731, 500, [
        ("Thực thi lệnh scale-in, scale-out", font_sans(19.5, "regular"), "#334155", 0),
    ])
    draw_rich_line(d, 731, 528, [
        ("Mô phỏng chi tiết theo từng phút", font_sans(19.5, "regular"), "#334155", 0),
    ])

    # Đánh giá hiệu năng (y = 424..560, h = 136, center Y = 492)
    draw_card(img, 1050, 424, 394, 136, 14, "#F1F5F9", "#94A3B8")
    d = ImageDraw.Draw(img)
    draw_rich_line(d, 1247, 492, [
        ("Đánh giá hiệu năng", font_sans(30, "bold"), "#0F172A", 0),
    ])

    # =========================================================================
    # 4. ĐƯỜNG NỐI & MŨI TÊN VUÔNG GÓC (1 CHIỀU RÕ RÀNG, KHÔNG GIAO CẮT)
    # =========================================================================
    BUS = "#334155"

    # 4a. Tải thực tế -> Bước 1 (đi thẳng sang phải vào Bước 1)
    draw_ortho_arrow(draw_aa, [(420, 134), (532, 134)], BUS, width=2.9, arrow_end=True)

    # 4b. Tải thực tế -> Bộ mô phỏng hàng đợi (làn ngoài x = 492, đi xuống và vào phía trên Bộ mô phỏng)
    draw_ortho_arrow(
        draw_aa,
        [(420, 178), (492, 178), (492, 454), (532, 454)],
        BUS,
        width=2.9,
        radius=12,
        arrow_end=True,
    )

    # 4c. Biến động tải từng phút -> Bộ mô phỏng hàng đợi (làn trong x = 464, chỉ đi xuống vào giữa Bộ mô phỏng)
    draw_ortho_arrow(
        draw_aa,
        [(420, 322), (464, 322), (464, 492), (532, 492)],
        BUS,
        width=2.9,
        radius=12,
        arrow_end=True,
    )

    # 4d. Thông số VNF -> Bộ mô phỏng hàng đợi (đi thẳng sang phải vào phía dưới Bộ mô phỏng)
    draw_ortho_arrow(draw_aa, [(420, 530), (532, 530)], BUS, width=2.9, arrow_end=True)

    # 4e. Bước 1 -> Bước 2
    draw_ortho_arrow(draw_aa, [(928, 189), (1048, 189)], "#4F46E5", width=3.1, arrow_end=True)

    # 4f. Bộ mô phỏng -> Đánh giá hiệu năng
    draw_ortho_arrow(draw_aa, [(928, 492), (1048, 492)], "#334155", width=3.1, arrow_end=True)

    # 4g. Vòng phản hồi điều khiển: Bộ mô phỏng <-> Bước 2 (2 làn song song)
    lane1_y = 344
    draw_ortho_arrow(
        draw_aa,
        [(776, 424), (776, lane1_y), (1190, lane1_y), (1190, 296)],
        "#1D4ED8",
        width=3.0,
        radius=13,
        arrow_end=True,
    )

    lane2_y = 392
    draw_ortho_arrow(
        draw_aa,
        [(1296, 294), (1296, lane2_y), (866, lane2_y), (866, 422)],
        "#BE123C",
        width=3.0,
        radius=13,
        arrow_end=True,
    )

    # Ghép lớp đường nét khử răng cưa lên ảnh chính
    aa_down = aa_layer.resize((W * SCALE, H * SCALE), Image.Resampling.LANCZOS)
    img.alpha_composite(aa_down)

    # =========================================================================
    # 5. NHÃN TRÊN CÁC MŨI TÊN (VẼ SAU CÙNG ĐỂ ĐÈ LÊN NÉT SẠCH SẼ)
    # =========================================================================
    draw_pill_label(img, 988, 152, [
        ("P50, P90", font_sans(20, "bold"), "#3730A3", 0),
    ], border_color="#A5B4FC", bg_color="#EEF2FF")

    draw_pill_label(img, 988, 456, [
        ("chỉ số", font_sans(20, "bold"), "#1E293B", 0),
    ], border_color="#CBD5E1", bg_color="#F8FAFC")

    draw_pill_label(img, 983, lane1_y, [
        ("vector quan sát ", font_sans(20.5, "semibold"), "#1E40AF", 0),
        ("s", font_math(23.5, bold=True), "#1E40AF", 0),
        ("t", font_math(16.5, bold=True), "#1E40AF", 6),
    ], border_color="#93C5FD", bg_color="#EFF6FF")

    draw_pill_label(img, 1084, lane2_y, [
        ("số instance ", font_sans(20.5, "semibold"), "#9F1239", 0),
        ("c", font_math(23.5, bold=True), "#9F1239", 0),
        ("t", font_math(16.5, bold=True), "#9F1239", 6),
    ], border_color="#FDA4AF", bg_color="#FFF1F2")

    # Lưu PNG 300 DPI không trong suốt (RGB nền trắng tinh)
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    img.convert("RGB").save(OUT_PATH, format="PNG", dpi=(300, 300), optimize=True)
    print(f"Saved {OUT_PATH} ({img.width}x{img.height})")


if __name__ == "__main__":
    main()
