import io
import json
import heapq
import struct
import hashlib
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageOps, UnidentifiedImageError


# ============================================================
# PAGE CONFIGURATION
# ============================================================
st.set_page_config(
    page_title="PixelLab | Image Compression Studio",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

MAX_HUFFMAN_PIXELS = 4_000_000
SUPPORTED_TYPES = ["png", "jpg", "jpeg", "webp", "bmp", "tif", "tiff"]


# ============================================================
# CUSTOM STYLING
# ============================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {
        --bg: #080D19;
        --panel: #111A2B;
        --panel-2: #172238;
        --line: rgba(157, 170, 202, .16);
        --muted: #9AA8C4;
        --text: #F2F5FF;
        --purple: #A895FF;
        --cyan: #69D9E8;
        --green: #7BE0B1;
    }

    html, body, [class*="css"] {
        font-family: 'Manrope', sans-serif;
    }

    .stApp {
        background:
            radial-gradient(circle at 12% 0%, rgba(111, 91, 214, .17), transparent 28%),
            radial-gradient(circle at 92% 8%, rgba(43, 184, 199, .10), transparent 24%),
            #080D19;
        color: var(--text);
    }

    [data-testid="stHeader"] {
        background: rgba(8, 13, 25, .78);
    }

    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #10192A 0%, #0B1220 100%);
        border-right: 1px solid var(--line);
    }

    [data-testid="stSidebar"] > div:first-child {
        padding-top: 1.3rem;
    }

    .block-container {
        max-width: 1380px;
        padding-top: 2rem;
        padding-bottom: 4rem;
    }

    h1, h2, h3 {
        letter-spacing: -.035em;
    }

    .brand-lockup {
        display: flex;
        align-items: center;
        gap: 10px;
        margin: 0 0 1.5rem 0;
    }

    .brand-mark {
        width: 42px;
        height: 42px;
        display: flex;
        align-items: center;
        justify-content: center;
        border-radius: 14px;
        background: linear-gradient(135deg, #A895FF, #5EC9DB);
        color: #09101E;
        font-size: 21px;
        font-weight: 900;
        box-shadow: 0 8px 28px rgba(130, 112, 255, .25);
    }

    .brand-name {
        color: #F3F5FF;
        font-size: 1.15rem;
        font-weight: 800;
        letter-spacing: .12em;
    }

    .brand-sub {
        color: #8795B1;
        font-size: .63rem;
        letter-spacing: .16em;
        margin-top: -2px;
    }

    .hero {
        position: relative;
        overflow: hidden;
        padding: 2.1rem 2.2rem;
        border: 1px solid rgba(169, 149, 255, .23);
        border-radius: 26px;
        background:
            radial-gradient(circle at 85% 15%, rgba(105, 217, 232, .17), transparent 28%),
            linear-gradient(125deg, rgba(28, 34, 65, .98), rgba(15, 27, 44, .98));
        margin-bottom: 1.5rem;
    }

    .hero-kicker {
        color: #B7A9FF;
        font-size: .72rem;
        font-weight: 800;
        letter-spacing: .18em;
        text-transform: uppercase;
        margin-bottom: .75rem;
    }

    .hero-title {
        color: #F5F6FF;
        font-size: clamp(2rem, 4vw, 3.25rem);
        line-height: 1.08;
        font-weight: 800;
        letter-spacing: -.055em;
        max-width: 780px;
    }

    .hero-title span {
        background: linear-gradient(90deg, #B7A7FF, #6DE0E8);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .hero-copy {
        color: #AAB6D0;
        font-size: .98rem;
        line-height: 1.7;
        max-width: 690px;
        margin-top: .9rem;
    }

    .hero-chip-row {
        display: flex;
        flex-wrap: wrap;
        gap: 8px;
        margin-top: 1.3rem;
    }

    .hero-chip {
        padding: 6px 11px;
        border: 1px solid rgba(190, 199, 229, .18);
        border-radius: 999px;
        color: #D8DEF0;
        background: rgba(255,255,255,.045);
        font-size: .72rem;
        font-weight: 700;
    }

    .section-eyebrow {
        color: #9C8AFF;
        font-size: .69rem;
        font-weight: 800;
        letter-spacing: .17em;
        text-transform: uppercase;
        margin-bottom: .35rem;
    }

    .section-title {
        color: #F3F5FF;
        font-size: 1.35rem;
        font-weight: 800;
        letter-spacing: -.035em;
        margin-bottom: .2rem;
    }

    .section-copy {
        color: #98A7C3;
        font-size: .86rem;
        line-height: 1.6;
        margin-bottom: 1rem;
    }

    .soft-card {
        background: linear-gradient(145deg, rgba(22, 33, 54, .96), rgba(15, 24, 41, .96));
        border: 1px solid var(--line);
        border-radius: 19px;
        padding: 1.05rem 1.15rem;
    }

    .metric-card {
        min-height: 116px;
        padding: 1rem 1.1rem;
        border-radius: 18px;
        border: 1px solid rgba(160, 176, 211, .15);
        background: linear-gradient(145deg, rgba(24, 37, 60, .95), rgba(15, 25, 43, .95));
    }

    .metric-label {
        color: #9AA8C4;
        font-size: .72rem;
        font-weight: 700;
        letter-spacing: .06em;
        text-transform: uppercase;
    }

    .metric-value {
        color: #F3F5FF;
        font-size: 1.65rem;
        line-height: 1.25;
        font-weight: 800;
        letter-spacing: -.045em;
        margin-top: .4rem;
    }

    .metric-note {
        color: #7F91B1;
        font-size: .72rem;
        margin-top: .25rem;
    }

    .method-card {
        border-radius: 18px;
        padding: 1rem 1.1rem;
        min-height: 120px;
        border: 1px solid rgba(170, 180, 220, .17);
        background: rgba(20, 31, 52, .85);
    }

    .method-card.lossless {
        border-color: rgba(168, 149, 255, .35);
        background: linear-gradient(135deg, rgba(89, 73, 157, .20), rgba(20, 31, 52, .90));
    }

    .method-card.lossy {
        border-color: rgba(105, 217, 232, .30);
        background: linear-gradient(135deg, rgba(39, 127, 145, .20), rgba(20, 31, 52, .90));
    }

    .method-title {
        color: #F2F5FF;
        font-size: 1.03rem;
        font-weight: 800;
        margin: .3rem 0;
    }

    .method-sub {
        color: #9EACC7;
        font-size: .77rem;
        line-height: 1.5;
    }

    .step-pill {
        display: inline-block;
        padding: 4px 9px;
        border-radius: 999px;
        background: rgba(168,149,255,.13);
        color: #C7BAFF;
        font-size: .68rem;
        font-weight: 800;
        letter-spacing: .05em;
    }

    .code-preview {
        font-family: 'DM Mono', monospace;
        color: #8DE7D1;
        background: #080F1D;
        border: 1px solid rgba(123, 224, 177, .18);
        border-radius: 12px;
        padding: 1rem;
        line-height: 1.8;
        overflow-wrap: anywhere;
        font-size: .76rem;
    }

    .tiny-muted {
        color: #8190AD;
        font-size: .72rem;
    }

    .stButton > button {
        border: 0 !important;
        border-radius: 12px !important;
        color: #09101D !important;
        font-weight: 800 !important;
        background: linear-gradient(95deg, #B5A4FF, #70DDE5) !important;
        padding: .72rem 1.1rem !important;
        box-shadow: 0 8px 24px rgba(119, 143, 255, .16);
        transition: transform .15s ease, box-shadow .15s ease;
    }

    .stButton > button:hover {
        transform: translateY(-1px);
        box-shadow: 0 12px 30px rgba(119, 143, 255, .25);
    }

    .stDownloadButton > button {
        border-radius: 12px !important;
        border: 1px solid rgba(168, 149, 255, .38) !important;
        background: rgba(168, 149, 255, .10) !important;
        color: #E8E4FF !important;
        font-weight: 750 !important;
    }

    [data-testid="stFileUploader"] {
        border: 1px dashed rgba(168, 149, 255, .40);
        border-radius: 16px;
        background: rgba(168, 149, 255, .045);
        padding: .35rem;
    }

    [data-testid="stMetric"] {
        background: rgba(22, 34, 56, .72);
        border: 1px solid rgba(160, 176, 211, .14);
        border-radius: 15px;
        padding: .85rem 1rem;
    }

    [data-testid="stMetricLabel"] {
        color: #A5B1C9 !important;
    }

    [data-testid="stMetricValue"] {
        color: #F4F6FF !important;
    }

    [data-testid="stTabs"] button {
        font-weight: 750;
    }

    hr {
        border-color: rgba(157, 170, 202, .14);
    }

    footer { visibility: hidden; }
    #MainMenu { visibility: hidden; }
    </style>
    """,
    unsafe_allow_html=True,
)


# ============================================================
# GENERAL HELPERS
# ============================================================
def format_bytes(value: int) -> str:
    value = float(value)
    for unit in ["B", "KB", "MB", "GB"]:
        if value < 1024 or unit == "GB":
            return f"{value:,.2f} {unit}"
        value /= 1024
    return f"{value:,.2f} GB"


def calculate_file_metrics(original_size: int, compressed_size: int) -> dict:
    if original_size <= 0 or compressed_size <= 0:
        return {
            "ratio": 0.0,
            "saving_percent": 0.0,
            "difference": 0,
        }
    return {
        "ratio": original_size / compressed_size,
        "saving_percent": (original_size - compressed_size) / original_size * 100,
        "difference": original_size - compressed_size,
    }


def load_uploaded_image(file_bytes: bytes) -> Image.Image:
    try:
        image = Image.open(io.BytesIO(file_bytes))
        image = ImageOps.exif_transpose(image)
        image.load()
        return image.copy()
    except (UnidentifiedImageError, OSError) as exc:
        raise ValueError("File tidak dapat dibaca sebagai gambar. Coba PNG, JPG, atau WEBP.") from exc


def flatten_to_rgb(image: Image.Image, background=(255, 255, 255)) -> Image.Image:
    rgba = ImageOps.exif_transpose(image).convert("RGBA")
    bg = Image.new("RGBA", rgba.size, background + (255,))
    return Image.alpha_composite(bg, rgba).convert("RGB")


def calculate_mse_psnr(original: Image.Image, reconstructed: Image.Image):
    original_rgb = np.asarray(flatten_to_rgb(original), dtype=np.float64)
    reconstructed_rgb = np.asarray(reconstructed.convert("RGB"), dtype=np.float64)

    if original_rgb.shape != reconstructed_rgb.shape:
        raise ValueError("Dimensi gambar asli dan hasil kompresi tidak sama.")

    mse = float(np.mean((original_rgb - reconstructed_rgb) ** 2))
    psnr = float("inf") if mse == 0 else float(10 * np.log10((255.0 ** 2) / mse))
    return mse, psnr


# ============================================================
# HUFFMAN CODING — LOSSLESS
# ============================================================
def build_huffman_tree(data: bytes):
    frequencies = Counter(data)
    heap = []
    sequence = 0

    for symbol, frequency in frequencies.items():
        leaf = {
            "symbol": symbol,
            "frequency": frequency,
            "left": None,
            "right": None,
        }
        heapq.heappush(heap, (frequency, sequence, leaf))
        sequence += 1

    if not heap:
        raise ValueError("Data gambar kosong.")

    merge_steps = []

    if len(heap) == 1:
        root = heap[0][2]
        return root, frequencies, merge_steps

    merge_number = 1
    while len(heap) > 1:
        freq_a, _, node_a = heapq.heappop(heap)
        freq_b, _, node_b = heapq.heappop(heap)

        parent = {
            "symbol": None,
            "frequency": freq_a + freq_b,
            "left": node_a,
            "right": node_b,
        }

        merge_steps.append({
            "Step": merge_number,
            "Node A": f"Byte {node_a['symbol']}" if node_a["symbol"] is not None else f"Node {node_a['frequency']}",
            "Frequency A": freq_a,
            "Node B": f"Byte {node_b['symbol']}" if node_b["symbol"] is not None else f"Node {node_b['frequency']}",
            "Frequency B": freq_b,
            "New node frequency": freq_a + freq_b,
        })

        heapq.heappush(heap, (freq_a + freq_b, sequence, parent))
        sequence += 1
        merge_number += 1

    return heap[0][2], frequencies, merge_steps


def build_huffman_codes(root):
    codes = {}

    def walk(node, prefix):
        if node["symbol"] is not None:
            codes[node["symbol"]] = prefix or "0"
            return
        walk(node["left"], prefix + "0")
        walk(node["right"], prefix + "1")

    walk(root, "")
    return codes


def huffman_encode_bytes(data: bytes, codes: dict):
    output = bytearray()
    bit_buffer = 0
    bit_count = 0
    total_bits = 0

    for symbol in data:
        code = codes[symbol]
        code_length = len(code)
        bit_buffer = (bit_buffer << code_length) | int(code, 2)
        bit_count += code_length
        total_bits += code_length

        while bit_count >= 8:
            bit_count -= 8
            output.append((bit_buffer >> bit_count) & 0xFF)
            bit_buffer &= (1 << bit_count) - 1 if bit_count else 0

    if bit_count:
        output.append((bit_buffer << (8 - bit_count)) & 0xFF)

    return bytes(output), total_bits


def huffman_decode_bytes(payload: bytes, codes: dict, bit_length: int, raw_length: int):
    reverse_codes = {
        (len(code), int(code, 2)): int(symbol)
        for symbol, code in codes.items()
    }

    decoded = bytearray()
    current_code = 0
    current_length = 0

    for bit_index in range(bit_length):
        byte_value = payload[bit_index // 8]
        bit = (byte_value >> (7 - (bit_index % 8))) & 1
        current_code = (current_code << 1) | bit
        current_length += 1

        symbol = reverse_codes.get((current_length, current_code))
        if symbol is not None:
            decoded.append(symbol)
            current_code = 0
            current_length = 0
            if len(decoded) == raw_length:
                break

    if len(decoded) != raw_length:
        raise ValueError("Decoding Huffman gagal: data tidak lengkap atau rusak.")

    return bytes(decoded)


def huffman_compress_image(image: Image.Image, original_name: str):
    if image.width * image.height > MAX_HUFFMAN_PIXELS:
        raise ValueError(
            f"Gambar berukuran {image.width * image.height:,} piksel. "
            f"Untuk demo Huffman di aplikasi cloud, gunakan gambar maksimal "
            f"{MAX_HUFFMAN_PIXELS:,} piksel agar proses tetap responsif."
        )

    rgba = ImageOps.exif_transpose(image).convert("RGBA")
    raw_data = rgba.tobytes()

    root, frequencies, merge_steps = build_huffman_tree(raw_data)
    codes = build_huffman_codes(root)
    payload, bit_length = huffman_encode_bytes(raw_data, codes)

    metadata = {
        "format": "PIXELLAB_HUFFMAN",
        "version": 1,
        "algorithm": "Huffman Coding",
        "width": rgba.width,
        "height": rgba.height,
        "mode": "RGBA",
        "raw_length": len(raw_data),
        "bit_length": bit_length,
        "original_name": original_name,
        "codes": {str(symbol): code for symbol, code in codes.items()},
    }
    metadata_bytes = json.dumps(metadata, separators=(",", ":")).encode("utf-8")

    # Custom file: magic(4) + metadata length(4) + JSON metadata + payload.
    compressed_file = (
        b"PHUF"
        + struct.pack(">I", len(metadata_bytes))
        + metadata_bytes
        + payload
    )

    decoded_data = huffman_decode_bytes(
        payload,
        metadata["codes"],
        bit_length,
        len(raw_data),
    )
    reconstructed = Image.frombytes("RGBA", rgba.size, decoded_data)

    if decoded_data != raw_data:
        raise ValueError("Verifikasi lossless gagal: data hasil decoding berbeda.")

    code_rows = []
    for symbol, frequency in frequencies.most_common():
        code = codes[symbol]
        code_rows.append({
            "Byte value": symbol,
            "Frequency": frequency,
            "Probability (%)": round(frequency / len(raw_data) * 100, 5),
            "Huffman code": code,
            "Code length (bits)": len(code),
        })

    sample_symbols = raw_data[:40]
    sample_bitstream = "".join(codes[symbol] for symbol in sample_symbols)
    full_bitstream_preview = "".join(
        codes[symbol] for symbol in raw_data[:160]
    )

    details = {
        "raw_pixel_bytes": len(raw_data),
        "payload_bytes": len(payload),
        "package_bytes": len(compressed_file),
        "bit_length": bit_length,
        "unique_symbols": len(frequencies),
        "average_bits_per_symbol": bit_length / len(raw_data),
        "raw_payload_ratio": len(raw_data) / max(1, len(payload)),
        "verified_identical": decoded_data == raw_data,
        "frequency_rows": code_rows,
        "merge_steps": merge_steps,
        "codes": codes,
        "sample_bitstream": sample_bitstream,
        "bitstream_preview": full_bitstream_preview,
        "root": root,
        "pixel_array": np.asarray(rgba, dtype=np.uint8),
    }

    return compressed_file, reconstructed, details


def huffman_decompress_file(file_bytes: bytes):
    if file_bytes[:4] != b"PHUF":
        raise ValueError("File bukan file PixelLab Huffman yang valid.")
    if len(file_bytes) < 8:
        raise ValueError("File Huffman tidak lengkap.")

    metadata_length = struct.unpack(">I", file_bytes[4:8])[0]
    metadata_start = 8
    metadata_end = metadata_start + metadata_length

    metadata = json.loads(file_bytes[metadata_start:metadata_end].decode("utf-8"))
    payload = file_bytes[metadata_end:]

    decoded_data = huffman_decode_bytes(
        payload,
        metadata["codes"],
        metadata["bit_length"],
        metadata["raw_length"],
    )
    image = Image.frombytes(
        metadata["mode"],
        (metadata["width"], metadata["height"]),
        decoded_data,
    )
    return image, metadata


# ============================================================
# HUFFMAN TREE VISUALIZATION
# ============================================================
def make_huffman_tree_figure(root):
    leaf_counter = [0]
    node_counter = [0]
    positions = {}
    labels = {}
    edges = []

    def layout(node, depth=0):
        node_id = node_counter[0]
        node_counter[0] += 1

        if node["symbol"] is not None:
            x = leaf_counter[0]
            leaf_counter[0] += 1
            label = f"{node['symbol']}<br>f={node['frequency']}"
            positions[node_id] = (x, -depth)
            labels[node_id] = label
            return node_id, x

        left_id, left_x = layout(node["left"], depth + 1)
        right_id, right_x = layout(node["right"], depth + 1)
        x = (left_x + right_x) / 2
        positions[node_id] = (x, -depth)
        labels[node_id] = f"Σ {node['frequency']}"
        edges.append((node_id, left_id, "0"))
        edges.append((node_id, right_id, "1"))
        return node_id, x

    layout(root)

    edge_x, edge_y = [], []
    for parent, child, bit in edges:
        x0, y0 = positions[parent]
        x1, y1 = positions[child]
        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=edge_x,
        y=edge_y,
        mode="lines",
        line=dict(color="rgba(145,160,195,.55)", width=1.2),
        hoverinfo="skip",
        showlegend=False,
    ))

    node_x = [positions[node_id][0] for node_id in positions]
    node_y = [positions[node_id][1] for node_id in positions]
    node_text = [labels[node_id] for node_id in positions]

    fig.add_trace(go.Scatter(
        x=node_x,
        y=node_y,
        mode="markers+text",
        text=node_text,
        textposition="bottom center",
        textfont=dict(size=9, color="#DDE5F7"),
        marker=dict(
            size=17,
            color=[
                "#A895FF" if "Σ" in label else "#69D9E8"
                for label in node_text
            ],
            line=dict(width=1, color="#E8ECFA"),
        ),
        hovertemplate="%{text}<extra></extra>",
        showlegend=False,
    ))

    # Add 0/1 edge labels near the middle of each branch.
    for parent, child, bit in edges:
        x0, y0 = positions[parent]
        x1, y1 = positions[child]
        fig.add_annotation(
            x=(x0 + x1) / 2,
            y=(y0 + y1) / 2,
            text=bit,
            showarrow=False,
            font=dict(size=9, color="#8FE4D1"),
            bgcolor="rgba(8,13,25,.85)",
        )

    fig.update_layout(
        height=max(360, min(720, 250 + 16 * len(positions))),
        margin=dict(l=10, r=10, t=20, b=20),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        xaxis=dict(visible=False),
        yaxis=dict(visible=False),
        showlegend=False,
    )
    return fig


# ============================================================
# JPEG — LOSSY
# ============================================================
def jpeg_compress_image(image: Image.Image, quality: int):
    rgb_image = flatten_to_rgb(image)
    output = io.BytesIO()

    rgb_image.save(
        output,
        format="JPEG",
        quality=int(quality),
        optimize=True,
        progressive=False,
        subsampling=2,  # 4:2:0 chroma subsampling
    )

    jpeg_bytes = output.getvalue()
    reconstructed = Image.open(io.BytesIO(jpeg_bytes)).convert("RGB")
    mse, psnr = calculate_mse_psnr(rgb_image, reconstructed)

    details = {
        "quality": int(quality),
        "mse": mse,
        "psnr": psnr,
        "width": rgb_image.width,
        "height": rgb_image.height,
        "subsampling": "4:2:0",
    }
    return jpeg_bytes, reconstructed, details


# ============================================================
# PRESENTATION HELPERS
# ============================================================
def metric_card(label: str, value: str, note: str = ""):
    st.markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">{label}</div>
            <div class="metric-value">{value}</div>
            <div class="metric-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def show_image_comparison(original: Image.Image, compressed: Image.Image, left_label: str, right_label: str):
    col_a, col_b = st.columns(2, gap="large")
    with col_a:
        st.markdown(f"**{left_label}**")
        st.image(original, use_container_width=True)
    with col_b:
        st.markdown(f"**{right_label}**")
        st.image(compressed, use_container_width=True)


def show_huffman_process(details: dict):
    st.markdown('<div class="section-eyebrow">IMAGE CODING WORKFLOW</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Inside Huffman Coding</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-copy">Lihat bagaimana gambar dibaca sebagai byte, '
        'dianalisis frekuensinya, dikodekan menjadi bitstream, lalu direkonstruksi kembali.</div>',
        unsafe_allow_html=True,
    )

    pixel_array = details["pixel_array"]
    raw_h, raw_w, channels = pixel_array.shape

    st.markdown("#### 01 · Pixel representation")
    st.caption(
        f"Gambar diubah menjadi matriks RGBA berukuran {raw_h} × {raw_w} × {channels}. "
        "Setiap kanal piksel menjadi simbol byte bernilai 0–255."
    )

    sample_h = min(6, raw_h)
    sample_w = min(6, raw_w)
    sample_rows = []
    for y in range(sample_h):
        for x in range(sample_w):
            r, g, b, a = [int(v) for v in pixel_array[y, x]]
            sample_rows.append({
                "Coordinate": f"({x}, {y})",
                "R": r,
                "G": g,
                "B": b,
                "A": a,
            })
    st.dataframe(pd.DataFrame(sample_rows), use_container_width=True, hide_index=True)
    st.caption("Contoh 6 × 6 piksel pertama; seluruh piksel gambar diproses oleh algoritma.")

    st.markdown("#### 02 · Frequency analysis")
    frequency_df = pd.DataFrame(details["frequency_rows"])
    left, right = st.columns([1.3, 1], gap="large")
    with left:
        st.dataframe(
            frequency_df.sort_values("Frequency", ascending=False),
            use_container_width=True,
            hide_index=True,
            height=300,
        )
    with right:
        top_frequency = frequency_df.nlargest(20, "Frequency").sort_values("Frequency")
        fig = go.Figure(go.Bar(
            x=top_frequency["Frequency"],
            y=top_frequency["Byte value"].astype(str),
            orientation="h",
            marker=dict(
                color=top_frequency["Frequency"],
                colorscale=[[0, "#5C6BC0"], [1, "#69D9E8"]],
            ),
        ))
        fig.update_layout(
            title="20 most frequent byte symbols",
            height=300,
            margin=dict(l=10, r=10, t=45, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#DCE4F5",
            xaxis_title="Frequency",
            yaxis_title="Byte value",
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### 03 · Huffman tree construction")
    merge_df = pd.DataFrame(details["merge_steps"])
    st.caption(
        f"{len(merge_df):,} proses penggabungan dilakukan. "
        "Pada setiap langkah, dua node dengan frekuensi terkecil digabung menjadi node baru."
    )
    if len(merge_df) > 0:
        first_col, last_col = st.columns(2, gap="large")
        with first_col:
            st.markdown("**First merge operations**")
            st.dataframe(merge_df.head(12), use_container_width=True, hide_index=True)
        with last_col:
            st.markdown("**Final merge operations**")
            st.dataframe(merge_df.tail(12), use_container_width=True, hide_index=True)

    unique_symbols = details["unique_symbols"]
    if unique_symbols <= 48:
        with st.expander("Open Huffman tree visualization", expanded=False):
            st.plotly_chart(
                make_huffman_tree_figure(details["root"]),
                use_container_width=True,
            )
            st.caption("Node ungu = node gabungan. Node cyan = simbol byte. Cabang 0 dan 1 membentuk kode Huffman.")
    else:
        st.info(
            f"Gambar ini memiliki {unique_symbols} simbol byte unik. "
            "Visualisasi pohon lengkap disembunyikan agar tidak terlalu padat; "
            "seluruh proses penggabungan dan tabel kode tetap tersedia."
        )

    st.markdown("#### 04 · Huffman code table")
    st.caption("Simbol yang lebih sering muncul umumnya memperoleh kode yang lebih pendek.")
    st.dataframe(
        frequency_df.sort_values(
            ["Frequency", "Byte value"], ascending=[False, True]
        ),
        use_container_width=True,
        hide_index=True,
        height=320,
    )

    st.markdown("#### 05 · Binary bitstream")
    st.caption(
        "Berikut contoh hasil penggantian simbol byte menjadi kode biner. "
        "Bitstream penuh digunakan untuk membentuk file kompresi."
    )
    st.markdown(
        f'<div class="code-preview">{details["bitstream_preview"][:900]}'
        f'{"..." if len(details["bitstream_preview"]) > 900 else ""}</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        f"Total bit untuk seluruh gambar: {details['bit_length']:,} bit · "
        f"Rata-rata {details['average_bits_per_symbol']:.3f} bit/simbol."
    )

    st.markdown("#### 06 · Decoding & reconstruction")
    if details["verified_identical"]:
        st.success(
            "Verifikasi berhasil: seluruh byte hasil decoding identik dengan data piksel sebelum encoding."
        )


# ============================================================
# SIDEBAR
# ============================================================
with st.sidebar:
    st.markdown(
        """
        <div class="brand-lockup">
            <div class="brand-mark">P</div>
            <div>
                <div class="brand-name">PIXELLAB</div>
                <div class="brand-sub">IMAGE COMPRESSION STUDIO</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("### Workspace")
    method = st.radio(
        "Compression method",
        ["Lossless · Huffman", "Lossy · JPEG"],
        index=0,
        help="Pilih algoritma kompresi yang ingin digunakan.",
    )

    jpeg_quality = 75
    if method == "Lossy · JPEG":
        jpeg_quality = st.slider(
            "JPEG quality",
            min_value=10,
            max_value=95,
            value=75,
            step=5,
            help="Nilai lebih tinggi biasanya menjaga kualitas lebih baik, tetapi menghasilkan file lebih besar.",
        )

    st.markdown("---")
    st.markdown("#### About this project")
    st.caption(
        "PixelLab menerapkan Huffman Coding untuk kompresi lossless "
        "dan JPEG untuk kompresi lossy."
    )
    st.markdown(
        """
        <div class="tiny-muted">
        <b>Course:</b> Digital Image Processing<br>
        <b>Topics:</b> Image Coding & Compression<br>
        <b>Algorithms:</b> Huffman · JPEG
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown("---")
    st.caption("Built for learning, testing, and image compression experiments.")


# ============================================================
# MAIN HEADER
# ============================================================
st.markdown(
    """
    <div class="hero">
        <div class="hero-kicker">IMAGE PROCESSING · CODING · COMPRESSION</div>
        <div class="hero-title">Compress smarter.<br><span>Preserve what matters.</span></div>
        <div class="hero-copy">
            Explore image compression through two classic approaches.
            Inspect the coding process, compare image quality, and download
            your compressed output in one interactive workspace.
        </div>
        <div class="hero-chip-row">
            <span class="hero-chip">01 · Huffman Coding</span>
            <span class="hero-chip">02 · JPEG Compression</span>
            <span class="hero-chip">03 · PSNR & MSE Evaluation</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

header_left, header_right = st.columns([1.5, 1])
with header_left:
    st.markdown('<div class="section-eyebrow">YOUR WORKSPACE</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Start with an image</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-copy">Upload an image, choose a compression method, '
        'then inspect the process and download the result.</div>',
        unsafe_allow_html=True,
    )
with header_right:
    method_label = "LOSSLESS · HUFFMAN" if method == "Lossless · Huffman" else "LOSSY · JPEG"
    method_class = "lossless" if method == "Lossless · Huffman" else "lossy"
    method_desc = (
        "Exact pixel reconstruction with Huffman variable-length coding."
        if method == "Lossless · Huffman"
        else "JPEG encoding with adjustable quality and measurable distortion."
    )
    st.markdown(
        f"""
        <div class="method-card {method_class}">
            <span class="step-pill">ACTIVE METHOD</span>
            <div class="method-title">{method_label}</div>
            <div class="method-sub">{method_desc}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

uploaded_file = st.file_uploader(
    "Upload image",
    type=SUPPORTED_TYPES,
    help="Supported formats: PNG, JPG, JPEG, WEBP, BMP, TIFF.",
)

if uploaded_file is not None:
    input_bytes = uploaded_file.getvalue()
    input_digest = hashlib.sha256(input_bytes).hexdigest()

    try:
        original_image = load_uploaded_image(input_bytes)
        original_size = len(input_bytes)
    except ValueError as error:
        st.error(str(error))
        st.stop()

    if original_image.width * original_image.height > 30_000_000:
        st.error("Gambar terlalu besar untuk diproses pada aplikasi demo. Gunakan gambar dengan resolusi di bawah 30 megapiksel.")
        st.stop()

    info_col, preview_col = st.columns([1, 1.35], gap="large")
    with info_col:
        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        st.markdown("**IMAGE DETAILS**")
        st.markdown(f"**{uploaded_file.name}**")
        st.write(f"Resolution: `{original_image.width:,} × {original_image.height:,}`")
        st.write(f"Format: `{original_image.format or uploaded_file.type}`")
        st.write(f"Color mode: `{original_image.mode}`")
        st.write(f"File size: `{format_bytes(original_size)}`")
        st.markdown("</div>", unsafe_allow_html=True)
    with preview_col:
        st.image(original_image, caption="Uploaded image", use_container_width=True)

    st.markdown("")
    run_col, note_col = st.columns([1, 2.2], vertical_alignment="center")
    with run_col:
        run_compression = st.button(
            "⚡  Compress image",
            type="primary",
            use_container_width=True,
        )
    with note_col:
        if method == "Lossless · Huffman":
            st.caption("Huffman processes RGBA pixel bytes. Large images may take longer to encode.")
        else:
            st.caption(f"JPEG quality is set to {jpeg_quality}/95. Higher quality generally means a larger output file.")

    if run_compression:
        try:
            with st.spinner("Encoding image and preparing compression report..."):
                if method == "Lossless · Huffman":
                    compressed_bytes, reconstructed_image, details = huffman_compress_image(
                        original_image,
                        uploaded_file.name,
                    )
                    output_name = f"{Path(uploaded_file.name).stem}_huffman.huffimg"
                    preview_buffer = io.BytesIO()
                    reconstructed_image.save(preview_buffer, format="PNG")
                    preview_bytes = preview_buffer.getvalue()

                    result = {
                        "digest": input_digest,
                        "method": method,
                        "compressed_bytes": compressed_bytes,
                        "reconstructed_image": reconstructed_image,
                        "preview_bytes": preview_bytes,
                        "output_name": output_name,
                        "details": details,
                        "original_size": original_size,
                        "jpeg_quality": None,
                    }
                else:
                    compressed_bytes, reconstructed_image, details = jpeg_compress_image(
                        original_image,
                        jpeg_quality,
                    )
                    output_name = f"{Path(uploaded_file.name).stem}_compressed.jpg"
                    result = {
                        "digest": input_digest,
                        "method": method,
                        "compressed_bytes": compressed_bytes,
                        "reconstructed_image": reconstructed_image,
                        "preview_bytes": compressed_bytes,
                        "output_name": output_name,
                        "details": details,
                        "original_size": original_size,
                        "jpeg_quality": jpeg_quality,
                    }

                st.session_state["pixellab_result"] = result

        except Exception as error:
            st.error(f"Compression failed: {error}")

    result = st.session_state.get("pixellab_result")

    if (
        result is not None
        and result.get("digest") == input_digest
        and result.get("method") == method
    ):
        compressed_bytes = result["compressed_bytes"]
        reconstructed_image = result["reconstructed_image"]
        details = result["details"]
        package_size = len(compressed_bytes)
        file_metrics = calculate_file_metrics(original_size, package_size)

        st.markdown("---")
        st.markdown('<div class="section-eyebrow">COMPRESSION REPORT</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Your image, processed.</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-copy">Review the reconstructed image, compression statistics, '
            'and coding details before downloading the output.</div>',
            unsafe_allow_html=True,
        )

        if method == "Lossless · Huffman":
            raw_payload_ratio = details["raw_payload_ratio"]
            metric_cols = st.columns(4, gap="medium")
            with metric_cols[0]:
                metric_card("Original upload", format_bytes(original_size), "Input file")
            with metric_cols[1]:
                metric_card("Huffman package", format_bytes(package_size), "Custom .huffimg file")
            with metric_cols[2]:
                metric_card("Raw → payload", f"{raw_payload_ratio:.2f}:1", "Pixel bytes / bitstream")
            with metric_cols[3]:
                metric_card("Unique symbols", f"{details['unique_symbols']:,}", "Byte values found")

            if file_metrics["saving_percent"] >= 0:
                st.success(
                    f"Compared with the uploaded file, the Huffman package is "
                    f"{file_metrics['saving_percent']:.2f}% smaller."
                )
            else:
                st.info(
                    f"The Huffman package is {abs(file_metrics['saving_percent']):.2f}% larger "
                    "than the uploaded file. This can happen because PNG/JPEG inputs are already "
                    "compressed formats. The raw-pixel-to-Huffman-payload ratio above is the "
                    "more direct measure of Huffman coding efficiency."
                )

        else:
            metric_cols = st.columns(4, gap="medium")
            with metric_cols[0]:
                metric_card("Original upload", format_bytes(original_size), "Input file")
            with metric_cols[1]:
                metric_card("JPEG output", format_bytes(package_size), "Compressed .jpg")
            with metric_cols[2]:
                metric_card("PSNR", f"{details['psnr']:.2f} dB", "Reconstruction quality")
            with metric_cols[3]:
                metric_card("MSE", f"{details['mse']:.3f}", f"Quality setting: {details['quality']}")

            if file_metrics["saving_percent"] >= 0:
                st.success(f"JPEG reduced the uploaded file size by {file_metrics['saving_percent']:.2f}%.")
            else:
                st.info(
                    f"This JPEG output is {abs(file_metrics['saving_percent']):.2f}% larger "
                    "than the input. Try a lower quality setting to reduce file size."
                )

        tab_results, tab_process, tab_metrics = st.tabs(
            ["✦ Results & Download", "⌘ Coding Process", "◫ Metrics & Explanation"]
        )

        with tab_results:
            show_image_comparison(
                original_image,
                reconstructed_image,
                "Original image",
                "Reconstructed image",
            )

            st.markdown("#### Download your output")
            download_col_1, download_col_2 = st.columns(2, gap="medium")
            with download_col_1:
                st.download_button(
                    "⬇ Download compressed file",
                    data=compressed_bytes,
                    file_name=result["output_name"],
                    mime="application/octet-stream" if method == "Lossless · Huffman" else "image/jpeg",
                    use_container_width=True,
                    key="download_compressed",
                )
            with download_col_2:
                if method == "Lossless · Huffman":
                    st.download_button(
                        "⬇ Download reconstructed PNG",
                        data=result["preview_bytes"],
                        file_name=f"{Path(uploaded_file.name).stem}_reconstructed.png",
                        mime="image/png",
                        use_container_width=True,
                        key="download_reconstructed",
                    )
                else:
                    st.download_button(
                        "⬇ Download JPEG preview",
                        data=result["preview_bytes"],
                        file_name=f"{Path(uploaded_file.name).stem}_preview.jpg",
                        mime="image/jpeg",
                        use_container_width=True,
                        key="download_reconstructed",
                    )

            if method == "Lossless · Huffman":
                st.caption(
                    "The .huffimg file is PixelLab's custom Huffman container. "
                    "Use the decoder in this application/code to reconstruct it. "
                    "The PNG download is a standard image file."
                )
            else:
                st.caption(
                    "The JPEG output is a standard .jpg file and can be opened by common image viewers."
                )

        with tab_process:
            if method == "Lossless · Huffman":
                show_huffman_process(details)
            else:
                st.markdown('<div class="section-eyebrow">JPEG ENCODING PIPELINE</div>', unsafe_allow_html=True)
                st.markdown('<div class="section-title">How JPEG compresses your image</div>', unsafe_allow_html=True)
                st.markdown(
                    '<div class="section-copy">JPEG is a lossy transform-based compression method. '
                    'The actual DCT and entropy encoding are executed by the JPEG encoder used by Pillow.</div>',
                    unsafe_allow_html=True,
                )

                pipeline = [
                    ("01", "RGB → YCbCr", "Convert color representation into luminance and chrominance components."),
                    ("02", "Chroma subsampling", "Reduce selected color-detail information. This app uses 4:2:0 subsampling."),
                    ("03", "8 × 8 blocks", "Divide image components into small blocks for transform processing."),
                    ("04", "DCT", "Transform spatial pixel values into frequency coefficients."),
                    ("05", "Quantization", "Reduce coefficient precision according to the selected JPEG quality."),
                    ("06", "Entropy coding", "Encode the remaining coefficient data into a compact JPEG bitstream."),
                ]
                for number, title, description in pipeline:
                    st.markdown(
                        f"""
                        <div class="soft-card" style="margin-bottom:10px;">
                            <span class="step-pill">STEP {number}</span>
                            <div style="color:#F3F5FF;font-weight:800;margin-top:8px;">{title}</div>
                            <div style="color:#9EACC7;font-size:.82rem;margin-top:4px;">{description}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                st.info(
                    "The pipeline above explains the JPEG stages. Pillow/libjpeg performs the internal "
                    "DCT, quantization, and bitstream generation; this app does not expose every internal "
                    "8×8 coefficient matrix."
                )

        with tab_metrics:
            if method == "Lossless · Huffman":
                st.markdown("#### Huffman coding statistics")
                stat_data = {
                    "Metric": [
                        "Raw pixel data",
                        "Encoded payload",
                        "Complete .huffimg package",
                        "Encoded bit length",
                        "Unique byte symbols",
                        "Average bits per symbol",
                        "Raw data / payload ratio",
                        "Decoding verification",
                    ],
                    "Value": [
                        format_bytes(details["raw_pixel_bytes"]),
                        format_bytes(details["payload_bytes"]),
                        format_bytes(details["package_bytes"]),
                        f"{details['bit_length']:,} bits",
                        f"{details['unique_symbols']:,}",
                        f"{details['average_bits_per_symbol']:.4f} bits",
                        f"{details['raw_payload_ratio']:.4f}:1",
                        "PASS — byte-for-byte identical" if details["verified_identical"] else "FAILED",
                    ],
                }
                st.dataframe(pd.DataFrame(stat_data), use_container_width=True, hide_index=True)
                st.markdown("#### How to interpret the result")
                st.write(
                    "Huffman assigns shorter bit codes to more frequent byte symbols and longer codes "
                    "to less frequent symbols. The raw-pixel/payload ratio compares the uncompressed "
                    "RGBA bytes with the encoded bitstream. The complete .huffimg file also contains "
                    "metadata and the code table."
                )
            else:
                st.markdown("#### JPEG quality evaluation")
                st.dataframe(
                    pd.DataFrame([
                        {"Metric": "JPEG quality setting", "Value": f"{details['quality']} / 95"},
                        {"Metric": "MSE", "Value": f"{details['mse']:.6f}"},
                        {"Metric": "PSNR", "Value": f"{details['psnr']:.4f} dB"},
                        {"Metric": "Chroma subsampling", "Value": details["subsampling"]},
                        {"Metric": "Image dimensions", "Value": f"{details['width']} × {details['height']}"},
                        {"Metric": "File-size change", "Value": f"{file_metrics['saving_percent']:.2f}%"},
                        {"Metric": "Input/output ratio", "Value": f"{file_metrics['ratio']:.4f}:1"},
                    ]),
                    use_container_width=True,
                    hide_index=True,
                )
                st.write(
                    "MSE measures the average squared pixel difference between the original and "
                    "reconstructed image. PSNR expresses reconstruction quality in decibels; a higher "
                    "PSNR generally indicates lower pixel distortion."
                )

    elif result is not None and result.get("digest") != input_digest:
        st.info("The uploaded image has changed. Click **Compress image** to generate a new result.")

else:
    st.markdown(
        """
        <div class="soft-card" style="text-align:center;padding:2.1rem 1rem;margin-top:.5rem;">
            <div style="font-size:2.1rem;">✦</div>
            <div style="color:#F2F5FF;font-size:1.05rem;font-weight:800;margin:.5rem 0;">
                Your compression workspace is ready
            </div>
            <div style="color:#96A5C1;font-size:.84rem;">
                Upload an image above to begin the compression experiment.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("---")
st.markdown(
    """
    <div style="display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;color:#71819F;font-size:.72rem;">
        <span>PIXELLAB · IMAGE COMPRESSION STUDIO</span>
        <span>Huffman Coding · JPEG · MSE · PSNR</span>
    </div>
    """,
    unsafe_allow_html=True,
)
