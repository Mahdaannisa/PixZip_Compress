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
    page_title="PixZip Compress | Image Compression System",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

MAX_HUFFMAN_PIXELS = 4_000_000
SUPPORTED_TYPES = ["png", "jpg", "jpeg", "jfif", "webp", "bmp", "tif", "tiff"]


# ============================================================
# CUSTOM STYLING  (soft vintage: cream paper, warm ink, terracotta accent)
# ============================================================
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Fraunces:opsz,wght@9..144,500;9..144,600;9..144,700&family=Manrope:wght@400;500;600;700;800&display=swap');

    :root {
        --bg: #F6F0E4;          /* cream paper */
        --panel: #FFFCF6;       /* card */
        --panel-2: #F1E8D6;     /* sidebar / inset */
        --line: #DACBB0;        /* soft border */
        --muted: #6B5C4B;       /* faded ink (AA on cream) */
        --text: #3D3329;        /* warm ink */
        --accent: #A55A41;      /* dusty terracotta */
        --accent-dark: #8A4A33;
        --accent-soft: #F0DDCC;
        --sage: #8E9C7C;
        --sage-soft: #E6EADB;
        --mustard: #C9A55C;
    }

    html, body, [class*="css"] { font-family: 'Manrope', sans-serif; }

    .stApp, [data-testid="stAppViewContainer"], [data-testid="stMain"] { background: var(--bg); color: var(--text); }

    /* body text + captions: no faded opacity */
    .stMarkdown p, .stMarkdown li, label, [data-testid="stWidgetLabel"] p { color: var(--text); }
    [data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color: var(--muted) !important; opacity: 1 !important; font-size: .85rem; line-height: 1.6; }

    [data-testid="stHeader"] { background: transparent; }

    [data-testid="stSidebar"] {
        background: var(--panel-2);
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] > div:first-child { padding-top: 1.3rem; }

    .block-container { max-width: 1160px; padding-top: 2rem; padding-bottom: 4rem; }

    h1, h2, h3, h4 { font-family: 'Fraunces', serif; letter-spacing: -.02em; color: var(--text); font-weight: 600; }
    h4 { font-size: 1.2rem !important; }
    [data-testid="stMain"] h4 { margin-top: 2.2rem !important; padding-bottom: .45rem; border-bottom: 1px solid var(--line); }

    /* ---------- brand ---------- */
    .brand-lockup { display: flex; align-items: center; gap: 10px; margin: 0 0 1.5rem 0; }
    .brand-mark {
        width: 38px; height: 38px; border-radius: 10px;
        display: flex; align-items: center; justify-content: center;
        background: var(--accent); color: #FFF8EE;
        font-family: 'Fraunces', serif; font-size: 20px; font-weight: 700;
    }
    .brand-name { color: var(--text); font-size: 1.05rem; font-weight: 800; letter-spacing: .12em; }
    .brand-sub  { color: var(--muted); font-size: .64rem; letter-spacing: .16em; margin-top: -2px; }

    /* ---------- hero (flat, no gradient) ---------- */
    .hero {
        padding: 2rem 2.2rem; margin-bottom: 1.5rem;
        border: 1px solid var(--line); border-radius: 18px;
        background: var(--panel);
    }
    .hero-kicker { color: var(--accent-dark); font-size: .7rem; font-weight: 800; letter-spacing: .18em; text-transform: uppercase; margin-bottom: .75rem; }
    .hero-title {
        color: var(--text); font-family: 'Fraunces', serif;
        font-size: clamp(2rem, 4vw, 3.1rem); line-height: 1.1; font-weight: 600;
        letter-spacing: -.03em; max-width: 780px;
    }
    .hero-title span { color: var(--accent); font-style: italic; }
    .hero-copy { color: var(--muted); font-size: .97rem; line-height: 1.7; max-width: 690px; margin-top: .9rem; }
    .hero-chip-row { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 1.3rem; }
    .hero-chip {
        padding: 5px 12px; border: 1px solid var(--line); border-radius: 999px;
        color: var(--accent-dark); background: var(--panel-2); font-size: .72rem; font-weight: 700;
    }

    .section-eyebrow { color: var(--accent-dark); font-size: .68rem; font-weight: 800; letter-spacing: .17em; text-transform: uppercase; margin-bottom: .35rem; }
    .section-title   { color: var(--text); font-family: 'Fraunces', serif; font-size: 1.4rem; font-weight: 600; letter-spacing: -.02em; margin-bottom: .2rem; }
    .section-copy    { color: var(--muted); font-size: .92rem; line-height: 1.6; margin-bottom: 1rem; }

    /* ---------- surfaces ---------- */
    .soft-card {
        background: var(--panel); border: 1px solid var(--line);
        border-radius: 14px; padding: 1.05rem 1.15rem;
    }

    .metric-card {
        min-height: 112px; padding: 1rem 1.1rem;
        border-radius: 14px; border: 1px solid var(--line); background: var(--panel);
    }
    .metric-label { color: var(--muted); font-size: .72rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase; }
    .metric-value { color: var(--text); font-family: 'Fraunces', serif; font-size: 1.7rem; line-height: 1.25; font-weight: 600; letter-spacing: -.02em; margin-top: .4rem; }
    .metric-note  { color: var(--muted); font-size: .78rem; margin-top: .25rem; }

    .method-card {
        border-radius: 14px; padding: 1rem 1.1rem; min-height: 120px;
        border: 1px solid var(--line); background: var(--panel);
    }
    .method-card.lossless { background: var(--accent-soft); border-color: #E6CDBB; }
    .method-card.lossy    { background: var(--sage-soft);   border-color: #D3DAC3; }
    .method-title { color: var(--text); font-size: 1.03rem; font-weight: 800; margin: .3rem 0; }
    .method-sub   { color: var(--muted); font-size: .82rem; line-height: 1.5; }

    .step-pill {
        display: inline-block; padding: 3px 9px; border-radius: 999px;
        background: var(--accent-soft); color: var(--accent-dark);
        font-size: .66rem; font-weight: 800; letter-spacing: .06em;
    }

    .code-preview {
        font-family: 'DM Mono', monospace; color: #6B4636;
        background: var(--panel-2); border: 1px solid var(--line);
        border-radius: 10px; padding: 1rem; line-height: 1.8;
        overflow-wrap: anywhere; font-size: .76rem;
    }

    .tiny-muted { color: var(--muted); font-size: .8rem; line-height: 1.8; }
    .tiny-muted b { color: var(--text); }

    /* ---------- widgets ---------- */
    .stButton > button {
        border: 0 !important; border-radius: 10px !important;
        background: var(--accent) !important; color: #FFFDF8 !important;
        font-weight: 700 !important; padding: .68rem 1.1rem !important;
        box-shadow: none; transition: background .15s ease;
    }
    .stButton > button:hover { background: var(--accent-dark) !important; }
    .stButton > button p { color: #FFFDF8 !important; }

    .stDownloadButton > button {
        border-radius: 10px !important; border: 1px solid var(--line) !important;
        background: var(--panel) !important; color: var(--text) !important;
        font-weight: 700 !important; box-shadow: none;
    }
    .stDownloadButton > button:hover { border-color: var(--accent) !important; color: var(--accent-dark) !important; }

    [data-testid="stFileUploader"] section {
        border: 1px dashed #CDBFA6; border-radius: 14px; background: var(--panel-2);
    }

    [data-testid="stMetric"] { background: var(--panel); border: 1px solid var(--line); border-radius: 12px; padding: .85rem 1rem; }
    [data-testid="stMetricLabel"] { color: var(--muted) !important; }
    [data-testid="stMetricValue"] { color: var(--text) !important; }

    [data-testid="stTabs"] button { font-weight: 700; color: var(--muted); }
    [data-testid="stTabs"] [role="tablist"] { border-bottom: 1px solid var(--line); }

    [data-testid="stDataFrame"] { border: 1px solid var(--line); border-radius: 12px; overflow: hidden; background: var(--panel); }

    [data-testid="stAlert"] { background: #F3EAD6 !important; border: 1px solid #E0D1B2; border-radius: 12px; margin-top: .7rem; }
    [data-testid="stAlert"] p, [data-testid="stAlert"] div { color: var(--text) !important; }
    [data-testid="stTabs"] [aria-selected="true"] { color: var(--accent); }

    [data-testid="stVerticalBlockBorderWrapper"]:has(> div > [data-testid="stVerticalBlock"] .section-eyebrow) { border-color: var(--line); background: var(--panel); border-radius: 14px; }

    [data-testid="stExpander"] { border: 1px solid var(--line); border-radius: 12px; background: var(--panel); }

    hr { border-color: var(--line); }

    /* ---------- theme-proofing: tetap terang walau config.toml / mode gelap browser tidak terbaca ---------- */
    :root, html, body { color-scheme: light !important; }

    /* semua heading (termasuk "About this project") */
    h1, h2, h3, h4, h5, h6,
    [data-testid="stHeading"], [data-testid="stHeading"] *,
    [data-testid="stSidebar"] :is(h1, h2, h3, h4, h5, h6) { color: var(--text) !important; }

    /* teks sidebar & label widget */
    [data-testid="stSidebar"] :is(p, li, label, span, small) { color: var(--text); }
    [data-testid="stSidebar"] [data-testid="stCaptionContainer"] * { color: var(--muted) !important; }
    [data-testid="stWidgetLabel"] *, [data-testid="stRadio"] label * { color: var(--text) !important; }

    /* file uploader: kotak, teks bantuan, tombol Upload */
    [data-testid="stFileUploaderDropzone"] {
        background: var(--panel-2) !important; border: 1px dashed #CDBFA6 !important; border-radius: 14px !important;
    }
    [data-testid="stFileUploader"] :is(small, span, p, div, svg) { color: var(--muted) !important; }
    [data-testid="stFileUploader"] button,
    [data-testid="stFileUploader"] [data-testid="stBaseButton-secondary"] {
        background: var(--accent) !important; border: 0 !important; border-radius: 10px !important;
        color: #FFFDF8 !important; font-weight: 700 !important;
    }
    [data-testid="stFileUploader"] button:hover { background: var(--accent-dark) !important; }
    [data-testid="stFileUploader"] button * { color: #FFFDF8 !important; fill: #FFFDF8 !important; }

    /* tombol bantuan (?) dan tooltip */
    [data-testid="stTooltipIcon"] * { color: var(--muted) !important; }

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
        raise ValueError("File tidak dapat dibaca sebagai gambar. Coba PNG, JPG/JPEG/JFIF, WEBP, BMP, atau TIFF.") from exc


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


def prepare_huffman_image(image: Image.Image) -> Image.Image:
    """Normalize image while preserving transparency and avoiding an unnecessary alpha channel."""
    image = ImageOps.exif_transpose(image)
    has_alpha = "A" in image.getbands() or "transparency" in image.info
    return image.convert("RGBA" if has_alpha else "RGB")


def horizontal_delta_encode(raw_data: bytes, width: int, height: int, channels: int) -> bytes:
    """Predict each pixel channel from the pixel immediately to its left."""
    pixels = np.frombuffer(raw_data, dtype=np.uint8).reshape(height, width, channels)
    residuals = np.empty_like(pixels)
    residuals[:, 0, :] = pixels[:, 0, :]
    if width > 1:
        residuals[:, 1:, :] = (
            pixels[:, 1:, :].astype(np.int16)
            - pixels[:, :-1, :].astype(np.int16)
        ) % 256
    return residuals.tobytes()


def horizontal_delta_decode(residual_data: bytes, width: int, height: int, channels: int) -> bytes:
    """Reverse horizontal prediction using cumulative sums modulo 256."""
    residuals = np.frombuffer(
        residual_data, dtype=np.uint8
    ).reshape(height, width, channels).astype(np.uint32)
    pixels = np.cumsum(residuals, axis=1, dtype=np.uint32) & 0xFF
    return pixels.astype(np.uint8).tobytes()


def huffman_compress_image(image: Image.Image, original_name: str):
    if image.width * image.height > MAX_HUFFMAN_PIXELS:
        raise ValueError(
            f"Gambar berukuran {image.width * image.height:,} piksel. "
            f"Untuk menjaga proses Huffman tetap responsif, gunakan gambar maksimal "
            f"{MAX_HUFFMAN_PIXELS:,} piksel."
        )

    normalized = prepare_huffman_image(image)
    width, height = normalized.size
    mode = normalized.mode
    channels = len(normalized.getbands())
    raw_data = normalized.tobytes()

    # Predictor mengurangi redundansi antar-piksel sebelum entropy coding.
    encoded_data = horizontal_delta_encode(raw_data, width, height, channels)

    root, frequencies, merge_steps = build_huffman_tree(encoded_data)
    codes = build_huffman_codes(root)
    payload, bit_length = huffman_encode_bytes(encoded_data, codes)

    metadata = {
        "format": "PIXZIP COMPRESS_HUFFMAN",
        "version": 2,
        "algorithm": "Horizontal Delta + Huffman Coding",
        "transform": "horizontal-delta-v1",
        "width": width,
        "height": height,
        "mode": mode,
        "channels": channels,
        "raw_length": len(raw_data),
        "encoded_length": len(encoded_data),
        "bit_length": bit_length,
        "original_name": original_name,
        "codes": {str(symbol): code for symbol, code in codes.items()},
    }
    metadata_bytes = json.dumps(metadata, separators=(",", ":")).encode("utf-8")

    # Custom file: magic(4) + metadata length(4) + JSON metadata + encoded payload.
    compressed_file = (
        b"PHUF"
        + struct.pack(">I", len(metadata_bytes))
        + metadata_bytes
        + payload
    )

    decoded_encoded = huffman_decode_bytes(
        payload,
        metadata["codes"],
        bit_length,
        len(encoded_data),
    )
    decoded_data = horizontal_delta_decode(
        decoded_encoded, width, height, channels
    )
    reconstructed = Image.frombytes(mode, normalized.size, decoded_data)

    if decoded_data != raw_data:
        raise ValueError(
            "Verifikasi lossless gagal: data hasil decoding berbeda dari data piksel awal."
        )

    code_rows = []
    for symbol, frequency in frequencies.most_common():
        code = codes[symbol]
        code_rows.append({
            "Byte value": symbol,
            "Frequency": frequency,
            "Probability (%)": round(frequency / len(encoded_data) * 100, 5),
            "Huffman code": code,
            "Code length (bits)": len(code),
        })

    sample_symbols = encoded_data[:40]
    sample_bitstream = "".join(codes[symbol] for symbol in sample_symbols)
    full_bitstream_preview = "".join(
        codes[symbol] for symbol in encoded_data[:160]
    )

    details = {
        "raw_pixel_bytes": len(raw_data),
        "preprocessed_bytes": len(encoded_data),
        "payload_bytes": len(payload),
        "package_bytes": len(compressed_file),
        "bit_length": bit_length,
        "unique_symbols": len(frequencies),
        "average_bits_per_symbol": bit_length / len(encoded_data),
        "raw_payload_ratio": len(raw_data) / max(1, len(payload)),
        "preprocessed_payload_ratio": len(encoded_data) / max(1, len(payload)),
        "verified_identical": decoded_data == raw_data,
        "transform": metadata["transform"],
        "mode": mode,
        "frequency_rows": code_rows,
        "merge_steps": merge_steps,
        "codes": codes,
        "sample_bitstream": sample_bitstream,
        "bitstream_preview": full_bitstream_preview,
        "root": root,
        "pixel_array": np.asarray(normalized, dtype=np.uint8),
    }

    return compressed_file, reconstructed, details

def huffman_decompress_file(file_bytes: bytes):
    if file_bytes[:4] != b"PHUF":
        raise ValueError("File bukan file PixZip Compress Huffman yang valid.")
    if len(file_bytes) < 8:
        raise ValueError("File Huffman tidak lengkap.")

    metadata_length = struct.unpack(">I", file_bytes[4:8])[0]
    metadata_start = 8
    metadata_end = metadata_start + metadata_length
    if metadata_end > len(file_bytes):
        raise ValueError("Metadata file Huffman tidak lengkap.")

    metadata = json.loads(file_bytes[metadata_start:metadata_end].decode("utf-8"))
    payload = file_bytes[metadata_end:]

    version = metadata.get("version", 1)
    decoded = huffman_decode_bytes(
        payload,
        metadata["codes"],
        metadata["bit_length"],
        metadata.get("encoded_length", metadata["raw_length"]),
    )

    if version >= 2 and metadata.get("transform") == "horizontal-delta-v1":
        decoded_data = horizontal_delta_decode(
            decoded,
            metadata["width"],
            metadata["height"],
            metadata["channels"],
        )
    else:
        # Backward compatibility for older PixZip PHUF version 1 files.
        decoded_data = decoded

    if len(decoded_data) != metadata["raw_length"]:
        raise ValueError("Panjang data hasil decoding tidak sesuai metadata.")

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
        line=dict(color="rgba(140,124,104,.5)", width=1.2),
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
        textfont=dict(size=9, color="#3D3329"),
        marker=dict(
            size=17,
            color=[
                "#A55A41" if "Σ" in label else "#7D8D6A"
                for label in node_text
            ],
            line=dict(width=1, color="#F6F0E4"),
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
            font=dict(size=10, color="#8A4A33"),
            bgcolor="rgba(255,252,246,.92)",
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
        progressive=True,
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


def jpeg_compress_adaptive(image: Image.Image, requested_quality: int, original_size: int):
    """Try the requested quality first, then lower qualities until output is smaller."""
    requested_quality = max(10, min(95, int(requested_quality)))
    qualities = []
    quality = requested_quality
    while quality >= 10:
        qualities.append(quality)
        quality -= 5
    if 10 not in qualities:
        qualities.append(10)

    attempts = []
    smallest_candidate = None

    for quality in qualities:
        candidate_bytes, reconstructed, details = jpeg_compress_image(image, quality)
        attempts.append({"quality": quality, "size": len(candidate_bytes)})

        if smallest_candidate is None or len(candidate_bytes) < len(smallest_candidate[0]):
            smallest_candidate = (candidate_bytes, reconstructed, details)

        # The first smaller result is the highest quality that meets the size target.
        if len(candidate_bytes) < original_size:
            details.update({
                "requested_quality": requested_quality,
                "attempted_qualities": [item["quality"] for item in attempts],
                "attempt_log": attempts.copy(),
                "auto_adjusted": quality != requested_quality,
                "candidate_selected": True,
            })
            return candidate_bytes, reconstructed, details

    candidate_bytes, reconstructed, details = smallest_candidate
    details.update({
        "requested_quality": requested_quality,
        "attempted_qualities": [item["quality"] for item in attempts],
        "attempt_log": attempts.copy(),
        "auto_adjusted": details["quality"] != requested_quality,
        "candidate_selected": False,
    })
    return candidate_bytes, reconstructed, details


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
        'dianalisis frekuensinya, diubah menjadi kode Huffman, lalu direkonstruksi kembali menjadi gambar semula.</div>',
        unsafe_allow_html=True,
    )

    pixel_array = details["pixel_array"]
    raw_h, raw_w, channels = pixel_array.shape

    st.markdown("#### 01 · Pixel representation")
    st.caption(
        f"Gambar dinormalisasi menjadi matriks {details['mode']} berukuran "
        f"{raw_h} × {raw_w} × {channels}. Setelah itu, prediksi horizontal diterapkan "
        "pada setiap kanal agar redundansi lokal berkurang sebelum byte residual "
        "dianalisis menggunakan Huffman Coding."
    )

    sample_h = min(6, raw_h)
    sample_w = min(6, raw_w)
    sample_rows = []
    channel_names = ["R", "G", "B", "A"][:channels]
    for y in range(sample_h):
        for x in range(sample_w):
            values = [int(v) for v in pixel_array[y, x]]
            row = {"Coordinate": f"({x}, {y})"}
            row.update({name: value for name, value in zip(channel_names, values)})
            sample_rows.append(row)
    st.dataframe(pd.DataFrame(sample_rows), use_container_width=True, hide_index=True)
    st.caption("Contoh 6 × 6 piksel pertama. Tabel ini hanya sampel tampilan piksel; frekuensi Huffman dihitung dari seluruh byte residual hasil prediksi horizontal.")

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
                colorscale=[[0, "#DDAE98"], [1, "#A55A41"]],
            ),
        ))
        fig.update_layout(
            title="20 most frequent byte symbols",
            height=300,
            margin=dict(l=10, r=10, t=45, b=10),
            paper_bgcolor="rgba(0,0,0,0)",
            plot_bgcolor="rgba(0,0,0,0)",
            font_color="#3D3329",
            xaxis_title="Frequency",
            yaxis_title="Byte value",
        )
        st.plotly_chart(fig, use_container_width=True)

    st.markdown("#### 03 · Huffman tree construction")
    merge_df = pd.DataFrame(details["merge_steps"])
    st.caption(
        f"Sebanyak {len(merge_df):,} proses penggabungan dilakukan. "
        "Pada setiap langkah, dua node dengan frekuensi paling kecil dipilih, kemudian digabung menjadi satu node baru. Proses ini diulang sampai tersisa satu root tree."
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
            st.caption("Node terracotta menunjukkan hasil penggabungan, sedangkan node hijau sage menunjukkan simbol byte asli. Cabang bernilai 0 dan 1 inilah yang membentuk kode Huffman untuk setiap simbol.")
    else:
        st.info(
            f"Gambar ini memiliki {unique_symbols} simbol byte unik. "
            "Karena jumlahnya cukup banyak, visualisasi pohon lengkap disembunyikan agar tidak terlalu padat. "
            "Namun, langkah penggabungan node dan tabel kode Huffman tetap ditampilkan."
        )

    st.markdown("#### 04 · Huffman code table")
    st.caption("Simbol yang lebih sering muncul biasanya memperoleh kode yang lebih pendek, sedangkan simbol yang jarang muncul memperoleh kode yang lebih panjang.")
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
        "Bagian ini menunjukkan contoh bagaimana simbol byte diganti menjadi deretan bit biner berdasarkan tabel kode Huffman. "
        "Bitstream lengkap inilah yang kemudian digunakan untuk membentuk file kompresi."
    )
    st.markdown(
        f'<div class="code-preview">{details["bitstream_preview"][:900]}'
        f'{"..." if len(details["bitstream_preview"]) > 900 else ""}</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        f"Total bit untuk seluruh gambar: {details['bit_length']:,} bit · "
        f"Rata-rata panjang kode adalah {details['average_bits_per_symbol']:.3f} bit per simbol."
    )

    st.markdown("#### 06 · Decoding & reconstruction")
    if details["verified_identical"]:
        st.success(
            "Verifikasi berhasil: seluruh byte hasil decoding identik dengan data piksel sebelum proses encoding, sehingga kompresi ini benar-benar bersifat lossless."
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
                <div class="brand-name">PIXZIP COMPRESS</div>
                <div class="brand-sub">IMAGE COMPRESSION SYSTEM</div>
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
        "PixZip Compress menerapkan Huffman Coding untuk kompresi lossless "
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
    st.caption("Built for image coding, compression experiments, and project demos.")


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
        "Exact pixel reconstruction using horizontal prediction and Huffman variable-length coding."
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
    help="Supported formats: PNG, JPG, JPEG, JFIF, WEBP, BMP, TIFF.",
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
        st.error("Image is too large for this demo. Use an image below 30 megapixels.")
        st.stop()

    info_col, preview_col = st.columns([1, 1.35], gap="large")
    with info_col:
        with st.container(border=True):
            st.markdown('<div class="section-eyebrow">Image details</div>', unsafe_allow_html=True)
            st.markdown(f"**{uploaded_file.name}**")
            st.write(f"Resolution: `{original_image.width:,} × {original_image.height:,}`")
            st.write(f"Format: `{original_image.format or uploaded_file.type}`")
            st.write(f"Color mode: `{original_image.mode}`")
            st.write(f"File size: `{format_bytes(original_size)}`")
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
            st.caption(
                "Huffman uses RGB/RGBA pixels with horizontal prediction. "
                "The original file is kept if the Huffman package is not smaller."
            )
        else:
            st.caption(
                f"Requested JPEG quality: {jpeg_quality}. If needed, the app tests lower "
                "quality values to find a smaller file; otherwise it keeps the original."
            )

    if run_compression:
        try:
            with st.spinner("Encoding image and comparing output sizes..."):
                if method == "Lossless · Huffman":
                    candidate_bytes, reconstructed_image, details = huffman_compress_image(
                        original_image,
                        uploaded_file.name,
                    )
                    candidate_selected = len(candidate_bytes) < original_size
                    if candidate_selected:
                        final_bytes = candidate_bytes
                        final_name = f"{Path(uploaded_file.name).stem}_huffman.huffimg"
                        final_mime = "application/octet-stream"
                        final_image = reconstructed_image
                    else:
                        final_bytes = input_bytes
                        final_name = uploaded_file.name
                        final_mime = uploaded_file.type or "application/octet-stream"
                        final_image = original_image.copy()

                    preview_buffer = io.BytesIO()
                    reconstructed_image.save(preview_buffer, format="PNG")
                    result = {
                        "digest": input_digest,
                        "method": method,
                        "requested_quality": None,
                        "candidate_bytes": candidate_bytes,
                        "candidate_name": f"{Path(uploaded_file.name).stem}_huffman_candidate.huffimg",
                        "candidate_mime": "application/octet-stream",
                        "candidate_selected": candidate_selected,
                        "final_bytes": final_bytes,
                        "final_name": final_name,
                        "final_mime": final_mime,
                        "reconstructed_image": final_image,
                        "preview_bytes": preview_buffer.getvalue(),
                        "output_name": final_name,
                        "details": details,
                        "original_size": original_size,
                    }
                else:
                    candidate_bytes, candidate_image, details = jpeg_compress_adaptive(
                        original_image,
                        jpeg_quality,
                        original_size,
                    )
                    candidate_selected = len(candidate_bytes) < original_size
                    if candidate_selected:
                        final_bytes = candidate_bytes
                        final_name = f"{Path(uploaded_file.name).stem}_compressed.jpg"
                        final_mime = "image/jpeg"
                        final_image = candidate_image
                    else:
                        final_bytes = input_bytes
                        final_name = uploaded_file.name
                        final_mime = uploaded_file.type or "application/octet-stream"
                        final_image = original_image.copy()

                    preview_buffer = io.BytesIO()
                    final_image.save(preview_buffer, format="PNG")
                    result = {
                        "digest": input_digest,
                        "method": method,
                        "requested_quality": int(jpeg_quality),
                        "candidate_bytes": candidate_bytes,
                        "candidate_name": f"{Path(uploaded_file.name).stem}_jpeg_candidate.jpg",
                        "candidate_mime": "image/jpeg",
                        "candidate_selected": candidate_selected,
                        "final_bytes": final_bytes,
                        "final_name": final_name,
                        "final_mime": final_mime,
                        "reconstructed_image": final_image,
                        "preview_bytes": preview_buffer.getvalue(),
                        "output_name": final_name,
                        "details": details,
                        "original_size": original_size,
                    }

                st.session_state["pixzip_result"] = result

        except Exception as error:
            st.error(f"Compression failed: {error}")

    result = st.session_state.get("pixzip_result")
    result_matches = (
        result is not None
        and result.get("digest") == input_digest
        and result.get("method") == method
        and result.get("requested_quality") == (
            int(jpeg_quality) if method == "Lossy · JPEG" else None
        )
    )

    if result_matches:
        candidate_bytes = result["candidate_bytes"]
        final_bytes = result["final_bytes"]
        reconstructed_image = result["reconstructed_image"]
        details = result["details"]

        candidate_size = len(candidate_bytes)
        final_size = len(final_bytes)
        candidate_metrics = calculate_file_metrics(original_size, candidate_size)
        final_metrics = calculate_file_metrics(original_size, final_size)

        st.markdown("---")
        st.markdown('<div class="section-eyebrow">COMPRESSION REPORT</div>', unsafe_allow_html=True)
        st.markdown('<div class="section-title">Your image, processed.</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="section-copy">The algorithm candidate and the actual download are '
            'reported separately. The final download is never larger than the uploaded file.</div>',
            unsafe_allow_html=True,
        )

        if method == "Lossless · Huffman":
            metric_cols = st.columns(4, gap="medium")
            with metric_cols[0]:
                metric_card("Original upload", format_bytes(original_size), "Input file")
            with metric_cols[1]:
                metric_card("Huffman candidate", format_bytes(candidate_size), "Custom .huffimg")
            with metric_cols[2]:
                metric_card("Final download", format_bytes(final_size), "Selected output")
            with metric_cols[3]:
                metric_card("Raw → payload", f"{details['raw_payload_ratio']:.2f}:1", "Pixel bytes / bitstream")

            if result["candidate_selected"]:
                st.success(
                    f"Huffman package selected. It is {final_metrics['saving_percent']:.2f}% "
                    "smaller than the uploaded file."
                )
            else:
                st.warning(
                    f"The Huffman candidate is {abs(candidate_metrics['saving_percent']):.2f}% "
                    "larger than the uploaded file. The original file is therefore kept as the "
                    "final download (0% size increase). The raw-to-payload ratio measures the "
                    "pixel-data coding result, not the comparison with the already-compressed input."
                )

        else:
            metric_cols = st.columns(4, gap="medium")
            with metric_cols[0]:
                metric_card("Original upload", format_bytes(original_size), "Input file")
            with metric_cols[1]:
                metric_card("JPEG candidate", format_bytes(candidate_size), "Encoded .jpg")
            with metric_cols[2]:
                metric_card("Final download", format_bytes(final_size), "Selected output")
            with metric_cols[3]:
                metric_card("Candidate PSNR", f"{details['psnr']:.2f} dB", f"Effective quality: {details['quality']}")

            if result["candidate_selected"]:
                if details["auto_adjusted"]:
                    st.success(
                        f"JPEG candidate selected at quality {details['quality']} "
                        f"(requested {details['requested_quality']}). Lower quality was tested "
                        "to find the highest-quality output smaller than the input."
                    )
                else:
                    st.success(
                        f"JPEG reduced the uploaded file size by {final_metrics['saving_percent']:.2f}% "
                        f"at quality {details['quality']}."
                    )
            else:
                st.warning(
                    "No tested JPEG quality produced a file smaller than the upload. "
                    "The original file is kept as the final download."
                )

        tab_results, tab_process, tab_metrics = st.tabs(
            ["✦ Results & Download", "⌘ Coding Process", "◫ Metrics & Explanation"]
        )

        with tab_results:
            show_image_comparison(
                original_image,
                reconstructed_image,
                "Original image",
                "Final output",
            )

            st.markdown("#### Download your output")
            download_col_1, download_col_2 = st.columns(2, gap="medium")
            with download_col_1:
                st.download_button(
                    "⬇ Download final output",
                    data=final_bytes,
                    file_name=result["final_name"],
                    mime=result["final_mime"],
                    use_container_width=True,
                    key="download_final_output",
                )
            with download_col_2:
                st.download_button(
                    "⬇ Download algorithm candidate",
                    data=candidate_bytes,
                    file_name=result["candidate_name"],
                    mime=result["candidate_mime"],
                    use_container_width=True,
                    key="download_algorithm_candidate",
                )

            if method == "Lossless · Huffman":
                st.download_button(
                    "⬇ Download reconstructed PNG",
                    data=result["preview_bytes"],
                    file_name=f"{Path(uploaded_file.name).stem}_reconstructed.png",
                    mime="image/png",
                    use_container_width=True,
                    key="download_reconstructed_png",
                )
                st.caption(
                    "The .huffimg candidate is a custom lossless container. If it is larger "
                    "than the source, the final download preserves the original file. The "
                    "reconstructed PNG is provided for visual verification."
                )
            else:
                st.caption(
                    "The JPEG candidate is available separately for inspection. The final "
                    "download uses it only when it is smaller than the uploaded file."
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
                            <div style="color:#3D3329;font-weight:800;margin-top:8px;">{title}</div>
                            <div style="color:#6B5C4B;font-size:.86rem;margin-top:4px;">{description}</div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                st.info(
                    "Pillow/libjpeg performs the internal DCT, quantization, and bitstream generation. "
                    "The app reports the effective quality selected by the adaptive size check."
                )

        with tab_metrics:
            if method == "Lossless · Huffman":
                st.markdown("#### Huffman coding statistics")
                stat_data = {
                    "Metric": [
                        "Raw pixel data",
                        "Horizontal-delta data",
                        "Encoded payload",
                        "Complete Huffman candidate",
                        "Final downloaded file",
                        "Encoded bit length",
                        "Unique byte symbols",
                        "Average bits per symbol",
                        "Raw data / payload ratio",
                        "Horizontal prediction",
                        "Decoding verification",
                    ],
                    "Value": [
                        format_bytes(details["raw_pixel_bytes"]),
                        format_bytes(details["preprocessed_bytes"]),
                        format_bytes(details["payload_bytes"]),
                        format_bytes(details["package_bytes"]),
                        format_bytes(final_size),
                        f"{details['bit_length']:,} bits",
                        f"{details['unique_symbols']:,}",
                        f"{details['average_bits_per_symbol']:.4f} bits",
                        f"{details['raw_payload_ratio']:.4f}:1",
                        "Left-neighbour delta per channel",
                        "PASS — pixel bytes reconstructed identically" if details["verified_identical"] else "FAILED",
                    ],
                }
                st.dataframe(pd.DataFrame(stat_data), use_container_width=True, hide_index=True)
                st.markdown("#### How to interpret the result")
                st.write(
                    "Aplikasi ini terlebih dahulu menerapkan horizontal prediction untuk mengurangi redundansi lokal antar piksel. "
                    "Setelah itu, Huffman Coding memberikan kode yang lebih pendek untuk simbol residual-byte yang lebih sering muncul, dan kode yang lebih panjang untuk simbol yang lebih jarang muncul. "
                    "File kandidat Huffman juga memuat metadata selain payload hasil pengodean. Karena PNG, JPEG, atau JFIF biasanya sudah terkompresi sebelumnya, ukuran kandidat Huffman masih bisa lebih besar dari file asli. Jika hal itu terjadi, maka file asli akan dipertahankan sebagai final download."
                )
            else:
                st.markdown("#### JPEG quality evaluation")
                st.dataframe(
                    pd.DataFrame([
                        {"Metric": "Requested JPEG quality", "Value": f"{details['requested_quality']} / 95"},
                        {"Metric": "Effective JPEG quality", "Value": f"{details['quality']} / 95"},
                        {"Metric": "Qualities tested", "Value": ", ".join(map(str, details["attempted_qualities"]))},
                        {"Metric": "JPEG candidate size", "Value": format_bytes(candidate_size)},
                        {"Metric": "Final output size", "Value": format_bytes(final_size)},
                        {"Metric": "MSE (candidate)", "Value": f"{details['mse']:.6f}"},
                        {"Metric": "PSNR (candidate)", "Value": f"{details['psnr']:.4f} dB"},
                        {"Metric": "Chroma subsampling", "Value": details["subsampling"]},
                        {"Metric": "File-size saving (final)", "Value": f"{final_metrics['saving_percent']:.2f}%"},
                        {"Metric": "Input/output ratio (final)", "Value": f"{final_metrics['ratio']:.4f}:1"},
                    ]),
                    use_container_width=True,
                    hide_index=True,
                )
                st.write(
                    "MSE measures average squared pixel difference. PSNR expresses reconstruction "
                    "quality in decibels; a higher PSNR generally indicates lower distortion. "
                    "If no tested JPEG candidate is smaller, the original is kept and final distortion is zero."
                )

    elif result is not None and result.get("digest") != input_digest:
        st.info("The uploaded image has changed. Click **Compress image** to generate a new result.")

else:
    st.markdown(
        """
        <div class="soft-card" style="text-align:center;padding:2.1rem 1rem;margin-top:.5rem;">
            <div style="font-size:2.1rem;">✦</div>
            <div style="color:#3D3329;font-size:1.05rem;font-weight:800;margin:.5rem 0;">
                Your compression workspace is ready
            </div>
            <div style="color:#6B5C4B;font-size:.9rem;">
                Upload an image above to begin the compression experiment.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

st.markdown("---")
st.markdown(
    """
    <div style="display:flex;justify-content:space-between;gap:12px;flex-wrap:wrap;color:#6B5C4B;font-size:.78rem;">
        <span>PIXZIP COMPRESS · IMAGE COMPRESSION SYSTEM</span>
        <span>Huffman Coding · JPEG · MSE · PSNR</span>
    </div>
    """,
    unsafe_allow_html=True,
)
