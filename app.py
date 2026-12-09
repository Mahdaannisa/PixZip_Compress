import io
import json
import struct
import hashlib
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

MAX_LZW_PIXELS = 4_000_000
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
# LZW CODING — LOSSLESS
# ============================================================
LZW_CLEAR_CODE = 256
LZW_END_CODE = 257
LZW_MAX_BITS = 16
LZW_MAX_CODE = 1 << LZW_MAX_BITS


class LZWBitWriter:
    """Menulis kode LZW dengan lebar bit dinamis (9–16 bit)."""
    def __init__(self):
        self.output = bytearray()
        self.buffer = 0
        self.bit_count = 0
        self.total_bits = 0
        self.preview_bits = []
        self.code_rows = []
        self.code_count = 0

    def write(self, code: int, width: int, meaning: str = ""):
        self.buffer = (self.buffer << width) | int(code)
        self.bit_count += width
        self.total_bits += width
        self.code_count += 1

        bit_text = format(int(code), f"0{width}b")
        preview_length = sum(len(item) for item in self.preview_bits)
        if preview_length < 700:
            self.preview_bits.append(bit_text[:700 - preview_length])

        if len(self.code_rows) < 60:
            self.code_rows.append({
                "Step": self.code_count,
                "Code": int(code),
                "Bit width": width,
                "Meaning": meaning,
            })

        while self.bit_count >= 8:
            self.bit_count -= 8
            self.output.append((self.buffer >> self.bit_count) & 0xFF)
            self.buffer &= (1 << self.bit_count) - 1 if self.bit_count else 0

    def finish(self):
        if self.bit_count:
            self.output.append((self.buffer << (8 - self.bit_count)) & 0xFF)
        return bytes(self.output), self.total_bits


def format_lzw_phrase(preview: bytearray, total_length: int, max_hex: int = 12) -> str:
    data = bytes(preview)
    if data and all(32 <= value <= 126 for value in data):
        label = repr(data.decode("ascii", errors="replace"))
    else:
        label = " ".join(f"{value:02X}" for value in data[:max_hex])
    if total_length > len(data):
        label += " …"
    return label or "(empty)"


def lzw_encode_bytes(data: bytes):
    """LZW encoder dengan kode 9–16 bit dan reset saat dictionary penuh."""
    if not data:
        raise ValueError("Data gambar kosong.")

    # 0–255 adalah dictionary awal untuk seluruh kemungkinan nilai byte.
    # Kode 256 dan 257 masing-masing dipakai untuk CLEAR dan END.
    dictionary = {}
    next_code = 258
    code_width = 9
    writer = LZWBitWriter()

    dictionary_rows = [
        {"Code": value, "Pattern": f"BYTE {value:02X}"}
        for value in range(16)
    ]
    trace_rows = []
    dictionary_additions = 0
    dictionary_resets = 0
    trace_limit = 50

    writer.write(LZW_CLEAR_CODE, code_width, "CLEAR — reset dictionary")
    current_code = int(data[0])
    current_preview = bytearray([data[0]])
    current_length = 1

    for symbol in data[1:]:
        key = (current_code, int(symbol))
        found_code = dictionary.get(key)

        if found_code is not None:
            current_code = found_code
            if len(current_preview) < 24:
                current_preview.append(symbol)
            current_length += 1
            continue

        phrase_label = format_lzw_phrase(current_preview, current_length)
        writer.write(current_code, code_width, phrase_label)

        new_phrase_preview = bytearray(current_preview[:24])
        if len(new_phrase_preview) < 24:
            new_phrase_preview.append(symbol)
        new_phrase_label = format_lzw_phrase(new_phrase_preview, current_length + 1)

        if next_code < LZW_MAX_CODE:
            assigned_code = next_code
            dictionary[key] = assigned_code
            next_code += 1
            dictionary_additions += 1

            if len(dictionary_rows) < 70:
                dictionary_rows.append({
                    "Code": assigned_code,
                    "Pattern": new_phrase_label,
                })
            if len(trace_rows) < trace_limit:
                trace_rows.append({
                    "Step": len(trace_rows) + 1,
                    "Pattern found": phrase_label,
                    "Next byte": f"{symbol:02X}",
                    "Output code": current_code,
                    "New dictionary code": assigned_code,
                    "New pattern": new_phrase_label,
                })

            if next_code == (1 << code_width) and code_width < LZW_MAX_BITS:
                code_width += 1
        else:
            writer.write(LZW_CLEAR_CODE, code_width, "CLEAR — dictionary full")
            dictionary.clear()
            next_code = 258
            code_width = 9
            dictionary_resets += 1
            if len(trace_rows) < trace_limit:
                trace_rows.append({
                    "Step": len(trace_rows) + 1,
                    "Pattern found": phrase_label,
                    "Next byte": f"{symbol:02X}",
                    "Output code": current_code,
                    "New dictionary code": "RESET",
                    "New pattern": "Dictionary initialized again",
                })

        current_code = int(symbol)
        current_preview = bytearray([symbol])
        current_length = 1

    writer.write(
        current_code,
        code_width,
        format_lzw_phrase(current_preview, current_length),
    )
    writer.write(LZW_END_CODE, code_width, "END — end of stream")
    payload, bit_length = writer.finish()

    stats = {
        "bit_length": bit_length,
        "code_count": writer.code_count,
        "unique_symbols": len(set(data)),
        "dictionary_additions": dictionary_additions,
        "dictionary_resets": dictionary_resets,
        "final_dictionary_size": next_code,
        "average_bits_per_code": bit_length / max(1, writer.code_count),
        "dictionary_rows": dictionary_rows,
        "trace_rows": trace_rows,
        "code_rows": writer.code_rows,
        "bitstream_preview": "".join(writer.preview_bits),
    }
    return payload, stats


class LZWBitReader:
    def __init__(self, data: bytes, bit_length: int):
        self.data = data
        self.bit_length = bit_length
        self.byte_position = 0
        self.buffer = 0
        self.available_bits = 0
        self.consumed_bits = 0

    def read(self, width: int):
        if self.consumed_bits + width > self.bit_length:
            return None
        while self.available_bits < width:
            self.buffer = (self.buffer << 8) | self.data[self.byte_position]
            self.byte_position += 1
            self.available_bits += 8
        self.available_bits -= width
        self.consumed_bits += width
        code = (self.buffer >> self.available_bits) & ((1 << width) - 1)
        self.buffer &= (1 << self.available_bits) - 1 if self.available_bits else 0
        return code


def lzw_decode_bytes(payload: bytes, bit_length: int, raw_length: int) -> bytes:
    """LZW decoder; mengembalikan byte asli sebelum transformasi gambar."""
    reader = LZWBitReader(payload, bit_length)
    prefix = [-1] * LZW_MAX_CODE
    suffix = [0] * LZW_MAX_CODE
    next_code = 258
    code_width = 9
    previous_code = None
    decoded = bytearray()

    def expand(code: int) -> bytes:
        stack = bytearray()
        current = code
        while current >= 256:
            if current >= next_code or prefix[current] < 0:
                raise ValueError("Dictionary LZW tidak valid saat decoding.")
            stack.append(suffix[current])
            current = prefix[current]
        stack.append(current)
        stack.reverse()
        return bytes(stack)

    while True:
        code = reader.read(code_width)
        if code is None:
            raise ValueError("Bitstream LZW berakhir sebelum kode END ditemukan.")

        if code == LZW_CLEAR_CODE:
            next_code = 258
            code_width = 9
            previous_code = None
            continue
        if code == LZW_END_CODE:
            break

        if code < next_code:
            entry = expand(code)
        elif code == next_code and previous_code is not None:
            previous_entry = expand(previous_code)
            entry = previous_entry + previous_entry[:1]
        else:
            raise ValueError("Kode LZW tidak valid atau data kompresi rusak.")

        decoded.extend(entry)
        if previous_code is not None and next_code < LZW_MAX_CODE:
            prefix[next_code] = previous_code
            suffix[next_code] = entry[0]
            next_code += 1
            # Decoder tertinggal satu penambahan dictionary dari encoder.
            if next_code == (1 << code_width) - 1 and code_width < LZW_MAX_BITS:
                code_width += 1
        previous_code = code

        if len(decoded) > raw_length:
            raise ValueError("Hasil decoding melebihi panjang data asli.")

    if len(decoded) != raw_length:
        raise ValueError("Panjang data hasil decoding tidak sesuai metadata.")
    return bytes(decoded)


def prepare_lzw_image(image: Image.Image) -> Image.Image:
    """Normalisasi gambar sambil mempertahankan transparansi bila tersedia."""
    image = ImageOps.exif_transpose(image)
    has_alpha = "A" in image.getbands() or "transparency" in image.info
    return image.convert("RGBA" if has_alpha else "RGB")


def horizontal_delta_encode(raw_data: bytes, width: int, height: int, channels: int) -> bytes:
    """Prediksi setiap kanal piksel dari piksel di sebelah kirinya."""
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
    """Membalikkan prediksi horizontal dengan penjumlahan kumulatif modulo 256."""
    residuals = np.frombuffer(
        residual_data, dtype=np.uint8
    ).reshape(height, width, channels).astype(np.uint32)
    pixels = np.cumsum(residuals, axis=1, dtype=np.uint32) & 0xFF
    return pixels.astype(np.uint8).tobytes()


def lzw_compress_image(image: Image.Image, original_name: str):
    if image.width * image.height > MAX_LZW_PIXELS:
        raise ValueError(
            f"Gambar berukuran {image.width * image.height:,} piksel. "
            f"Untuk menjaga proses LZW tetap responsif, gunakan gambar maksimal "
            f"{MAX_LZW_PIXELS:,} piksel."
        )

    normalized = prepare_lzw_image(image)
    width, height = normalized.size
    mode = normalized.mode
    channels = len(normalized.getbands())
    raw_data = normalized.tobytes()

    # Prediksi horizontal mengurangi pengulangan lokal sebelum LZW membentuk dictionary.
    encoded_data = horizontal_delta_encode(raw_data, width, height, channels)
    payload, lzw_stats = lzw_encode_bytes(encoded_data)

    metadata = {
        "format": "PIXZIP COMPRESS_LZW",
        "version": 1,
        "algorithm": "Horizontal Delta + LZW Dictionary Coding",
        "transform": "horizontal-delta-v1",
        "width": width,
        "height": height,
        "mode": mode,
        "channels": channels,
        "raw_length": len(raw_data),
        "encoded_length": len(encoded_data),
        "bit_length": lzw_stats["bit_length"],
        "original_name": original_name,
        "max_code_bits": LZW_MAX_BITS,
        "dictionary_additions": lzw_stats["dictionary_additions"],
        "dictionary_resets": lzw_stats["dictionary_resets"],
    }
    metadata_bytes = json.dumps(metadata, separators=(",", ":")).encode("utf-8")

    # Custom file: magic(4) + metadata length(4) + JSON metadata + LZW payload.
    compressed_file = (
        b"PLZW"
        + struct.pack(">I", len(metadata_bytes))
        + metadata_bytes
        + payload
    )

    decoded_encoded = lzw_decode_bytes(
        payload,
        metadata["bit_length"],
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

    details = {
        "raw_pixel_bytes": len(raw_data),
        "preprocessed_bytes": len(encoded_data),
        "payload_bytes": len(payload),
        "package_bytes": len(compressed_file),
        "bit_length": lzw_stats["bit_length"],
        "code_count": lzw_stats["code_count"],
        "unique_symbols": lzw_stats["unique_symbols"],
        "dictionary_additions": lzw_stats["dictionary_additions"],
        "dictionary_resets": lzw_stats["dictionary_resets"],
        "final_dictionary_size": lzw_stats["final_dictionary_size"],
        "average_bits_per_code": lzw_stats["average_bits_per_code"],
        "raw_payload_ratio": len(raw_data) / max(1, len(payload)),
        "preprocessed_payload_ratio": len(encoded_data) / max(1, len(payload)),
        "verified_identical": decoded_data == raw_data,
        "transform": metadata["transform"],
        "mode": mode,
        "dictionary_rows": lzw_stats["dictionary_rows"],
        "trace_rows": lzw_stats["trace_rows"],
        "code_rows": lzw_stats["code_rows"],
        "bitstream_preview": lzw_stats["bitstream_preview"],
        "pixel_array": np.asarray(normalized, dtype=np.uint8),
        "residual_sample": list(encoded_data[:48]),
    }
    return compressed_file, reconstructed, details


def lzw_decompress_file(file_bytes: bytes):
    if file_bytes[:4] != b"PLZW":
        raise ValueError("File bukan file PixZip Compress LZW yang valid.")
    if len(file_bytes) < 8:
        raise ValueError("File LZW tidak lengkap.")

    metadata_length = struct.unpack(">I", file_bytes[4:8])[0]
    metadata_start = 8
    metadata_end = metadata_start + metadata_length
    if metadata_end > len(file_bytes):
        raise ValueError("Metadata file LZW tidak lengkap.")

    metadata = json.loads(file_bytes[metadata_start:metadata_end].decode("utf-8"))
    payload = file_bytes[metadata_end:]
    decoded = lzw_decode_bytes(
        payload,
        metadata["bit_length"],
        metadata["encoded_length"],
    )

    if metadata.get("transform") == "horizontal-delta-v1":
        decoded_data = horizontal_delta_decode(
            decoded,
            metadata["width"],
            metadata["height"],
            metadata["channels"],
        )
    else:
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


def show_lzw_process(details: dict):
    st.markdown('<div class="section-eyebrow">IMAGE CODING WORKFLOW</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-title">Inside LZW Dictionary Coding</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="section-copy">Lihat bagaimana gambar diubah menjadi data byte, '
        'pola yang berulang dimasukkan ke dictionary, lalu diganti dengan kode untuk '
        'menghasilkan bitstream yang dapat dikembalikan menjadi gambar semula.</div>',
        unsafe_allow_html=True,
    )

    pixel_array = details["pixel_array"]
    raw_h, raw_w, channels = pixel_array.shape

    st.markdown("#### 01 · Pixel representation")
    st.caption(
        f"Gambar dinormalisasi menjadi matriks {details['mode']} berukuran "
        f"{raw_h} × {raw_w} × {channels}. Setiap piksel direpresentasikan oleh nilai byte "
        "pada kanal warna."
    )
    sample_h = min(6, raw_h)
    sample_w = min(6, raw_w)
    sample_rows = []
    channel_names = ["R", "G", "B", "A"][:channels]
    for y in range(sample_h):
        for x in range(sample_w):
            values = [int(value) for value in pixel_array[y, x]]
            row = {"Coordinate": f"({x}, {y})"}
            row.update({name: value for name, value in zip(channel_names, values)})
            sample_rows.append(row)
    st.dataframe(pd.DataFrame(sample_rows), use_container_width=True, hide_index=True)
    st.caption("Contoh 6 × 6 piksel pertama. Tabel ini merupakan sampel tampilan, sedangkan proses kompresi menggunakan seluruh data piksel.")

    st.markdown("#### 02 · Horizontal prediction")
    residual_rows = [
        {"Byte index": index, "Residual value": value, "Hex": f"{value:02X}"}
        for index, value in enumerate(details["residual_sample"][:32])
    ]
    st.caption(
        "Sebelum LZW, sistem menghitung selisih nilai kanal dengan piksel di sebelah kiri. "
        "Langkah ini membantu mengurangi pengulangan lokal pada data gambar."
    )
    st.dataframe(pd.DataFrame(residual_rows), use_container_width=True, hide_index=True)

    st.markdown("#### 03 · Dictionary initialization")
    st.caption(
        "Dictionary awal berisi 256 simbol byte (0–255). Kode 256 digunakan sebagai CLEAR "
        "untuk mengatur ulang dictionary, sedangkan kode 257 menandai akhir bitstream. "
        "Berikut sebagian isi dictionary awal."
    )
    st.dataframe(
        pd.DataFrame(details["dictionary_rows"][:16]),
        use_container_width=True,
        hide_index=True,
    )

    st.markdown("#### 04 · Dictionary construction")
    st.caption(
        "Ketika gabungan pola dan byte berikutnya belum ditemukan, pola saat ini dikeluarkan "
        "sebagai kode. Gabungan pola tersebut kemudian disimpan ke dictionary dengan kode baru. "
        "Tabel berikut menampilkan beberapa langkah pertama."
    )
    if details["trace_rows"]:
        st.dataframe(
            pd.DataFrame(details["trace_rows"]),
            use_container_width=True,
            hide_index=True,
            height=320,
        )
    else:
        st.info("Belum ada pola baru yang perlu ditambahkan ke dictionary untuk sampel ini.")
    st.caption(
        f"Total entri dictionary yang ditambahkan: {details['dictionary_additions']:,}. "
        f"Dictionary diatur ulang sebanyak {details['dictionary_resets']:,} kali jika kapasitas kode tercapai."
    )

    st.markdown("#### 05 · Encoded codes and binary bitstream")
    st.caption(
        "Setiap pola yang dikenali digantikan dengan kode dictionary. Kode menggunakan lebar "
        "9–16 bit sesuai pertumbuhan dictionary. Berikut sebagian kode yang dihasilkan."
    )
    st.dataframe(
        pd.DataFrame(details["code_rows"]),
        use_container_width=True,
        hide_index=True,
        height=280,
    )
    st.markdown(
        f'<div class="code-preview">{details["bitstream_preview"]}'
        f'{"..." if details["bit_length"] > len(details["bitstream_preview"]) else ""}</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        f"Total panjang bitstream: {details['bit_length']:,} bit · "
        f"Jumlah kode: {details['code_count']:,} · "
        f"Rata-rata: {details['average_bits_per_code']:.3f} bit per kode."
    )

    st.markdown("#### 06 · Decoding & reconstruction")
    if details["verified_identical"]:
        st.success(
            "Verifikasi berhasil: seluruh data piksel hasil decoding identik dengan data piksel "
            "sebelum encoding. Dengan demikian, proses LZW ini bersifat lossless."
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
        ["Lossless · LZW", "Lossy · JPEG"],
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
        "PixZip Compress menerapkan LZW Dictionary Coding untuk kompresi lossless "
        "dan JPEG untuk kompresi lossy."
    )
    st.markdown(
        """
        <div class="tiny-muted">
        <b>Course:</b> Digital Image Processing<br>
        <b>Topics:</b> Image Coding & Compression<br>
        <b>Algorithms:</b> LZW · JPEG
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
            <span class="hero-chip">01 · LZW Dictionary Coding</span>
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
    method_label = "LOSSLESS · LZW" if method == "Lossless · LZW" else "LOSSY · JPEG"
    method_class = "lossless" if method == "Lossless · LZW" else "lossy"
    method_desc = (
        "Exact pixel reconstruction using horizontal prediction and LZW dictionary coding."
        if method == "Lossless · LZW"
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
        if method == "Lossless · LZW":
            st.caption(
                "LZW uses RGB/RGBA pixels with horizontal prediction. "
                "The original file is kept if the LZW package is not smaller."
            )
        else:
            st.caption(
                f"Requested JPEG quality: {jpeg_quality}. If needed, the app tests lower "
                "quality values to find a smaller file; otherwise it keeps the original."
            )

    if run_compression:
        try:
            with st.spinner("Encoding image and comparing output sizes..."):
                if method == "Lossless · LZW":
                    candidate_bytes, reconstructed_image, details = lzw_compress_image(
                        original_image,
                        uploaded_file.name,
                    )
                    candidate_selected = len(candidate_bytes) < original_size
                    if candidate_selected:
                        final_bytes = candidate_bytes
                        final_name = f"{Path(uploaded_file.name).stem}_lzw.lzwimg"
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
                        "candidate_name": f"{Path(uploaded_file.name).stem}_lzw_candidate.lzwimg",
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

        if method == "Lossless · LZW":
            metric_cols = st.columns(4, gap="medium")
            with metric_cols[0]:
                metric_card("Original upload", format_bytes(original_size), "Input file")
            with metric_cols[1]:
                metric_card("LZW candidate", format_bytes(candidate_size), "Custom .lzwimg")
            with metric_cols[2]:
                metric_card("Final download", format_bytes(final_size), "Selected output")
            with metric_cols[3]:
                metric_card("Raw → payload", f"{details['raw_payload_ratio']:.2f}:1", "Pixel bytes / bitstream")

            if result["candidate_selected"]:
                st.success(
                    f"LZW package selected. It is {final_metrics['saving_percent']:.2f}% "
                    "smaller than the uploaded file."
                )
            else:
                st.warning(
                    f"The LZW candidate is {abs(candidate_metrics['saving_percent']):.2f}% "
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

            if method == "Lossless · LZW":
                st.download_button(
                    "⬇ Download reconstructed PNG",
                    data=result["preview_bytes"],
                    file_name=f"{Path(uploaded_file.name).stem}_reconstructed.png",
                    mime="image/png",
                    use_container_width=True,
                    key="download_reconstructed_png",
                )
                st.caption(
                    "The .lzwimg candidate is a custom lossless container. If it is larger "
                    "than the source, the final download preserves the original file. The "
                    "reconstructed PNG is provided for visual verification."
                )
            else:
                st.caption(
                    "The JPEG candidate is available separately for inspection. The final "
                    "download uses it only when it is smaller than the uploaded file."
                )

        with tab_process:
            if method == "Lossless · LZW":
                show_lzw_process(details)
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
            if method == "Lossless · LZW":
                st.markdown("#### LZW coding statistics")
                stat_data = {
                    "Metric": [
                        "Raw pixel data",
                        "Horizontal-delta data",
                        "Encoded payload",
                        "Complete LZW candidate",
                        "Final downloaded file",
                        "Encoded bit length",
                        "Encoded code count",
                        "Unique byte symbols",
                        "Average bits per code",
                        "Dictionary entries added",
                        "Dictionary resets",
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
                        f"{details['code_count']:,}",
                        f"{details['unique_symbols']:,}",
                        f"{details['average_bits_per_code']:.4f} bits",
                        f"{details['dictionary_additions']:,}",
                        f"{details['dictionary_resets']:,}",
                        f"{details['raw_payload_ratio']:.4f}:1",
                        "Left-neighbour delta per channel",
                        "PASS — pixel bytes reconstructed identically" if details["verified_identical"] else "FAILED",
                    ],
                }
                st.dataframe(pd.DataFrame(stat_data), use_container_width=True, hide_index=True)
                st.markdown("#### How to interpret the result")
                st.write(
                    "Aplikasi terlebih dahulu menerapkan prediksi horizontal untuk mengurangi pengulangan lokal antar piksel. "
                    "Selanjutnya, LZW membentuk dictionary dari gabungan pola byte yang ditemukan. Pola yang sudah tercatat diganti dengan kode dictionary sehingga rangkaian data dapat direpresentasikan lebih ringkas. "
                    "File kandidat LZW juga memuat metadata selain payload hasil encoding. Karena PNG, JPEG, atau JFIF biasanya sudah terkompresi sebelumnya, ukuran kandidat LZW masih bisa lebih besar dari file asli. Jika hal itu terjadi, file asli dipertahankan sebagai final download."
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
        <span>LZW Dictionary Coding · JPEG · MSE · PSNR</span>
    </div>
    """,
    unsafe_allow_html=True,
)
