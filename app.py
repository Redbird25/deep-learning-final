import logging
import os
import re
import tempfile
from pathlib import Path

import cv2
import streamlit as st
import yaml
from PIL import Image

from src.pipeline import QualityPipeline, bgr_from_pil, bgr_to_rgb

logging.basicConfig(level=logging.INFO)
LOGGER = logging.getLogger("app")


def load_app_config() -> dict:
    cfg_path = Path("config.yaml")
    if cfg_path.exists():
        return yaml.safe_load(cfg_path.read_text(encoding="utf8"))
    return {}


@st.cache_resource
def get_pipeline() -> QualityPipeline:
    return QualityPipeline(config_path="config.yaml")


@st.cache_resource
def get_gemini_client():
    try:
        from google import genai

        api_key = os.getenv("GEMINI_API_KEY")
        if not api_key:
            raise ValueError("GEMINI_API_KEY not set")
        return genai.Client(api_key=api_key)
    except Exception as exc:
        LOGGER.warning("Gemini client not available: %s", exc)
        return None


def render_results(output):
    stats = output["stats"]
    st.subheader("Summary")
    c1, c2, c3 = st.columns(3)
    c1.metric("Total objects", stats["total"])
    c2.metric("Defected", stats["defected"])
    c3.metric("Defected %", f"{stats['defected_pct']:.2f}")
    if output["results"]:
        st.subheader("Per-object results")
        st.dataframe(output["results"], use_container_width=True)


def init_state():
    st.session_state.setdefault("defect_entries", {})
    st.session_state.setdefault("defect_order", [])
    st.session_state.setdefault("chat_history", [])
    st.session_state.setdefault("video_processed", False)
    st.session_state.setdefault("video_key", None)
    st.session_state.setdefault("last_frame_rgb", None)
    st.session_state.setdefault("last_stats", None)
    st.session_state.setdefault("pending_query", None)


def reset_gallery():
    st.session_state.defect_entries = {}
    st.session_state.defect_order = []


def make_entry_id(frame_idx: int, track_id, idx: int) -> str:
    if track_id is not None:
        return f"id-{track_id}"
    return f"{frame_idx}-x{idx}"


def crop_and_resize(frame_bgr, bbox, thumb_size: int):
    x1, y1, x2, y2 = bbox
    h, w = frame_bgr.shape[:2]
    x1 = max(0, min(x1, w - 1))
    x2 = max(0, min(x2, w - 1))
    y1 = max(0, min(y1, h - 1))
    y2 = max(0, min(y2, h - 1))
    if x2 <= x1 or y2 <= y1:
        return None
    crop = frame_bgr[y1:y2, x1:x2]
    if crop.size == 0:
        return None
    crop = cv2.resize(crop, (thumb_size, thumb_size), interpolation=cv2.INTER_AREA)
    return bgr_to_rgb(crop)

def encode_frame_bytes(frame_bgr, max_side: int = 640, quality: int = 85):
    h, w = frame_bgr.shape[:2]
    scale = min(max_side / max(h, w), 1.0)
    if scale < 1.0:
        new_w, new_h = int(w * scale), int(h * scale)
        frame_bgr = cv2.resize(frame_bgr, (new_w, new_h), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    if not ok:
        return None
    return buf.tobytes()


def update_defect_entries(frame_bgr, results, frame_idx, max_items, thumb_size, frame_bytes):
    entries = st.session_state.defect_entries
    order = st.session_state.defect_order

    for i, res in enumerate(results):
        if res.get("quality") != "defected":
            continue
        track_id = res.get("track_id")
        if track_id is not None:
            existing = next((k for k, v in entries.items() if v.get("track_id") == track_id), None)
            if existing:
                continue
        entry_id = make_entry_id(frame_idx, track_id, i)
        if entry_id in entries:
            continue
        thumb = crop_and_resize(frame_bgr, res.get("bbox", []), thumb_size)
        if thumb is None:
            continue
        entries[entry_id] = {
            "id": entry_id,
            "track_id": track_id,
            "frame_idx": frame_idx,
            "det_class": res.get("det_class"),
            "quality_conf": res.get("quality_conf"),
            "defect_prob": res.get("defect_prob"),
            "image": thumb,
            "frame_bytes": frame_bytes,
        }
        order.append(entry_id)

    if len(order) > max_items:
        overflow = len(order) - max_items
        for _ in range(overflow):
            old_id = order.pop(0)
            entries.pop(old_id, None)


def render_gallery(container, max_items, height):
    entries = st.session_state.defect_entries
    order = st.session_state.defect_order
    container.markdown("### Defected frames")
    if not order:
        container.info("No defected frames yet.")
        return
    with container.container(height=height):
        for entry_id in reversed(order[-max_items:]):
            item = entries.get(entry_id)
            if not item:
                continue
            track_label = item.get("track_id") if item.get("track_id") is not None else entry_id
            st.image(
                item["image"],
                caption=f"ID {track_label} | {item['det_class']} | {item['quality_conf']:.2f}",
            )
            if st.button(f"Explain ID {track_label}", key=f"btn_{entry_id}"):
                st.session_state.pending_query = str(track_label)


def find_entry_id(text: str) -> str | None:
    text = text.strip()
    if text in st.session_state.defect_entries:
        return text
    for key in st.session_state.defect_entries.keys():
        if key in text:
            return key
    if text.isdigit():
        for key, val in st.session_state.defect_entries.items():
            if str(val.get("track_id")) == text:
                return key
    match = re.search(r"\b\d+-\d+\b", text)
    if match and match.group(0) in st.session_state.defect_entries:
        return match.group(0)
    return None


def gemini_reason(entry: dict, model_name: str) -> str:
    client = get_gemini_client()
    if client is None:
        return "LLM unavailable. Set GEMINI_API_KEY and install google-genai."

    prompt = (
        "You are a food safety assistant. "
        "Explain in 2-4 short sentences why this fruit should not be eaten. "
        f"Fruit: {entry.get('det_class')}. "
        f"Defect probability: {entry.get('defect_prob'):.2f}. "
        "Mention spoilage/rot/contamination risks in general terms, without medical advice."
    )
    try:
        frame_bytes = entry.get("frame_bytes")
        if frame_bytes:
            try:
                from google.genai import types

                parts = [
                    types.Part.from_bytes(data=frame_bytes, mime_type="image/jpeg"),
                    prompt,
                ]
                response = client.models.generate_content(model=model_name, contents=parts)
            except Exception:
                response = client.models.generate_content(model=model_name, contents=prompt)
        else:
            response = client.models.generate_content(model=model_name, contents=prompt)
        return response.text if hasattr(response, "text") else str(response)
    except Exception as exc:
        return f"LLM error: {exc}"


def render_chat(model_name: str):
    st.subheader("Chat")
    for msg in st.session_state.chat_history:
        st.chat_message(msg["role"]).write(msg["content"])

    if st.session_state.pending_query:
        pending = st.session_state.pending_query
        st.session_state.pending_query = None
        st.session_state.chat_history.append({"role": "user", "content": pending})
        entry_id = find_entry_id(pending)
        if not entry_id:
            reply = "ID not found. Choose an ID from the Defected frames list."
        else:
            entry = st.session_state.defect_entries.get(entry_id)
            reply = gemini_reason(entry, model_name)
        st.session_state.chat_history.append({"role": "assistant", "content": reply})
        st.chat_message("assistant").write(reply)

    user_text = st.chat_input("Enter a defected frame ID to ask why you should not eat it")
    if user_text:
        st.session_state.chat_history.append({"role": "user", "content": user_text})
        entry_id = find_entry_id(user_text)
        if not entry_id:
            reply = "ID not found. Choose an ID from the Defected frames list."
        else:
            entry = st.session_state.defect_entries.get(entry_id)
            reply = gemini_reason(entry, model_name)
        st.session_state.chat_history.append({"role": "assistant", "content": reply})
        st.chat_message("assistant").write(reply)


def main() -> None:
    st.set_page_config(page_title="Fruit/Vegetable Quality", layout="wide")
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

        :root {
            --bg: #0b0f14;
            --panel: #141b25;
            --panel-2: #1a2432;
            --text: #e8edf4;
            --muted: #94a3b8;
            --accent: #f59e0b;
            --accent-2: #22c55e;
            --danger: #ef4444;
            --border: #243041;
        }

        html, body, [class*="css"]  {
            font-family: 'Space Grotesk', system-ui, sans-serif;
        }
        code, pre, .mono {
            font-family: 'JetBrains Mono', ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace;
        }

        .stApp {
            background:
              radial-gradient(1200px 800px at 80% 10%, rgba(34,197,94,0.12), transparent 55%),
              radial-gradient(900px 700px at 15% 25%, rgba(245,158,11,0.15), transparent 50%),
              linear-gradient(180deg, #0b0f14 0%, #0f1720 55%, #0b0f14 100%);
            color: var(--text);
        }
        .muted {
            color: var(--muted);
        }
        .block-container {
            max-width: 1400px;
            padding-top: 1.4rem;
            padding-bottom: 2.2rem;
        }
        h1, h2, h3 {
            letter-spacing: 0.2px;
        }
        h1 {
            font-weight: 700;
        }
        [data-testid="stSidebar"] {
            background: linear-gradient(180deg, var(--panel), var(--panel-2));
            border-right: 1px solid var(--border);
        }
        [data-testid="stSidebar"] > div {
            padding: 1.2rem 1rem 1.2rem 1.2rem;
        }
        .hero {
            background: linear-gradient(120deg, rgba(20,27,37,0.9), rgba(17,24,34,0.6));
            border: 1px solid var(--border);
            border-radius: 18px;
            padding: 1.2rem 1.4rem;
            box-shadow: 0 20px 60px rgba(0,0,0,0.25);
        }
        .hero-badges {
            display: flex;
            gap: 0.6rem;
            flex-wrap: wrap;
            margin-top: 0.6rem;
        }
        .badge {
            padding: 0.25rem 0.6rem;
            border-radius: 999px;
            border: 1px solid var(--border);
            background: rgba(245,158,11,0.12);
            color: var(--accent);
            font-size: 0.8rem;
            font-weight: 600;
        }
        .stFileUploader > section {
            background: var(--panel);
            border: 1px dashed var(--border);
            border-radius: 14px;
        }
        .stButton > button, .stDownloadButton > button {
            background: var(--accent);
            border: none;
            color: #10131a;
            border-radius: 12px;
            padding: 0.5rem 0.9rem;
            font-weight: 700;
            box-shadow: 0 10px 24px rgba(245,158,11,0.25);
        }
        .stButton > button:hover, .stDownloadButton > button:hover {
            background: #fbbf24;
        }
        .stAlert {
            border-radius: 12px;
            border: 1px solid var(--border);
            background: rgba(15, 23, 32, 0.6);
        }
        [data-testid="stMetric"] {
            background: var(--panel);
            border: 1px solid var(--border);
            border-radius: 12px;
            padding: 0.6rem 0.8rem;
        }
        .stDataFrame, .stTable {
            border: 1px solid var(--border);
            border-radius: 12px;
            overflow: hidden;
        }
        .stImage img, video {
            max-width: 100% !important;
            height: auto !important;
            max-height: 62vh;
            object-fit: contain;
            border-radius: 16px;
            box-shadow: 0 16px 40px rgba(0,0,0,0.35);
            display: block;
            margin: 0 auto;
        }
        .gallery-scroll {
            max-height: 72vh;
            overflow-y: auto;
            padding-right: 0.5rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )

    init_state()
    app_cfg = load_app_config()
    ui_cfg = app_cfg.get("ui", {})
    gallery_max = int(ui_cfg.get("gallery_max_items", 24))
    thumb_size = int(ui_cfg.get("thumb_size", 160))
    gallery_height = int(ui_cfg.get("gallery_height", 720))
    send_full_frame = bool(ui_cfg.get("send_full_frame", True))
    frame_send_max = int(ui_cfg.get("frame_send_max", 640))
    model_name = app_cfg.get("llm", {}).get("model", "gemini-3-flash-preview")

    pipeline = get_pipeline()

    preset = st.sidebar.selectbox("Detection preset", ["balanced", "recall+", "recall++"], index=0)
    display_width = st.sidebar.slider("Display width (px)", 480, 980, 760, 20)
    show_raw = st.sidebar.checkbox("Show raw frame", value=False)

    if preset == "balanced":
        pipeline.detect_conf = 0.25
        pipeline.detect_iou = 0.7
    elif preset == "recall+":
        pipeline.detect_conf = 0.15
        pipeline.detect_iou = 0.7
    else:
        pipeline.detect_conf = 0.10
        pipeline.detect_iou = 0.65

    input_type = st.sidebar.radio("Input type", ["Image", "Video", "Webcam"], index=1)

    col_main, col_side = st.columns([3.2, 1.2], gap="large")
    with col_main:
        st.markdown(
            """
            <div class="hero">
              <h1>Two‑Stage Crop Quality Inspection</h1>
              <div class="muted">Real‑time detection → crop classification → defected gallery + AI explanation.</div>
              <div class="hero-badges">
                <span class="badge">YOLOv8</span>
                <span class="badge">Tracking</span>
                <span class="badge">Defect Gallery</span>
                <span class="badge">Gemini Assist</span>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if input_type == "Image":
            file = st.file_uploader("Upload image", type=["jpg", "jpeg", "png", "bmp"])
            if file is None:
                st.info("Upload an image to run detection and quality classification.")
                return
            image = bgr_from_pil(Image.open(file))
            output = pipeline.predict(image)
            if show_raw:
                col_raw, col_ann = st.columns(2, gap="large")
                col_raw.image(bgr_to_rgb(image), caption="Raw", width=display_width)
                col_ann.image(bgr_to_rgb(output["annotated"]), caption="Annotated", width=display_width)
            else:
                st.image(bgr_to_rgb(output["annotated"]), caption="Annotated", width=display_width)
            if output["message"] != "ok":
                st.warning(output["message"])
            render_results(output)

        elif input_type == "Video":
            file = st.file_uploader("Upload video", type=["mp4", "avi", "mov", "mkv"])
            if file is None:
                st.info("Upload a video to run frame-by-frame inference.")
                return

            max_frames = st.sidebar.slider("Max frames", 50, 600, 200, 10)
            frame_skip = st.sidebar.slider("Process every Nth frame", 1, 10, 2, 1)
            process_now = st.sidebar.button("Process video")

            video_key = f"{file.name}:{file.size}"
            if st.session_state.video_key != video_key:
                st.session_state.video_key = video_key
                st.session_state.video_processed = False
                st.session_state.last_frame_rgb = None
                st.session_state.last_stats = None
                st.session_state.chat_history = []
                reset_gallery()
                pipeline.reset_tracking()

            if show_raw:
                col_raw, col_ann = st.columns(2, gap="large")
                frame_raw = col_raw.empty()
                frame_ann = col_ann.empty()
            else:
                frame_ann = st.empty()
            stats_placeholder = st.empty()

            if process_now or not st.session_state.video_processed:
                with tempfile.NamedTemporaryFile(delete=False, suffix=Path(file.name).suffix) as tmp:
                    tmp.write(file.read())
                    video_path = tmp.name

                cap = cv2.VideoCapture(video_path)
                frame_idx = 0
                processed = 0
                last_output = None
                last_frame = None
                while cap.isOpened() and processed < max_frames:
                    ret, frame = cap.read()
                    if not ret:
                        break
                    if frame_idx % frame_skip != 0:
                        frame_idx += 1
                        continue
                    output = pipeline.track(frame) if pipeline.track_enabled else pipeline.predict(frame)
                    frame_bytes = (
                        encode_frame_bytes(frame, max_side=frame_send_max) if send_full_frame else None
                    )
                    update_defect_entries(
                        frame, output.get("results", []), frame_idx, gallery_max, thumb_size, frame_bytes
                    )
                    frame_rgb = bgr_to_rgb(output["annotated"])
                    if show_raw:
                        frame_raw.image(bgr_to_rgb(frame), caption=f"Raw Frame {frame_idx}", width=display_width)
                    frame_ann.image(frame_rgb, caption=f"Annotated Frame {frame_idx}", width=display_width)
                    stats_placeholder.write(output["stats"])
                    last_output = output
                    last_frame = frame_rgb
                    processed += 1
                    frame_idx += 1

                cap.release()
                st.session_state.video_processed = True
                st.session_state.last_frame_rgb = last_frame
                st.session_state.last_stats = last_output["stats"] if last_output else None
                st.success("Video processing completed.")
            else:
                if st.session_state.last_frame_rgb is not None:
                    frame_ann.image(st.session_state.last_frame_rgb, caption="Last Annotated Frame", width=display_width)
                if st.session_state.last_stats is not None:
                    stats_placeholder.write(st.session_state.last_stats)

            render_chat(model_name)

        elif input_type == "Webcam":
            cam = st.camera_input("Capture from webcam")
            if cam is None:
                st.info("Capture a frame from your webcam.")
                return
            image = bgr_from_pil(Image.open(cam))
            output = pipeline.predict(image)
            if show_raw:
                col_raw, col_ann = st.columns(2, gap="large")
                col_raw.image(bgr_to_rgb(image), caption="Raw", width=display_width)
                col_ann.image(bgr_to_rgb(output["annotated"]), caption="Annotated", width=display_width)
            else:
                st.image(bgr_to_rgb(output["annotated"]), caption="Annotated", width=display_width)
            if output["message"] != "ok":
                st.warning(output["message"])
            render_results(output)

    with col_side:
        render_gallery(st.container(), gallery_max, gallery_height)


if __name__ == "__main__":
    main()
