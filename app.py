import streamlit as st
import cv2
import time
import numpy as np
import pandas as pd
import plotly.express as px
import threading
import av
import torch

from ultralytics import YOLO
from streamlit_webrtc import (
    webrtc_streamer,
    VideoProcessorBase,
    WebRtcMode
)
from streamlit_autorefresh import st_autorefresh
from traffic_logic import decide_signal_phase


# =====================================================
# 1. PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="SIH Traffic AI | Team Tech Titans",
    page_icon="🚦",
    layout="wide",
    initial_sidebar_state="expanded"
)


# =====================================================
# 2. WELCOME SCREEN
# =====================================================

if "intro_complete" not in st.session_state:
    st.session_state.intro_complete = False

if not st.session_state.intro_complete:

    st.markdown("""
    <style>
    .stApp {
        background:
        radial-gradient(circle at top left, #123b60 0%, transparent 45%),
        linear-gradient(135deg, #07111f 0%, #101e32 55%, #07111f 100%);
    }

    .intro-container {
        text-align: center;
        padding: 55px 20px 30px 20px;
    }

    .intro-tag {
        display: inline-block;
        color: #38bdf8;
        border: 1px solid #38bdf8;
        border-radius: 30px;
        padding: 8px 22px;
        font-size: 13px;
        letter-spacing: 3px;
        margin-bottom: 25px;
    }

    .intro-title {
        color: white;
        font-size: clamp(35px, 6vw, 68px);
        font-weight: 900;
    }

    .intro-subtitle {
        color: #94a3b8;
        font-size: 17px;
        letter-spacing: 3px;
    }

    .intro-divider {
        width: 100px;
        height: 3px;
        background: #38bdf8;
        margin: 30px auto;
    }

    .made-by {
        color: #cbd5e1;
        font-size: 19px;
        letter-spacing: 5px;
    }

    .team-name {
        color: #38bdf8;
        font-size: clamp(30px, 5vw, 48px);
        font-weight: 900;
    }

    .team-caption {
        color: #94a3b8;
        font-size: 15px;
    }

    .intro-footer {
        color: #64748b;
        font-size: 12px;
        margin-top: 50px;
    }

    div.stButton > button {
        background: linear-gradient(90deg, #0284c7, #2563eb);
        color: white;
        border: none;
        border-radius: 12px;
        padding: 15px 30px;
        font-size: 18px;
        font-weight: bold;
        width: 100%;
    }
    </style>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="intro-container">
        <div class="intro-tag">WELCOME TO OUR PROJECT</div>
        <div class="intro-title">🚦 SIH TRAFFIC AI</div>
        <div class="intro-subtitle">SMART TRAFFIC MANAGEMENT SYSTEM</div>
        <div class="intro-divider"></div>
        <div class="made-by">MADE BY</div>
        <div class="team-name">TEAM TECH TITANS</div>
        <div class="team-caption">Innovating Intelligent Traffic Solutions</div>
        <div class="intro-footer">SMART INDIA HACKATHON | SIH1607</div>
    </div>
    """, unsafe_allow_html=True)

    _, center_col, _ = st.columns([1, 1.2, 1])

    with center_col:
        if st.button("🚀 GET STARTED", use_container_width=True):
            st.session_state.intro_complete = True
            st.rerun()

    st.stop()


# =====================================================
# 3. MOBILE LAYOUT + DASHBOARD HEADER
# =====================================================

st.markdown("""
<style>
@media (max-width: 768px) {
    [data-testid="stAppViewContainer"] .main .block-container {
        padding-left: 0.8rem;
        padding-right: 0.8rem;
        padding-top: 1rem;
    }

    [data-testid="stHorizontalBlock"] {
        flex-wrap: wrap;
        gap: 0.6rem;
    }

    [data-testid="column"] {
        min-width: 45% !important;
        flex: 1 1 45% !important;
    }

    video {
        width: 100% !important;
        height: auto !important;
    }

    [data-testid="stMetric"] {
        padding: 0.4rem;
    }
}
</style>
""", unsafe_allow_html=True)

st.title("🚦 AI Smart Traffic Command Center")

st.caption(
    "Adaptive Traffic Detection | Smart Signal Analytics | "
    "Team Tech Titans | SIH1607"
)


# =====================================================
# 4. MODEL LOADING
# =====================================================

@st.cache_resource

def load_model():
    try:
        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
    except Exception:
        pass

    return YOLO("yolov8n.pt")


# =====================================================
# 5. VEHICLE CONFIGURATION
# =====================================================

TARGET_CLASSES = [1, 2, 3, 5, 7]

VEHICLE_NAMES = {
    1: "bicycle",
    2: "car",
    3: "motorcycle",
    5: "bus",
    7: "truck"
}

DISPLAY_NAMES = {
    "bicycle": "BICYCLE",
    "car": "CAR",
    "motorcycle": "MOTORCYCLE",
    "bus": "BUS",
    "truck": "TRUCK"
}

COLORS = {
    "bicycle": (200, 200, 200),
    "car": (0, 255, 0),
    "motorcycle": (0, 255, 255),
    "bus": (255, 0, 255),
    "truck": (0, 165, 255)
}

REAL_DISTANCE_METERS = 8.0


# =====================================================
# 6. DEFAULT STATISTICS
# =====================================================

def empty_stats():
    return {
        "car": 0,
        "motorcycle": 0,
        "bus": 0,
        "truck": 0,
        "bicycle": 0,
        "ambulance": 0,
        "police": 0,
        "fire_brigade": 0,
        "emergency": False,
        "priority": None,
        "phase": "WAITING",
        "green_time": 0,
        "mode": "NORMAL",
        "reason": "Start camera to begin",
        "fuel_saved": 0,
        "co2_saved": 0,
        "pcu_scores": {},
        "camera_resolution": "Waiting for camera"
    }


# =====================================================
# 7. TRAFFIC PROCESSOR
# =====================================================

class TrafficProcessor(VideoProcessorBase):

    def __init__(
        self,
        speed_limit=50,
        inference_size=320,
        inference_interval=5
    ):
        self.model = load_model()
        self.speed_limit = speed_limit
        self.inference_size = inference_size
        self.inference_interval = inference_interval

        self.lock = threading.Lock()
        self.frame_count = 0
        self.last_decision_time = 0

        self.vehicle_tracker = {}
        self.latest_stats = empty_stats()
        self.actual_resolution = "Waiting for camera"
        self.last_boxes = []

        self.last_counts = {
            "car": 0,
            "motorcycle": 0,
            "bus": 0,
            "truck": 0,
            "bicycle": 0
        }

        self.last_signal_data = {
            "phase": "WAITING",
            "green_time": 0,
            "mode": "NORMAL",
            "reason": "Waiting for camera",
            "fuel_saved": 0,
            "co2_saved": 0,
            "pcu_scores": {}
        }

        self.processing_error = None

    def recv(self, frame):
        image = frame.to_ndarray(format="bgr24")
        original_h, original_w = image.shape[:2]

        actual_resolution = f"{original_w} x {original_h}"
        with self.lock:
            self.actual_resolution = actual_resolution

        # Keep the incoming phone video at its requested size, but
        # send a smaller copy to YOLO to reduce CPU load.
        inference_scale = min(
            1.0,
            self.inference_size / max(original_w, original_h)
        )

        if inference_scale < 1.0:
            inference_image = cv2.resize(
                image,
                (
                    max(1, int(original_w * inference_scale)),
                    max(1, int(original_h * inference_scale))
                ),
                interpolation=cv2.INTER_AREA
            )
        else:
            inference_image = image.copy()

        inference_h, inference_w = inference_image.shape[:2]
        scale_x = original_w / inference_w
        scale_y = original_h / inference_h

        line_1_y = int(original_h * 0.35)
        line_2_y = int(original_h * 0.75)

        current_time = time.time()
        self.frame_count += 1
        should_infer = (
            self.frame_count % self.inference_interval == 1
        )

        if should_infer:
            try:
                results = self.model.track(
                    source=inference_image,
                    persist=True,
                    conf=0.40,
                    iou=0.45,
                    classes=TARGET_CLASSES,
                    imgsz=self.inference_size,
                    max_det=15,
                    device="cpu",
                    verbose=False
                )

                boxes_data = results[0].boxes
                detected_boxes = []

                live_counts = {
                    "car": 0,
                    "motorcycle": 0,
                    "bus": 0,
                    "truck": 0,
                    "bicycle": 0
                }

                if boxes_data is not None and len(boxes_data) > 0:
                    boxes = (
                        boxes_data.xyxy.cpu()
                        .numpy()
                        .astype(float)
                    )

                    classes = (
                        boxes_data.cls.cpu()
                        .numpy()
                        .astype(int)
                    )

                    if boxes_data.id is not None:
                        ids = (
                            boxes_data.id.cpu()
                            .numpy()
                            .astype(int)
                        )
                    else:
                        ids = np.arange(len(boxes))

                    for box, class_id, track_id in zip(
                        boxes, classes, ids
                    ):
                        vehicle_type = VEHICLE_NAMES.get(class_id)
                        if vehicle_type is None:
                            continue

                        x1 = int(box[0] * scale_x)
                        y1 = int(box[1] * scale_y)
                        x2 = int(box[2] * scale_x)
                        y2 = int(box[3] * scale_y)

                        x1 = max(0, min(original_w - 1, x1))
                        x2 = max(0, min(original_w - 1, x2))
                        y1 = max(0, min(original_h - 1, y1))
                        y2 = max(0, min(original_h - 1, y2))

                        if x2 <= x1 or y2 <= y1:
                            continue

                        live_counts[vehicle_type] += 1
                        center_y = int((y1 + y2) / 2)

                        if track_id not in self.vehicle_tracker:
                            self.vehicle_tracker[track_id] = {
                                "start_time": None,
                                "speed": None
                            }

                        tracker = self.vehicle_tracker[track_id]

                        if (
                            abs(center_y - line_1_y) < 15
                            and tracker["start_time"] is None
                        ):
                            tracker["start_time"] = current_time

                        elif (
                            abs(center_y - line_2_y) < 15
                            and tracker["start_time"] is not None
                            and tracker["speed"] is None
                        ):
                            elapsed = (
                                current_time - tracker["start_time"]
                            )

                            if elapsed > 0.1:
                                tracker["speed"] = round(
                                    (REAL_DISTANCE_METERS / elapsed) * 3.6,
                                    1
                                )

                        detected_boxes.append({
                            "box": (x1, y1, x2, y2),
                            "type": vehicle_type,
                            "id": int(track_id),
                            "speed": tracker["speed"]
                        })

                self.last_boxes = detected_boxes
                self.last_counts = live_counts
                self.processing_error = None

                if len(self.vehicle_tracker) > 1000:
                    self.vehicle_tracker.clear()

            except Exception as error:
                self.processing_error = str(error)
                print("AI inference error:", error)

        # Draw detection lines.
        cv2.line(
            image,
            (0, line_1_y),
            (original_w, line_1_y),
            (255, 120, 0),
            2
        )
        cv2.line(
            image,
            (0, line_2_y),
            (original_w, line_2_y),
            (0, 0, 255),
            2
        )

        cv2.putText(
            image,
            "LINE 1",
            (10, max(25, line_1_y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (255, 120, 0),
            2
        )
        cv2.putText(
            image,
            "LINE 2",
            (10, max(25, line_2_y - 10)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.65,
            (0, 0, 255),
            2
        )

        # Draw vehicle boxes.
        for item in self.last_boxes:
            x1, y1, x2, y2 = item["box"]
            vehicle_type = item["type"]
            track_id = item["id"]
            speed = item["speed"]
            color = COLORS[vehicle_type]

            if speed is None:
                speed_label = "Measuring..."
            else:
                speed_label = f"{speed} km/h"
                if speed > self.speed_limit:
                    speed_label += " OVERSPEED"
                    color = (0, 0, 255)

            label = (
                f"#{track_id} "
                f"{DISPLAY_NAMES[vehicle_type]} | {speed_label}"
            )

            cv2.rectangle(
                image,
                (x1, y1),
                (x2, y2),
                color,
                2
            )
            cv2.putText(
                image,
                label,
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                color,
                2
            )

        # Adaptive traffic signal decision.
        if current_time - self.last_decision_time >= 2.0:
            north_vehicles = {
                "car": self.last_counts["car"],
                "motorcycle": self.last_counts["motorcycle"],
                "bus": self.last_counts["bus"],
                "truck": self.last_counts["truck"]
            }

            traffic_state = {
                "NORTH": {
                    "vehicles": north_vehicles,
                    "emergency": False
                },
                "SOUTH": {
                    "vehicles": {
                        "car": 4,
                        "motorcycle": 6,
                        "bus": 1,
                        "truck": 0
                    },
                    "emergency": False
                },
                "EAST": {
                    "vehicles": {
                        "car": 2,
                        "motorcycle": 3,
                        "bus": 0,
                        "truck": 0
                    },
                    "emergency": False
                },
                "WEST": {
                    "vehicles": {
                        "car": 1,
                        "motorcycle": 2,
                        "bus": 0,
                        "truck": 0
                    },
                    "emergency": False
                }
            }

            try:
                decision = decide_signal_phase(traffic_state)
                self.last_signal_data = {
                    "phase": decision["target_phase"],
                    "green_time": decision["green_time"],
                    "mode": decision["mode"],
                    "reason": decision["reason"],
                    "fuel_saved": decision["fuel_saved_liters"],
                    "co2_saved": decision["co2_saved_kg"],
                    "pcu_scores": decision["pcu_scores"]
                }
            except Exception as error:
                print("Traffic logic error:", error)
                self.last_signal_data = {
                    "phase": "ERROR",
                    "green_time": 0,
                    "mode": "ERROR",
                    "reason": str(error),
                    "fuel_saved": 0,
                    "co2_saved": 0,
                    "pcu_scores": {}
                }

            self.last_decision_time = current_time

        # Update dashboard statistics.
        with self.lock:
            self.latest_stats = {
                **self.last_counts,
                "ambulance": 0,
                "police": 0,
                "fire_brigade": 0,
                "emergency": False,
                "priority": None,
                **self.last_signal_data,
                "camera_resolution": self.actual_resolution
            }

        if self.processing_error:
            cv2.putText(
                image,
                "AI processing retrying...",
                (10, original_h - 15),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 0, 255),
                2
            )

        return av.VideoFrame.from_ndarray(
            image,
            format="bgr24"
        )


# =====================================================
# 8. SIDEBAR SETTINGS + ALL QUALITY OPTIONS
# =====================================================

st.sidebar.header("🕹️ System Controls")

speed_limit = st.sidebar.slider(
    "Speed Limit (km/h)",
    min_value=30,
    max_value=80,
    value=50
)

camera_direction = st.sidebar.selectbox(
    "Select Camera",
    ["Back Camera", "Front Camera"],
    key="camera_direction_v2"
)

facing_mode = (
    "environment"
    if camera_direction == "Back Camera"
    else "user"
)

st.sidebar.divider()
st.sidebar.subheader("📷 Camera Quality")

# Balanced is the phone-friendly default. HD / Full HD / 2K / 4K
# remain available, but use lower FPS to reduce mobile data and load.
QUALITY_SETTINGS = {
    "Balanced Recommendation (480p)": {
        "width": 854,
        "height": 480,
        "fps": 8
    },
    "144p - Very Low Data": {
        "width": 256,
        "height": 144,
        "fps": 8
    },
    "240p - Low Data": {
        "width": 426,
        "height": 240,
        "fps": 10
    },
    "360p - Smooth": {
        "width": 640,
        "height": 360,
        "fps": 10
    },
    "480p - Standard": {
        "width": 854,
        "height": 480,
        "fps": 10
    },
    "720p - HD": {
        "width": 1280,
        "height": 720,
        "fps": 8
    },
    "1080p - Full HD": {
        "width": 1920,
        "height": 1080,
        "fps": 5
    },
    "1440p - 2K": {
        "width": 2560,
        "height": 1440,
        "fps": 3
    },
    "2160p - 4K": {
        "width": 3840,
        "height": 2160,
        "fps": 2
    }
}

quality_mode = st.sidebar.selectbox(
    "Choose video quality",
    options=list(QUALITY_SETTINGS.keys()),
    index=0,
    key="camera_quality_mode_mobile_v3"
)

camera_settings = QUALITY_SETTINGS[quality_mode]

st.sidebar.caption(
    "Phone ke liye Balanced ya 480p se start karein. "
    "720p HD aur usse upar ki quality par lag/data badh sakta hai."
)
st.sidebar.caption(
    "Selected resolution ek request hai. Actual quality phone, "
    "browser, network aur server par depend karegi."
)


# =====================================================
# 9. LIVE CAMERA
# =====================================================

st.subheader("📹 Live Traffic Camera")

st.info(
    "START dabayein aur browser camera permission Allow karein. "
    "Quality badalne ke baad camera reconnect ho sakta hai."
)

rtc_configuration = {
    "iceServers": [
        {
            "urls": ["stun:stun.l.google.com:19302"]
        }
    ]
}

ctx = webrtc_streamer(
    key=(
        f"sih-traffic-camera-mobile-v3-"
        f"{camera_direction}-"
        f"{quality_mode}"
    ),
    mode=WebRtcMode.SENDRECV,
    rtc_configuration=rtc_configuration,
    media_stream_constraints={
        "video": {
            "facingMode": facing_mode,
            "width": {
                "ideal": camera_settings["width"]
            },
            "height": {
                "ideal": camera_settings["height"]
            },
            "frameRate": {
                "ideal": camera_settings["fps"],
                "max": camera_settings["fps"]
            }
        },
        "audio": False
    },
    video_processor_factory=lambda: TrafficProcessor(
        speed_limit=speed_limit,
        inference_size=320,
        inference_interval=5
    ),
    async_processing=True
)

st.caption(
    f"Selected Quality: {quality_mode} | "
    f"Requested Resolution: "
    f"{camera_settings['width']} x "
    f"{camera_settings['height']} | "
    f"Requested FPS: {camera_settings['fps']}"
)

if ctx.video_processor is not None:
    processor = ctx.video_processor
    with processor.lock:
        current_resolution = processor.actual_resolution

    st.success(
        f"Actual Camera Resolution: {current_resolution}"
    )
else:
    st.info(
        "Camera start hone ke baad actual resolution yahan dikhega."
    )


# =====================================================
# 10. DASHBOARD REFRESH
# =====================================================

# A 15-second refresh keeps dashboard figures updated while
# avoiding unnecessary frequent page reruns on mobile.
st_autorefresh(
    interval=15000,
    limit=None,
    key="traffic_dashboard_refresh_mobile_v2"
)


# =====================================================
# 11. READ LIVE STATISTICS
# =====================================================

stats = empty_stats()

if ctx.video_processor is not None:
    processor = ctx.video_processor
    with processor.lock:
        stats = processor.latest_stats.copy()


# =====================================================
# 12. VEHICLE COUNTS
# =====================================================

st.divider()
st.subheader("🚗 Live Vehicle Detection")

col1, col2, col3, col4 = st.columns(4)
col1.metric("Cars", stats["car"])
col2.metric("Motorcycles", stats["motorcycle"])
col3.metric("Buses", stats["bus"])
col4.metric("Trucks", stats["truck"])

col5, col6, col7 = st.columns(3)
col5.metric("Bicycles", stats["bicycle"])
col6.metric("Ambulances", "Disabled")
col7.metric("Police", "Disabled")

st.caption(
    "Emergency vehicle recognition is temporarily disabled. "
    "This version focuses on camera stability and vehicle detection."
)


# =====================================================
# 13. SMART SIGNAL CONTROLLER
# =====================================================

st.divider()
st.subheader("🚦 Smart Signal Controller")

signal_col1, signal_col2 = st.columns(2)
signal_col1.metric(
    "Target Green Phase",
    stats["phase"]
)
signal_col2.metric(
    "Allocated Green Time",
    f"{stats['green_time']} seconds"
)

if stats["phase"] == "ERROR":
    st.error(
        "Traffic logic error: " + str(stats["reason"])
    )
elif stats["phase"] != "WAITING":
    st.success(
        "🟢 ADAPTIVE TRAFFIC FLOW: " + str(stats["reason"])
    )
else:
    st.info(
        "Camera start karein, traffic analysis shuru hoga."
    )


# =====================================================
# 14. TRAFFIC DENSITY CHART
# =====================================================

st.divider()
st.subheader("📊 Traffic Density Analytics")

if stats["pcu_scores"]:
    df = pd.DataFrame({
        "Approach": list(stats["pcu_scores"].keys()),
        "PCU Density": list(stats["pcu_scores"].values())
    })

    fig = px.bar(
        df,
        x="Approach",
        y="PCU Density",
        color="Approach",
        title="Traffic Density by Direction"
    )
    fig.update_layout(
        margin=dict(l=10, r=10, t=40, b=10)
    )
    st.plotly_chart(
        fig,
        use_container_width=True
    )
else:
    st.info(
        "Traffic density chart camera start hone ke baad dikhega."
    )


# =====================================================
# 15. ENVIRONMENTAL IMPACT
# =====================================================

st.divider()
st.subheader("🌱 Environmental Impact")

save_col1, save_col2 = st.columns(2)
save_col1.metric(
    "Estimated Fuel Saved",
    f"{stats['fuel_saved']} L"
)
save_col2.metric(
    "Estimated CO2 Avoided",
    f"{stats['co2_saved']} kg"
)


# =====================================================
# 16. FOOTER
# =====================================================

st.divider()

st.caption(
    "AI Smart Traffic Command Center | SIH1607 | "
    "YOLOv8n | OpenCV | Streamlit | WebRTC"
)
st.caption("Made by Team Tech Titans")
st.caption(
    "Important: Speed values are estimates and require proper "
    "camera calibration. Other road directions currently use "
    "sample traffic values. Signal recommendations are software "
    "analytics, not direct control of real traffic lights."
)
st.caption(
    "Camera quality depends on the phone camera, browser, "
    "network connection and cloud server capacity."
)
