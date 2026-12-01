
import streamlit as st
import cv2
import time
import numpy as np
import pandas as pd
import plotly.express as px
import threading
import av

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
    page_title="AI Smart Traffic Command Center",
    page_icon="🚦",
    layout="wide"
)

st.title("🚦 AI Smart Traffic Command Center")
st.caption(
    "Adaptive Traffic Detection | Emergency Recognition | "
    "Smart Signal Analytics"
)


# =====================================================
# 2. EASY OCR IMPORT
# =====================================================

try:
    import easyocr
    HAS_EASYOCR = True
except ImportError:
    HAS_EASYOCR = False


# =====================================================
# 3. LOAD AI MODELS
# =====================================================

@st.cache_resource
def load_models():

    model = YOLO("yolov8s.pt")

    ocr = None

    if HAS_EASYOCR:
        try:
            ocr = easyocr.Reader(["en"], gpu=False)
        except Exception as error:
            print("OCR loading error:", error)

    return model, ocr


# =====================================================
# 4. VEHICLE CONFIGURATION
# =====================================================

TARGET_CLASSES = [1, 2, 3, 5, 7]

VARIANT_CONFIG = {

    "ambulance": {
        "color": (0, 0, 255),
        "display": "AMBULANCE"
    },

    "police": {
        "color": (255, 140, 0),
        "display": "POLICE"
    },

    "fire_brigade": {
        "color": (0, 69, 255),
        "display": "FIRE BRIGADE"
    },

    "car": {
        "color": (0, 255, 0),
        "display": "CAR"
    },

    "motorcycle": {
        "color": (0, 255, 255),
        "display": "MOTORCYCLE"
    },

    "bus": {
        "color": (255, 0, 255),
        "display": "BUS"
    },

    "truck": {
        "color": (0, 165, 255),
        "display": "TRUCK"
    },

    "bicycle": {
        "color": (200, 200, 200),
        "display": "BICYCLE"
    }
}

LINE_1_Y = 140
LINE_2_Y = 320

# Approximate calibration distance.
# Real speed measurement needs camera calibration.
REAL_DISTANCE_METERS = 8.0


# =====================================================
# 5. DEFAULT ANALYTICS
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
        "pcu_scores": {}
    }


# =====================================================
# 6. TRAFFIC PROCESSOR
# =====================================================

class TrafficProcessor(VideoProcessorBase):

    def __init__(self, speed_limit=50):

        self.model, self.ocr_reader = load_models()

        self.speed_limit = speed_limit

        self.vehicle_tracker = {}
        self.classification_cache = {}

        self.last_decision_time = 0

        self.lock = threading.Lock()

        self.latest_stats = empty_stats()


    # =================================================
    # VEHICLE TYPE IDENTIFICATION
    # =================================================

    def identify_variant(self, crop, base_type, track_id):

        if track_id in self.classification_cache:
            return self.classification_cache[track_id]

        h, w = crop.shape[:2]

        if h < 40 or w < 40:
            return base_type

        # Fire brigade colour check

        if base_type in ["truck", "bus"]:

            hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)

            red1 = cv2.inRange(
                hsv,
                np.array([0, 100, 100]),
                np.array([10, 255, 255])
            )

            red2 = cv2.inRange(
                hsv,
                np.array([170, 100, 100]),
                np.array([180, 255, 255])
            )

            red_ratio = cv2.countNonZero(
                red1 + red2
            ) / (h * w + 1e-5)

            if red_ratio > 0.18:

                self.classification_cache[track_id] = "fire_brigade"

                return "fire_brigade"

        # Roof beacon detection

        roof = crop[0:int(h * 0.35), :]

        if roof.size == 0:
            return base_type

        hsv_roof = cv2.cvtColor(
            roof,
            cv2.COLOR_BGR2HSV
        )

        roof_area = roof.shape[0] * roof.shape[1] + 1e-5

        red_mask = (
            cv2.inRange(
                hsv_roof,
                np.array([0, 120, 130]),
                np.array([10, 255, 255])
            )
            +
            cv2.inRange(
                hsv_roof,
                np.array([170, 120, 130]),
                np.array([180, 255, 255])
            )
        )

        blue_mask = cv2.inRange(
            hsv_roof,
            np.array([100, 140, 110]),
            np.array([135, 255, 255])
        )

        has_red = (
            cv2.countNonZero(red_mask) / roof_area > 0.04
        )

        has_blue = (
            cv2.countNonZero(blue_mask) / roof_area > 0.04
        )

        # Ambulance OCR check

        if has_red and self.ocr_reader is not None:

            gray = cv2.cvtColor(
                crop,
                cv2.COLOR_BGR2GRAY
            )

            text = " ".join(
                self.ocr_reader.readtext(gray, detail=0)
            ).lower().replace(" ", "")

            if any(
                word in text
                for word in ["ambulance", "ecnalubma", "ambul", "ambu"]
            ):

                self.classification_cache[track_id] = "ambulance"

                return "ambulance"

        # Police OCR check

        if has_blue and self.ocr_reader is not None:

            gray = cv2.cvtColor(
                crop,
                cv2.COLOR_BGR2GRAY
            )

            text = " ".join(
                self.ocr_reader.readtext(gray, detail=0)
            ).lower().replace(" ", "")

            if any(
                word in text
                for word in ["police", "pcr", "112"]
            ):

                self.classification_cache[track_id] = "police"

                return "police"

        # Fallback when OCR is unavailable.
        # Beacon colour alone is not sufficient verification.

        self.classification_cache[track_id] = base_type

        return base_type


    # =================================================
    # PROCESS PHONE OR LAPTOP CAMERA FRAME
    # =================================================

    def recv(self, frame):

        image = frame.to_ndarray(format="bgr24")

        image = cv2.resize(
            image,
            (720, 440)
        )

        h, w = image.shape[:2]

        current_time = time.time()

        results = self.model.track(
            source=image,
            persist=True,
            conf=0.32,
            iou=0.45,
            classes=TARGET_CLASSES,
            verbose=False
        )

        # Detection lines

        cv2.line(
            image,
            (0, LINE_1_Y),
            (w, LINE_1_Y),
            (255, 120, 0),
            2
        )

        cv2.line(
            image,
            (0, LINE_2_Y),
            (w, LINE_2_Y),
            (0, 0, 255),
            2
        )

        live_counts = {

            "car": 0,
            "motorcycle": 0,
            "bus": 0,
            "truck": 0,
            "bicycle": 0,

            "ambulance": 0,
            "police": 0,
            "fire_brigade": 0
        }

        emergency_detected = False

        priority_tag = None

        boxes_data = results[0].boxes

        if (
            boxes_data is not None
            and boxes_data.id is not None
        ):

            boxes = boxes_data.xyxy.cpu().numpy().astype(int)

            ids = boxes_data.id.cpu().numpy().astype(int)

            classes = boxes_data.cls.cpu().numpy().astype(int)

            for box, track_id, class_id in zip(
                boxes,
                ids,
                classes
            ):

                x1, y1, x2, y2 = box

                base_type = self.model.names[class_id]

                crop = image[
                    max(0, y1):min(h, y2),
                    max(0, x1):min(w, x2)
                ]

                if crop.size == 0:
                    continue

                vehicle_type = self.identify_variant(
                    crop,
                    base_type,
                    track_id
                )

                if vehicle_type in live_counts:

                    live_counts[vehicle_type] += 1

                # Emergency detection

                if vehicle_type in [
                    "ambulance",
                    "fire_brigade"
                ]:

                    emergency_detected = True

                    priority_tag = vehicle_type

                elif (
                    vehicle_type == "police"
                    and not emergency_detected
                ):

                    priority_tag = "police"

                config = VARIANT_CONFIG.get(
                    vehicle_type,
                    VARIANT_CONFIG["car"]
                )

                color = config["color"]

                center_y = int((y1 + y2) / 2)

                if track_id not in self.vehicle_tracker:

                    self.vehicle_tracker[track_id] = {

                        "start_time": None,
                        "speed": None
                    }

                tracker = self.vehicle_tracker[track_id]

                # First detection line

                if (
                    LINE_1_Y - 15 <= center_y <= LINE_1_Y + 15
                    and tracker["start_time"] is None
                ):

                    tracker["start_time"] = current_time

                # Second detection line

                elif (
                    LINE_2_Y - 15 <= center_y <= LINE_2_Y + 15
                ):

                    if (
                        tracker["start_time"] is not None
                        and tracker["speed"] is None
                    ):

                        elapsed = (
                            current_time - tracker["start_time"]
                        )

                        if elapsed > 0.08:

                            tracker["speed"] = round(
                                (
                                    REAL_DISTANCE_METERS / elapsed
                                ) * 3.6,
                                1
                            )

                speed = tracker["speed"]

                speed_label = (
                    f"{speed} km/h"
                    if speed is not None
                    else "Measuring..."
                )

                if (
                    speed is not None
                    and speed > self.speed_limit
                ):

                    speed_label += " [OVERSPEED]"

                    color = (0, 0, 255)

                cv2.rectangle(
                    image,
                    (x1, y1),
                    (x2, y2),
                    color,
                    2
                )

                label = (
                    f"#{track_id} "
                    f"{config['display']} | {speed_label}"
                )

                cv2.putText(
                    image,
                    label,
                    (x1, max(15, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.40,
                    color,
                    1
                )

        # =============================================
        # ADAPTIVE TRAFFIC SIGNAL DECISION
        # =============================================

        if current_time - self.last_decision_time > 1.0:

            # Only the four vehicle types expected by
            # the existing traffic_logic.py are passed.

            north_vehicles = {

                "car": live_counts["car"],

                "motorcycle": live_counts["motorcycle"],

                "bus": live_counts["bus"],

                "truck": live_counts["truck"]
            }

            traffic_state = {

                "NORTH": {

                    "vehicles": north_vehicles,

                    "emergency": emergency_detected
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

                signal_data = {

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

                signal_data = {

                    "phase": "ERROR",

                    "green_time": 0,

                    "mode": "ERROR",

                    "reason": str(error),

                    "fuel_saved": 0,

                    "co2_saved": 0,

                    "pcu_scores": {}
                }

            self.last_decision_time = current_time

        else:

            # Preserve the last signal decision

            with self.lock:

                signal_data = {

                    "phase": self.latest_stats["phase"],

                    "green_time": self.latest_stats["green_time"],

                    "mode": self.latest_stats["mode"],

                    "reason": self.latest_stats["reason"],

                    "fuel_saved": self.latest_stats["fuel_saved"],

                    "co2_saved": self.latest_stats["co2_saved"],

                    "pcu_scores": self.latest_stats["pcu_scores"]
                }

        # =============================================
        # UPDATE LIVE STATISTICS EVERY FRAME
        # =============================================

        with self.lock:

            self.latest_stats = {

                **live_counts,

                "emergency": emergency_detected,

                "priority": priority_tag,

                **signal_data
            }

        return av.VideoFrame.from_ndarray(
            image,
            format="bgr24"
        )


# =====================================================
# 7. SIDEBAR SETTINGS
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
    [
        "Back Camera",
        "Front Camera"
    ]
)

facing_mode = (
    "environment"
    if camera_direction == "Back Camera"
    else "user"
)


# =====================================================
# 8. LIVE CAMERA
# =====================================================

st.subheader("📹 Live Traffic Camera")

st.info(
    "START button dabayein. Browser camera permission maangega. "
    "Permission Allow karein."
)

rtc_configuration = {

    "iceServers": [

        {
            "urls": [
                "stun:stun.l.google.com:19302"
            ]
        }

    ]
}

ctx = webrtc_streamer(

    key=f"traffic-camera-{camera_direction}-{speed_limit}",

    mode=WebRtcMode.SENDRECV,

    rtc_configuration=rtc_configuration,

    media_stream_constraints={

        "video": {
            "facingMode": facing_mode
        },

        "audio": False
    },

    video_processor_factory=lambda: TrafficProcessor(
        speed_limit=speed_limit
    ),

    async_processing=True
)


# =====================================================
# 9. AUTOMATIC DASHBOARD REFRESH
# =====================================================

st_autorefresh(
    interval=2000,
    limit=None,
    key="traffic_dashboard_refresh"
)


# =====================================================
# 10. READ LIVE STATISTICS
# =====================================================

stats = empty_stats()

if ctx.video_processor is not None:

    processor = ctx.video_processor

    with processor.lock:

        stats = processor.latest_stats.copy()


# =====================================================
# 11. VEHICLE COUNTS
# =====================================================

st.divider()

st.subheader("🚗 Live Vehicle Detection")

col1, col2, col3, col4 = st.columns(4)

col1.metric(
    "Cars",
    stats["car"]
)

col2.metric(
    "Motorcycles",
    stats["motorcycle"]
)

col3.metric(
    "Buses",
    stats["bus"]
)

col4.metric(
    "Trucks",
    stats["truck"]
)

col5, col6, col7 = st.columns(3)

col5.metric(
    "Ambulances",
    stats["ambulance"]
)

col6.metric(
    "Police",
    stats["police"]
)

col7.metric(
    "Fire Brigade",
    stats["fire_brigade"]
)


# =====================================================
# 12. TRAFFIC SIGNAL CONTROLLER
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

if stats["emergency"]:

    st.error(
        "🚨 EMERGENCY DETECTED: "
        + str(stats["priority"])
    )

elif stats["phase"] == "ERROR":

    st.error(
        "Traffic logic error: " + str(stats["reason"])
    )

elif stats["phase"] != "WAITING":

    st.success(
        "🟢 ADAPTIVE TRAFFIC FLOW: "
        + str(stats["reason"])
    )

else:

    st.info(
        "Camera start karein, traffic analysis shuru ho jayega."
    )


# =====================================================
# 13. TRAFFIC DENSITY CHART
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
        margin=dict(
            l=10,
            r=10,
            t=40,
            b=10
        )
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
# 14. ENVIRONMENTAL SAVINGS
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
# 15. FOOTER
# =====================================================

st.divider()

st.caption(
    "AI Smart Traffic Command Center | SIH1607 | "
    "Powered by YOLOv8, OpenCV, Streamlit and WebRTC"
)

st.caption(
    "Note: Speed values are estimates and require proper "
    "camera calibration. Signal recommendations are "
    "software analytics, not direct control of real traffic lights."
)
