import streamlit as st
import cv2
import av

from streamlit_webrtc import webrtc_streamer, VideoProcessorBase

# ---------------- Page Settings ----------------
st.set_page_config(
    page_title="Face Detection System",
    page_icon="🎥",
    layout="wide"
)

# ---------------- Haar Cascade ----------------
face_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
)

# ---------------- Video Processor ----------------
class VideoProcessor(VideoProcessorBase):

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")

        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

        faces = face_cascade.detectMultiScale(
            gray,
            scaleFactor=1.3,
            minNeighbors=5
        )

        detected = 0

        for (x, y, w, h) in faces:
            detected = 1
            cv2.rectangle(
                img,
                (x, y),
                (x + w, y + h),
                (0, 255, 0),
                2
            )

        cv2.putText(
            img,
            f"Status: {detected}",
            (20, 40),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 0) if detected else (0, 0, 255),
            2
        )

        return av.VideoFrame.from_ndarray(img, format="bgr24")

# ---------------- Title ----------------
st.markdown(
    """
    <h1 style='text-align:center;color:#1E88E5;font-size:60px;'>
    🎥 Face Detection System
    </h1>
    """,
    unsafe_allow_html=True
)

st.markdown(
    """
    <p style='text-align:center;font-size:26px;color:gray;'>
    Real-Time Face Detection using OpenCV & Streamlit
    </p>
    """,
    unsafe_allow_html=True
)

st.divider()

# ---------------- Layout ----------------
left, right = st.columns([3, 1])

with left:
    st.subheader("📷 Live Camera")

    webrtc_streamer(
        key="face-detection",
        video_processor_factory=VideoProcessor,
        media_stream_constraints={"video": True, "audio": False},
    )

with right:
    st.subheader("📊 Detection Status")

    st.info("""
    **Green Rectangle** → Face Detected

    **Status: 1** → Face Present

    **Status: 0** → No Face
    """)