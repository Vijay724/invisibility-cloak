import streamlit as st
from streamlit_webrtc import webrtc_streamer, VideoTransformerBase
import cv2
import numpy as np

st.title("🧙‍♂️ AI Invisibility Cloak")
st.write("1. Step out of frame and click 'Capture Background'.")
st.write("2. Step back in with a RED cloth!")

# Use session_state to store the background image
if "bg" not in st.session_state:
    st.session_state["bg"] = None

class VideoProcessor(VideoTransformerBase):
    def transform(self, frame):
        img = frame.to_ndarray(format="bgr24")
        img = np.flip(img, axis=1)

        # If background is captured, perform the magic
        if st.session_state["bg"] is not None:
            hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)

            # Red color detection
            lower_red_1 = np.array([0, 120, 70])
            upper_red_1 = np.array([10, 255, 255])
            mask1 = cv2.inRange(hsv, lower_red_1, upper_red_1)

            lower_red_2 = np.array([170, 120, 70])
            upper_red_2 = np.array([180, 255, 255])
            mask2 = cv2.inRange(hsv, lower_red_2, upper_red_2)

            mask_red = mask1 + mask2
            mask_red = cv2.morphologyEx(mask_red, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8), iterations=2)
            mask_red = cv2.dilate(mask_red, np.ones((3, 3), np.uint8), iterations=1)
            mask_not_red = cv2.bitwise_not(mask_red)

            res1 = cv2.bitwise_and(img, img, mask=mask_not_red)
            # Resize background to match current frame size if necessary
            bg = cv2.resize(st.session_state["bg"], (img.shape[1], img.shape[0]))
            res2 = cv2.bitwise_and(bg, bg, mask=mask_red)

            return cv2.addWeighted(res1, 1, res2, 1, 0)
        
        return img

# Streamer setup
ctx = webrtc_streamer(key="cloak", video_transformer_factory=VideoProcessor)

# Background Capture Button
if ctx.video_transformer:
    if st.button("Capture Background"):
        # We take the current frame from the transformer
        img = ctx.video_transformer.last_frame # You might need a small workaround here
        # For simplicity in this demo, we can use the snapshot feature:
        st.session_state["bg"] = ctx.video_transformer.transform(ctx.video_transformer.last_frame)
        st.success("Background captured!")