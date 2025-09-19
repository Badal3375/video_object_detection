# app.py

import streamlit as st
from ultralytics import YOLO
import cv2
import numpy as np
from PIL import Image
import io

# Set the title of the Streamlit app
st.set_page_config(page_title="Object Detection with YOLOv8", layout="wide")
st.title("Object Detection with YOLOv8 📸")
st.write("Upload an image or use your webcam to detect objects in real-time.")

# --- Model Loading ---
@st.cache_resource
def load_model():
    """
    Loads the YOLOv8 model from the 'yolov8n.pt' file.
    Using @st.cache_resource ensures the model is loaded only once.
    """
    model = YOLO('yolov8n.pt')  # Using the nano version for speed
    return model

# Load the pre-trained YOLOv8 model
model = load_model()

# --- UI for Input Selection ---
st.sidebar.header("Configuration")
input_option = st.sidebar.radio(
    "Select Input Method:",
    ["Upload an Image", "Use Webcam"]
)

confidence_threshold = st.sidebar.slider(
    "Confidence Threshold", 0.0, 1.0, 0.45, 0.05
)

# --- Object Detection Logic ---
if input_option == "Upload an Image":
    uploaded_file = st.file_uploader("Choose an image...", type=["jpg", "jpeg", "png"])

    if uploaded_file is not None:
        # Read the uploaded image file
        bytes_data = uploaded_file.getvalue()
        image = Image.open(io.BytesIO(bytes_data))
        
        # Convert PIL image to OpenCV format (NumPy array)
        frame = np.array(image)
        # Convert RGB to BGR for OpenCV
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)

        st.image(image, caption='Original Image', use_column_width=True)
        
        st.write("")
        st.write("Detecting objects...")

        # Perform detection
        results = model(frame, conf=confidence_threshold)

        # Plot results on the image
        annotated_frame = results[0].plot()

        # Convert BGR back to RGB for displaying in Streamlit
        annotated_frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
        
        st.image(annotated_frame_rgb, caption='Detected Objects', use_column_width=True)

        # Extract and display detected object names
        detected_objects = []
        for result in results:
            for box in result.boxes:
                class_id = int(box.cls[0])
                object_name = model.names[class_id]
                detected_objects.append(object_name)

        if detected_objects:
            st.success(f"**Detected Objects:** {', '.join(set(detected_objects))}")
        else:
            st.warning("No objects detected with the current confidence threshold.")


elif input_option == "Use Webcam":
    st.write("Click the 'Take Photo' button to capture an image from your webcam.")
    
    # Use st.camera_input for webcam access
    img_file_buffer = st.camera_input("Take Photo")

    if img_file_buffer is not None:
        # Read the image file buffer
        bytes_data = img_file_buffer.getvalue()
        
        # Convert to a PIL Image
        image = Image.open(io.BytesIO(bytes_data))
        
        # Convert PIL Image to an OpenCV frame (NumPy array)
        frame = np.array(image)
        # Convert RGB to BGR for OpenCV
        frame = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
        
        st.write("Detecting objects...")

        # Perform detection
        results = model(frame, conf=confidence_threshold)

        # Plot results on the image
        annotated_frame = results[0].plot()

        # Convert BGR back to RGB for displaying in Streamlit
        annotated_frame_rgb = cv2.cvtColor(annotated_frame, cv2.COLOR_BGR2RGB)
        
        st.image(annotated_frame_rgb, caption='Detected Objects', use_column_width=True)
        
        # Extract and display detected object names
        detected_objects = []
        for result in results:
            for box in result.boxes:
                class_id = int(box.cls[0])
                object_name = model.names[class_id]
                detected_objects.append(object_name)
        
        if detected_objects:
            st.success(f"**Detected Objects:** {', '.join(set(detected_objects))}")
        else:
            st.warning("No objects detected with the current confidence threshold.")