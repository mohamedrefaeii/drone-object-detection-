import cv2
from ultralytics import YOLO

def detect_objects(video_source=0, model_path='models/drone_yolo.pt'):
    # Load the trained model
    model = YOLO(model_path)

    # Open video source (0 for webcam, or path to video file)
    cap = cv2.VideoCapture(video_source)

    if not cap.isOpened():
        print("Error: Could not open video source")
        return

    print("Starting real-time object detection. Press 'q' to quit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Perform detection
        results = model(frame, conf=0.5)  # Confidence threshold

        # Annotate frame with detections
        annotated_frame = results[0].plot()

        # Display the frame
        cv2.imshow('Real-Time Object Detection', annotated_frame)

        # Break loop on 'q' key press
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    # Release resources
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    detect_objects()
