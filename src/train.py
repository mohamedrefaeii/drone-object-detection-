from ultralytics import YOLO
import os

def train_model(data_yaml='data.yaml', epochs=100, imgsz=640, model_path='yolov5s.pt'):
    # Load model
    model = YOLO(model_path)

    # Train the model
    results = model.train(
        data=data_yaml,
        epochs=epochs,
        imgsz=imgsz,
        batch=16,
        name='drone_detection'
    )

    # Save the trained model
    model.save('models/drone_yolo.pt')

    print("Training completed. Model saved to models/drone_yolo.pt")
    return results

if __name__ == "__main__":
    # Assume data.yaml is prepared
    train_model()
