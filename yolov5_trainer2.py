import torch
import cv2
import numpy as np
import os
import subprocess
import yaml
import argparse
import requests
from PIL import Image
import glob

class YOLOv5CustomTrainer:
    def __init__(self):
        # COCO class names (80 classes that YOLOv5 is pre-trained on)
        self.coco_classes = [
            'person', 'bicycle', 'car', 'motorcycle', 'airplane', 'bus', 'train', 'truck', 'boat',
            'traffic light', 'fire hydrant', 'stop sign', 'parking meter', 'bench', 'bird', 'cat',
            'dog', 'horse', 'sheep', 'cow', 'elephant', 'bear', 'zebra', 'giraffe', 'backpack',
            'umbrella', 'handbag', 'tie', 'suitcase', 'frisbee', 'skis', 'snowboard', 'sports ball',
            'kite', 'baseball bat', 'baseball glove', 'skateboard', 'surfboard', 'tennis racket',
            'bottle', 'wine glass', 'cup', 'fork', 'knife', 'spoon', 'bowl', 'banana', 'apple',
            'sandwich', 'orange', 'broccoli', 'carrot', 'hot dog', 'pizza', 'donut', 'cake', 'chair',
            'couch', 'potted plant', 'bed', 'dining table', 'toilet', 'tv', 'laptop', 'mouse', 'remote',
            'keyboard', 'cell phone', 'microwave', 'oven', 'toaster', 'sink', 'refrigerator', 'book',
            'clock', 'vase', 'scissors', 'teddy bear', 'hair drier', 'toothbrush'
        ]
        
        # Our target classes with their COCO indices
        self.target_classes = {
            'person': 0,
            'bottle': 39,
            'cell phone': 67,
            'laptop': 63,
            'chair': 56
        }
        
        self.setup_done = False
        
        # Define realistic weight ranges for each object (in kg)
        self.weight_ranges = {
            'person': (50, 100),      # Average adult weight range
            'bottle': (0.5, 2),       # Typical bottle weight
            'cell phone': (0.15, 0.25), # Smartphone weight
            'laptop': (1.5, 3),       # Laptop weight
            'chair': (5, 20)          # Chair weight range
        }
        
    def setup_environment(self):
        """Install required packages"""
        print("Setting up environment...")
        
        try:
            # Install required packages
            subprocess.run(['pip', 'install', 'ultralytics', 'opencv-python'], 
                          check=True, capture_output=True)
            
            print("Environment setup complete!")
            self.setup_done = True
            return True
        except subprocess.CalledProcessError as e:
            print(f"Error during setup: {e}")
            return False
    
    def estimate_weight(self, class_name, bbox_size, image_size):
        """Estimate realistic weight based on object class and size"""
        if class_name not in self.weight_ranges:
            return "N/A"
        
        min_weight, max_weight = self.weight_ranges[class_name]
        
        # Calculate a weight based on bounding box size
        bbox_area = bbox_size[0] * bbox_size[1]
        image_area = image_size[0] * image_size[1]
        size_ratio = bbox_area / image_area
        
        # Generate a weight within the realistic range based on size
        if class_name == 'person':
            # For people, weight varies more with size
            weight = min_weight + (max_weight - min_weight) * min(size_ratio * 2.5, 1.0)
        elif class_name == 'chair':
            # For chairs, weight varies with size
            weight = min_weight + (max_weight - min_weight) * min(size_ratio * 1.5, 1.0)
        else:
            # For other objects, use average weight
            weight = (min_weight + max_weight) / 2
        
        return f"{weight:.1f}kg"
    
    def test_on_webcam(self, weights_path='yolov5s.pt'):
        """Test the trained model on webcam feed with realistic weight estimates"""
        from ultralytics import YOLO
        
        # Load model
        try:
            if weights_path.endswith('yolov5s.pt'):
                model = YOLO('yolov5s.pt')
            else:
                model = YOLO(weights_path)
        except Exception as e:
            print(f"Error loading model: {e}")
            print("Using default YOLOv5s")
            model = YOLO('yolov5s.pt')
        
        # Set up webcam
        cap = cv2.VideoCapture(0)
        
        if not cap.isOpened():
            print("Error: Could not open webcam. Using test image instead.")
            # Create a test image
            test_image = np.zeros((480, 640, 3), dtype=np.uint8)
            cv2.putText(test_image, "No webcam found", (50, 240), 
                       cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            cv2.imshow('YOLOv5 Object Detection', test_image)
            cv2.waitKey(3000)
            cv2.destroyAllWindows()
            return
        
        print("Press 'q' to quit webcam feed")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("Error: Failed to capture image.")
                break
            
            # Run inference
            results = model(frame)
            
            # Create a copy of the frame for drawing
            display_frame = frame.copy()
            height, width = display_frame.shape[:2]
            
            # Process each detection
            for result in results:
                for box in result.boxes:
                    # Get bounding box coordinates
                    x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
                    
                    # Get class ID and confidence
                    class_id = int(box.cls[0].cpu().numpy())
                    conf = float(box.conf[0].cpu().numpy())
                    
                    # Only process if confidence is high enough
                    if conf < 0.5:
                        continue
                    
                    # Get class name from COCO classes
                    if class_id < len(self.coco_classes):
                        class_name = self.coco_classes[class_id]
                    else:
                        class_name = f"class_{class_id}"
                    
                    # Only show our target classes
                    if class_name not in self.target_classes:
                        continue
                    
                    # Calculate bounding box size
                    bbox_width = x2 - x1
                    bbox_height = y2 - y1
                    
                    # Estimate weight
                    weight = self.estimate_weight(class_name, (bbox_width, bbox_height), (width, height))
                    
                    # Draw bounding box
                    cv2.rectangle(display_frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 0), 2)
                    
                    # Create label with weight
                    label = f"{class_name} {weight}"
                    
                    # Put text label
                    cv2.putText(display_frame, label, (int(x1), int(y1) - 10),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
            
            # Display
            cv2.imshow('YOLOv5 Object Detection with Weight Estimates - Press Q to quit', display_frame)
            
            # Exit on 'q' press
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()

def main():
    trainer = YOLOv5CustomTrainer()
    
    parser = argparse.ArgumentParser(description='YOLOv5 Object Detection with Weight Estimates')
    parser.add_argument('--mode', type=str, default='webcam', 
                       choices=['setup', 'webcam'], 
                       help='Mode: setup environment or test on webcam')
    parser.add_argument('--weights', type=str, default='yolov5s.pt', 
                       help='Path to weights file for webcam mode')
    
    args = parser.parse_args()
    
    if args.mode == 'setup':
        trainer.setup_environment()
    elif args.mode == 'webcam':
        trainer.test_on_webcam(args.weights)

if __name__ == '__main__':
    main()q