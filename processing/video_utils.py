import cv2
import numpy as np
from processing.faceswap import FaceSwapper
import time

class VideoProcessor:
    def __init__(self):
        self.swapper = FaceSwapper()

    def add_watermark(self, frame, text="DEMO - PYTHON 101 PROJECT"):
        h, w = frame.shape[:2]
        cv2.putText(frame, text, (int(w*0.05), int(h*0.95)), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
        return frame

    def process_video_face_swap(self, source_img_path, target_video_path, output_path, progress_callback=None):
        """
        Swaps face from source_img into every frame of target_video.
        """
        # Load Source Face
        source_img = cv2.imread(source_img_path)
        if source_img is None:
            return False, "Could not load source image"

        # Open Video
        cap = cv2.VideoCapture(target_video_path)
        if not cap.isOpened():
            return False, "Could not open video"

        width  = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps    = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # Writer
        fourcc = cv2.VideoWriter_fourcc(*'mp4v') # or 'avc1' or 'XVID'
        out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

        frame_count = 0
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Swap
            try:
                # This might be slow!
                processed_frame = self.swapper.swap_faces(source_img, frame)
            except Exception as e:
                print(f"Frame {frame_count} swap failed: {e}")
                processed_frame = frame
            
            # Watermark
            processed_frame = self.add_watermark(processed_frame)

            out.write(processed_frame)
            
            frame_count += 1
            if progress_callback:
                progress_callback(frame_count, total_frames)

        cap.release()
        out.release()
        return True, "Processing Complete"
