import cv2
import time

class VideoReader:
    def __init__(self, path, target_fps=30):
        self.path = path
        self.target_fps = target_fps
        self.cap = cv2.VideoCapture(path)
        
        if not self.cap.isOpened():
            raise ValueError(f"Could not open video file: {path}")
            
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        print(f"Video loaded: {self.width}x{self.height} @ {self.fps}fps")

    def get_frames(self):
        """
        Generator that yields frames from the video.
        """
        while True:
            ret, frame = self.cap.read()
            if not ret:
                break
            yield frame
            
    def close(self):
        self.cap.release()
