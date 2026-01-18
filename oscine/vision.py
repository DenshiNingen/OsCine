import cv2
import numpy as np

def process_frame(frame, max_points=1000):
    """
    Converts a video frame into a list of vector paths (complex numbers).
    
    Args:
        frame: The video frame (BGR numpy array).
        max_points: Optimization to limit complexity? (Not implemented yet)
        
    Returns:
        List[np.ndarray]: List of paths, where each path is an array of complex points.
                          Coordinates normalized to [-1, 1].
    """
    # 1. Convert to grayscale
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    
    # 2. Blur to reduce noise
    blurred = cv2.GaussianBlur(gray, (5, 5), 0)
    
    # 3. Canny Edge Detection
    # Thresholds can be tuned. Automatic tuning might be better using median intensity.
    v = np.median(blurred)
    sigma = 0.33
    lower = int(max(0, (1.0 - sigma) * v))
    upper = int(min(255, (1.0 + sigma) * v))
    edges = cv2.Canny(blurred, lower, upper)
    
    # 4. Find Contours
    # RETR_LIST gets all contours. RETR_EXTERNAL only outer.
    # CHAIN_APPROX_SIMPLE compresses segments used to save memory, but we want points?
    # Actually for audio we might want dense points OR just endpoints if we interpolate.
    # Let's stick to simple compression, then we might need to densify for smooth audio?
    # No, usually we interpolate anyway.
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    
    # 5. Convert to normalized complex paths
    paths = []
    h, w = frame.shape[:2]
    
    # Pre-calculate centering/scaling
    scale = max(w, h) / 2.0
    center_x = w / 2.0
    center_y = h / 2.0
    
    for cnt in contours:
        # cnt is (N, 1, 2) array of (x, y)
        if len(cnt) < 2:
            continue
            
        # Reshape to (N, 2)
        pts = cnt.reshape(-1, 2).astype(np.float32)
        
        # Normalize
        # x' = (x - cx) / scale
        # y' = -(y - cy) / scale  (Flip Y for oscilloscope)
        
        x = (pts[:, 0] - center_x) / scale
        y = -(pts[:, 1] - center_y) / scale
        
        # Combine to complex
        complex_path = x + 1j * y
        paths.append(complex_path)
        
    return paths
