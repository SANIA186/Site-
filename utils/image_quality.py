import cv2
import numpy as np

def check_image_quality(image_path):
    """
    Checks the basic quality of an image before processing.
    Returns a dictionary of warnings.
    """
    warnings = []
    
    try:
        img = cv2.imread(image_path)
        if img is None:
            return {"error": "Could not read image."}
            
        height, width = img.shape[:2]
        
        # Check resolution
        if width < 300 or height < 300:
            warnings.append("Image resolution is too low for reliable PPE detection.")
            
        # Check brightness
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        mean_brightness = np.mean(gray)
        if mean_brightness < 40:
            warnings.append("Image is too dark.")
        elif mean_brightness > 240:
            warnings.append("Image is too bright/overexposed.")
            
        # Check blur using Variance of Laplacian
        laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        if laplacian_var < 50:
            warnings.append("Image appears blurry.")
            
    except Exception as e:
        warnings.append(f"Quality check failed: {str(e)}")
        
    return {"warnings": warnings}
