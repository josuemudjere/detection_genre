import cv2
import numpy as np
import os

def create_dummy_images(folder, count, color_range):
    if not os.path.exists(folder):
        os.makedirs(folder)
    for i in range(count):
        # Create a 64x64 image with some random patterns based on color_range
        img = np.zeros((64, 64, 3), dtype=np.uint8)
        color = np.random.randint(color_range[0], color_range[1], (3,), dtype=np.uint8)
        img[:] = color
        # Add some random noise/shapes
        cv2.circle(img, (np.random.randint(0, 64), np.random.randint(0, 64)), 
                   np.random.randint(5, 20), (255, 255, 255), -1)
        
        cv2.imwrite(os.path.join(folder, f"img_{i}.jpg"), img)

if __name__ == "__main__":
    # Men will have darker images for this dummy example
    create_dummy_images("data/men", 10, (0, 100))
    # Women will have lighter images for this dummy example
    create_dummy_images("data/women", 10, (150, 255))
    print("Dummy data generated.")
