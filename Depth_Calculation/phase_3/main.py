
import sys
import numpy as np
import cv2
import matplotlib.pyplot as plt

from Rectification import Rectification
from StereoMatching import stereoMatching


def transform_Image(path, H, save_path=""):
    """
    params: 
    path: image path
    H: homography
    save_path: path of transformed image
    return:
    transformed image in numpy array
    """
    plt.figure()
    plt.subplot(1,2,1)
    image1 = cv2.imread(path)
    plt.imshow(image1)


    plt.subplot(1,2,2)
    image_transed = cv2.warpPerspective(
        image1, H, (image1.shape[1], image1.shape[0]))
    if "W3_L.jpg" in path:
        image_transed = cv2.rotate(image_transed, rotateCode=cv2.ROTATE_180)
    elif "GoPro_R.jpg" in path:
        image_transed = cv2.rotate(image_transed, rotateCode=cv2.ROTATE_180)
    plt.imshow(image_transed)
    plt.show()

    if save_path:
        cv2.imwrite(save_path, image_transed)
    return image_transed
    

if __name__ == "__main__":
    if len(sys.argv) > 1:
        """W3 or GoPro"""
        camera = sys.argv[1]
    else:
        camera = "W3"
    # perform rectification
    K1 = np.load(f"../phase_2/K_left_{camera}.npy")
    K2 = np.load(f"../phase_2/K_right_{camera}.npy")

    M1 = np.load(f"../phase_2/M_left_{camera}.npy")
    M2 = np.load(f"../phase_2/M_right_{camera}.npy")
    rect = Rectification(K1=K1,
                         K2=K2,
                         R1=M1[:3,:3],
                         R2=M2[:3,:3],
                         t1=M1[:3, 3],
                         t2=M2[:3, 3])

    h1, h2 = rect.H

    left = transform_Image(f"../phase_2/material/{camera}_L.jpg", h1, f"{camera}_L.jpg")
    right = transform_Image(f"../phase_2/material/{camera}_R.jpg", h2, f"{camera}_R.jpg")

    # perform stereo matching
    
    left_file = f"{camera}_L.jpg"
    right_file = f"{camera}_R.jpg"
    gt_file = None
    stereoMatching(left_file, right_file, gt_file)