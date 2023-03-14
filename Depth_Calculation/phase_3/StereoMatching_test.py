import numpy as np
import cv2

from StereoMatching import stereoMatching


if __name__ == "__main__":
    left_file = './middlebur_images/cones/im2.png'
    right_file = './middlebur_images/cones/im6.png'
    gt_file = './middlebur_images/cones/disp2.png'
    stereoMatching(left_file, right_file, gt_file)
