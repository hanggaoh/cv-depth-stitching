#%%
import sys
sys.path.append("..")

import numpy as np
from matplotlib import pyplot
from phase_3.warping import *



filename_left_image = "../images/panoramaStitching/tongariro_left_01.png"
filename_right_image = "../images/panoramaStitching/tongariro_right_01.png"
from imageIO.readwrite import readRGBImageToSeparatePixelArrays

(image_width, image_height, pixel_left_array_r, pixel_left_array_g, pixel_left_array_b) = \
    readRGBImageToSeparatePixelArrays(filename_left_image)
(image_width, image_height, pixel_right_array_r, pixel_right_array_g, pixel_right_array_b) = \
    readRGBImageToSeparatePixelArrays(filename_right_image)

#%%
ncc_points1 = np.load('dataForTest/candidatesA.npy')
ncc_points2 = np.load('dataForTest/candidatesB.npy')

warping(ncc_points1, ncc_points2, image_height, image_width,
        [pixel_left_array_r, pixel_left_array_g, pixel_left_array_b],
        [pixel_right_array_r, pixel_right_array_g, pixel_right_array_b],
        inlierMappingThreshold=1)
