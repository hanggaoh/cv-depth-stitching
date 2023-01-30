#%% cd to phase_1 folder to run this file in case import failure
import os
import sys
sys.path.append("..")
import numpy as np
from matplotlib import pyplot
from matplotlib.patches import Circle
from imageIO import readwrite as IORW
import imageProcessing.pixelops as IPPixelOps
from harris import  Harris_corner, harris_Read_Plot

gaussion_Window_Size = 3
alpha = 0.06

# %% 1. Read image
print('Start reading...')
img_left = "../images/panoramaStitching/tongariro_left_01.png"
img_right = "../images/panoramaStitching/tongariro_right_01.png"

#%% 2. read and get grey scale
filename_left_image = img_left
filename_right_image = img_right
(image_width, image_height, px_array_left_original) = IORW.readRGBImageAndConvertToGreyscalePixelArray(
    filename_left_image)
(image_width, image_height, px_array_right_original) = IORW.readRGBImageAndConvertToGreyscalePixelArray(
    filename_right_image)

       # make sure greyscale image is stretched to full 8 bit intensity range of 0 to 255
px_array_left = IPPixelOps.scaleTo0And255AndQuantize(px_array_left_original, image_width, image_height)
px_array_right = IPPixelOps.scaleTo0And255AndQuantize(px_array_right_original, image_width, image_height)

gray_left = np.array(px_array_left)
gray_right = np.array(px_array_right)

corners_In_left = Harris_corner(gray_left, gaussion_Window_Size=gaussion_Window_Size, alpha=alpha)
corners_In_Right = Harris_corner(gray_right, gaussion_Window_Size=gaussion_Window_Size, alpha= alpha)

#%% plot the results
fig1, axs1 = pyplot.subplots(1, 2)

axs1[0].set_title(f'Harris response left overlaid on orig image, window size: {gaussion_Window_Size}, alpha: {alpha}')
axs1[1].set_title(f'Harris response right overlaid on orig image, window size:{gaussion_Window_Size}, alpha: {alpha}')
axs1[0].imshow(gray_left, cmap='gray')
axs1[1].imshow(gray_right, cmap='gray')

for (r_value, position) in corners_In_left.items():
    axs1[0].add_patch(Circle((position[1], position[0]), 3.5, color='r'))

for (r_value, position) in corners_In_Right.items():
    axs1[1].add_patch(Circle((position[1], position[0]), 3.5, color='r'))
pyplot.show()


#%% save the points to npy file for phase 2 test
np.save("../phase_2/dataForTest/left0.npy", px_array_left)
np.save("../phase_2/dataForTest/right0.npy", px_array_right)

np.save("../phase_2/dataForTest/left.npy", corners_In_left)
np.save("../phase_2/dataForTest/right.npy", corners_In_Right)

# %% More tests on parameters and images
harris_Read_Plot(img_Left=os.path.join("..", "images", "panoramaStitching", "bryce_left_02.png"),
                img_Right=os.path.join("..", "images", "panoramaStitching", "bryce_right_02.png"), 
                gaussion_Window_Size=5,
                alpha=0.05)

harris_Read_Plot(img_Left=os.path.join("..", "images", "panoramaStitching", "calligraphy_left_03.png"),
                img_Right=os.path.join("..", "images", "panoramaStitching", "calligraphy_right_03.png"), 
                gaussion_Window_Size=5,
                alpha=0.05)

harris_Read_Plot(img_Left=os.path.join("..", "images", "panoramaStitching", "custom_1_Left.png"),
                img_Right=os.path.join("..", "images", "panoramaStitching", "custom_1_Right.png"), 
                gaussion_Window_Size=5,
                alpha=0.04)