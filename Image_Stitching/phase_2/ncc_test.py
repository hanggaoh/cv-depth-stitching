# %%
import sys
sys.path.append("..")
from ncc import *
import imageProcessing.utilities as IPUtils
from matplotlib.patches import ConnectionPatch
from matplotlib import pyplot
import numpy as np
import os



px_array_left = np.load('dataForTest/left0.npy', allow_pickle=True)
px_array_right = np.load('dataForTest/right0.npy', allow_pickle=True)

corners_In_left = np.load('dataForTest/left.npy', allow_pickle=True).tolist()
corners_In_right = np.load('dataForTest/right.npy', allow_pickle=True).tolist()


# %% alpha
ncc_Read_Plot(
    img_Left=os.path.join("..", "images", "panoramaStitching", "tongariro_left_01.png"),
    img_Right=os.path.join("..", "images", "panoramaStitching", "tongariro_right_01.png"),
    gaussion_Window_Size=5,
    alpha=0.06,
    patch_window_size=15,
    ratio=0.9,
    threshold=0.6
)

ncc_Read_Plot(
    img_Left=os.path.join("..", "images", "panoramaStitching", "tongariro_left_01.png"),
    img_Right=os.path.join("..", "images", "panoramaStitching", "tongariro_right_01.png"),
    gaussion_Window_Size=5,
    alpha=0.05,
    patch_window_size=15,
    ratio=0.9,
    threshold=0.6
)
ncc_Read_Plot(
    img_Left=os.path.join("..", "images", "panoramaStitching", "tongariro_left_01.png"),
    img_Right=os.path.join("..", "images", "panoramaStitching", "tongariro_right_01.png"),
    gaussion_Window_Size=5,
    alpha=0.04,
    patch_window_size=15,
    ratio=0.9,
    threshold=0.6
)
#%% threshold
ncc_Read_Plot(
    img_Left=os.path.join("..", "images", "panoramaStitching", "tongariro_left_01.png"),
    img_Right=os.path.join("..", "images", "panoramaStitching", "tongariro_right_01.png"),
    gaussion_Window_Size=5,
    alpha=0.04,
    patch_window_size=15,
    ratio=0.9,
    threshold=0.7
)

ncc_Read_Plot(
    img_Left=os.path.join("..", "images", "panoramaStitching", "tongariro_left_01.png"),
    img_Right=os.path.join("..", "images", "panoramaStitching", "tongariro_right_01.png"),
    gaussion_Window_Size=5,
    alpha=0.04,
    patch_window_size=15,
    ratio=0.9,
    threshold=0.8
)

ncc_Read_Plot(
    img_Left=os.path.join("..", "images", "panoramaStitching", "tongariro_left_01.png"),
    img_Right=os.path.join("..", "images", "panoramaStitching", "tongariro_right_01.png"),
    gaussion_Window_Size=5,
    alpha=0.04,
    patch_window_size=15,
    ratio=0.9,
    threshold=0.9
)

#%% test bright
ncc_Read_Plot(
    img_Left=os.path.join("..", "images", "panoramaStitching", "tongariro_left_01.png"),
    img_Right=os.path.join("..", "images", "panoramaStitching", "tongariro_right_02.png"),
    gaussion_Window_Size=5,
    alpha=0.04,
    patch_window_size=15,
    ratio=0.9,
    threshold=0.7
)
ncc_Read_Plot(
    img_Left=os.path.join("..", "images", "panoramaStitching", "tongariro_left_01.png"),
    img_Right=os.path.join("..", "images", "panoramaStitching", "tongariro_right_02.png"),
    gaussion_Window_Size=5,
    alpha=0.04,
    patch_window_size=15,
    ratio=0.9,
    threshold=0.7,
    with_Hog=True
)
#%%
ncc_Read_Plot(
    img_Left=os.path.join("..", "images", "panoramaStitching", "tongariro_left_01.png"),
    img_Right=os.path.join("..", "images", "panoramaStitching", "tongariro_right_03.png"),
    gaussion_Window_Size=5,
    alpha=0.04,
    patch_window_size=15,
    ratio=0.9,
    threshold=0.7
)
ncc_Read_Plot(
    img_Left=os.path.join("..", "images", "panoramaStitching", "tongariro_left_01.png"),
    img_Right=os.path.join("..", "images", "panoramaStitching", "tongariro_right_03.png"),
    gaussion_Window_Size=5,
    alpha=0.04,
    patch_window_size=15,
    ratio=0.9,
    threshold=0.7,
    with_Hog=True
)
#%%
ncc_Read_Plot(
    img_Left=os.path.join(
        "..", "images", "panoramaStitching", "tongariro_left_01.png"),
    img_Right=os.path.join(
        "..", "images", "panoramaStitching", "tongariro_right_01.png"),
    gaussion_Window_Size=5,
    alpha=0.04,
    patch_window_size=15,
    ratio=0.9,
    threshold=0.8
)
#%%
ncc_Read_Plot(
    img_Left=os.path.join(
        "..", "images", "panoramaStitching", "custom_1_Left.png"),
    img_Right=os.path.join(
        "..", "images", "panoramaStitching", "custom_1_Right.png"),
    gaussion_Window_Size=5,
    alpha=0.04,
    patch_window_size=15,
    ratio=0.9,
    threshold=0.8,
    with_Hog=True
)

#%%
ncc_Read_Plot(
    img_Left=os.path.join(
        "..", "images", "panoramaStitching", "calligraphy_left_03.png"),
    img_Right=os.path.join(
        "..", "images", "panoramaStitching", "calligraphy_right_03.png"),
    gaussion_Window_Size=5,
    alpha=0.04,
    patch_window_size=15,
    ratio=0.9,
    threshold=0.6,
    with_Hog=True
)

# %% get mathes pairs
threshold = 0.5
putative_matches = get_putative_matches(
    px_array_left,
    px_array_right,
    corners_In_left,
    corners_In_right,
    patch_window_size=15,
    threshold=threshold,
    with_Hog=True)

# plot the results

image_width = 1000
image_height = 750

matchingImage = IPUtils.prepareMatchingImage(
    px_array_left,
    px_array_right,
    image_width,
    image_height)

pyplot.figure(figsize=(20, 15))
pyplot.imshow(matchingImage, cmap='gray')
ax = pyplot.gca()
ax.set_title(f"Matching image, threshold: {threshold}")

for key_Right, (key_Left, value) in putative_matches.items():
    pointA = (key_Left[1], key_Left[0])
    pointB = (key_Right[1] + 1000, key_Right[0])

    connection = ConnectionPatch(
        pointA, pointB, "data", edgecolor='r', linewidth=0.3)
    ax.add_artist(connection)

pyplot.show()
