import numpy as np
from matplotlib import pyplot
from matplotlib.patches import Circle
from imageIO import readwrite as IORW
import imageProcessing.pixelops as IPPixelOps

def medianBlur(image, row_Start, row_End, col_Start, col_End, window_Size=3):
    """
    Performs median blur on image to remove severe salt and pepper noise.
    Median blur replaces each pixel with the median of the NxN pixels surrounding it.
    window_Size must be an odd integer.
    """
    dst = image[:] 
    for y in range(row_Start, row_End):
        for x in range(col_Start, col_End):
            window = []
            for i in range(y - window_Size // 2, y + window_Size // 2 + 1):
                for j in range(x - window_Size//2, x + window_Size//2 + 1):
                    window.append(image[i][j])
            dst[y][x] = np.mean(window)
    return dst
    

"""
***** Begin helper functions for FAST *****
"""

def circle(row, col):
    """ 
    Return the ROI of a pixel.
    Details: http://docs.opencv.org/3.0-beta/doc/py_tutorials/py_feature2d/py_fast/py_fast.html 
    """
    point1 = (row+3, col)
    
    point3 = (row+3, col-1)
    
    point5 = (row+1, col+3)
    
    point7 = (row-1, col+3)
    
    point9 = (row-3, col)
    
    point11 = (row-3, col-1)
    
    point13 = (row+1, col-3)
    
    point15 = (row-1, col-3)
    
    return [point1, point3, point5, point7, point9, point11, point13, point15]

def is_corner(image, row, col, ROI, threshold):
    """
    Detecting corner:
    Method: Use the intensity of the center of the ROI to substract the top, bottom, left, right of the ROI
    if all four abslute values are greater than the threshold, then it is corner
    """
    intensity = int(image[row][col])
    row1, col1 = ROI[0]
    row9, col9 = ROI[4]
    row5, col5 = ROI[2]
    row13, col13 = ROI[6]
    intensity1 = int(image[row1][col1])
    intensity9 = int(image[row9][col9])
    intensity5 = int(image[row5][col5])
    intensity13 = int(image[row13][col13])
    count = 0
    if abs(intensity1 - intensity) > threshold:
        count += 1 
    if abs(intensity9 - intensity) > threshold:
        count += 1
    if abs(intensity5 - intensity) > threshold:
        count += 1
    if abs(intensity13 - intensity) > threshold:
        count += 1

    return count >= 3

def areAdjacent(point1, point2, distance = 4):
    """
    Detect to points are adjacent using Euclidean distance.
    If the distance of two points are less than 4, then they are adjacent
    """
    row1, col1 = point1
    row2, col2 = point2
    xDist = row1 - row2
    yDist = col1 - col2
    return (xDist ** 2 + yDist ** 2) ** 0.5 <= distance

def cal_Score(image, point, ROI):
    """ 
    Calculates the score using the substraction of intensity of surrounding 8 pixels 
    """
    col, row = point
    intensity = int(image[row][col])
    intensity_ROI = []
    for point in ROI[:8]:
        intensity_ROI.append(int(image[point[0], point[1]]))
    score = np.sum([abs(intensity - intensity_in_ROI) for intensity_in_ROI in intensity_ROI])
    return score

def suppress(image, corners, nms_window = 4):
    """
    First, detect if two points are adjacent.
    Second, if they are remove the point with lower intensity score
    """
    i = 1
    while i < len(corners):
        curr_Point = corners[i]
        prev_Point = corners[i - 1]
        if areAdjacent(prev_Point, curr_Point, nms_window):
            curr_Score = cal_Score(image, curr_Point, circle(curr_Point[1], curr_Point[0]))
            prev_Score = cal_Score(image, prev_Point, circle(prev_Point[1], prev_Point[0]))
            if (curr_Score > prev_Score):
                del(corners[i - 1])
            else:
                del(corners[i])
        else:
            i += 1
            continue
    return

"""
***** Begin core FAST algorithm *****
"""

def detect(image_gray, threshold=50, nms_window = 4):
    """
    Performs the detection on the image and returns the corners as a list of (x,y) tuples
    where x is the column index, and y is the row index
    """
    # Initialization
    corners = []
    rows,cols = image_gray.shape

    # remove the margin
    row_Start = 3
    row_End = rows - 3 - 1
    col_Start = 3
    col_End = cols - 3 -1
    image = medianBlur(image_gray, row_Start, row_End, col_Start, col_End)

    # Begin searching through search area
    for row in range(row_Start, row_End):
        for col in range(col_Start, col_End):
            ROI = circle(row, col) 
            if is_corner(image, row, col, ROI, threshold):
                corners.append((col, row))
    suppress(image, corners, nms_window) 
    return corners


def FAST_Read_Plot(img_Left, img_Right):
    print('Performing FAST, Start reading...')
    # Transform to gray
    (image_width, image_height, px_array_left_original) = IORW.readRGBImageAndConvertToGreyscalePixelArray(
        img_Left)
    (image_width, image_height, px_array_right_original) = IORW.readRGBImageAndConvertToGreyscalePixelArray(
        img_Right)
    px_array_left = IPPixelOps.scaleTo0And255AndQuantize(px_array_left_original, image_width, image_height)
    px_array_right = IPPixelOps.scaleTo0And255AndQuantize(px_array_right_original, image_width, image_height)

    gray_left = np.array(px_array_left)
    gray_right = np.array(px_array_right)

    # Detect the corners
    corners_In_left = detect(gray_left, threshold=70)
    print(f"FAST detected {len(corners_In_left)} in left image")
    corners_In_Right = detect(gray_right, threshold=60)
    print(f"FAST detected {len(corners_In_Right)} in right image")

    # plot the results

    fig1, axs1 = pyplot.subplots(1, 2)

    axs1[0].set_title('FAST response left overlaid on orig image')
    axs1[1].set_title('FAST response right overlaid on orig image')
    axs1[0].imshow(gray_left, cmap='gray')
    axs1[1].imshow(gray_right, cmap='gray')

    for position in corners_In_left:
        axs1[0].add_patch(Circle((position[0], position[1]), 1, color='r'))

    for position in corners_In_Right:
        axs1[1].add_patch(Circle((position[0], position[1]), 1, color='r'))
    pyplot.show()