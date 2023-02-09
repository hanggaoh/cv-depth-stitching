from turtle import width
import numpy as np

from matplotlib import pyplot
from matplotlib.patches import ConnectionPatch

import imageIO.readwrite as IORW
import imageProcessing.utilities as IPUtils
import imageProcessing.smoothing as IPSmooth
import imageProcessing.pixelops as IPPixelOps


import phase_1.harris as harris
import phase_2.hog as hog

def norm_data(data):
    """
    normalize dataForTest to have mean=0 and standard_deviation=1

    :param data:
    :return:
    """

    mean_data = np.mean(data)
    std_data = np.std(data, ddof=1)
    return (data - mean_data) / std_data


def ncc(data0, data1):
    """
    normalized cross-correlation coefficient between two dataForTest sets

    :param data0: numpy arrays of same size
    :param data1: numpy arrays of same size
    :return:
    """

    data0 = np.array(data0)
    data1 = np.array(data1)

    return (1.0 / (data0.size - 1)) * np.sum(norm_data(data0) * norm_data(data1))


def get_feature_descriptors(px_array, corners_In, window_size=15, with_Hog = False):
    """
    Get the feature descriptor for each corner point
    :param px_array:
    :param corners_In:
    :param window_size: A 15x15 window choice → 225 dimensional feature descriptor vector
    :return:
    """
    # We pad the image with size of the widow in case of the region of feature descriptor
    px_array_edge = np.pad(px_array, (window_size, window_size), 'edge')
    print('px_array shape: {}'.format(np.shape(px_array)))
    print('px_array_edge shape: {}'.format(np.shape(px_array_edge)))

    feature_Descriptors_Dict = {}

    # For each corner point in the image, get its position
    for (r_value, position) in corners_In.items():
        # 1. Get the coordinates of the corner point
        # Because the original image is padded, the coordinates should be added to window_size
        corners_h = position[0] + window_size
        corners_w = position[1] + window_size
        # 2. get the feature descripters
        half_Window = window_size // 2
        feature_descriptors_vector = px_array_edge[
            corners_h - half_Window : corners_h + half_Window + 1,
            corners_w - half_Window : corners_w + half_Window + 1
        ]
        if with_Hog:
            feature_descriptors = hog.get_hog(feature_descriptors_vector, cell_size=5, epsilon=1)

        # dict {Coordinates : feature_descriptors_vector}
        feature_Descriptors_Dict[(position[0], position[1])] = feature_descriptors_vector
    return feature_Descriptors_Dict


def get_putative_matches(px_array_left, px_array_right, corners_In_left, corners_In_right, patch_window_size=15,
                         ratio=0.9, threshold = 0.6, with_Hog = False):
    """
    :param px_array_left:
    :param px_array_right:
    :param corners_In_left:
    :param corners_In_right:
    :param patch_window_size: window size of a patch
    :param ratio: ratio of secondBestMatch and bestMatch
    :return:
    """

    px_array_left = np.array(px_array_left)
    px_array_right = np.array(px_array_right)
    feature_descriptors_left = get_feature_descriptors(
        px_array_left, corners_In_left, patch_window_size, with_Hog=with_Hog)
    feature_descriptors_right = get_feature_descriptors(
        px_array_right, corners_In_right, patch_window_size, with_Hog= with_Hog)

    putative_matches = {}
    # Each corner point in the left figure is counted as NCC with each corner point in the right figure
    for pos1, value1 in feature_descriptors_left.items():
        best_matching_score = 0
        second_best_matching_score = 0
        best_position = []
        for pos2, value2 in feature_descriptors_right.items():
            # Each corner point in the left figure is counted as NCC with each corner point in the right figure
            matching_score = ncc(value1, value2)
            if matching_score > best_matching_score:
                second_best_matching_score = best_matching_score
                best_matching_score = matching_score
                best_position = pos2
            elif matching_score > second_best_matching_score:
                second_best_matching_score = matching_score

        if best_matching_score < threshold:
            continue
        # If ratio of secondBestMatch and bestMatch < 0.9, Report this match as putative match
        elif (second_best_matching_score / best_matching_score) < ratio:
            if best_position in putative_matches.keys() and putative_matches[best_position][1] > best_matching_score:
                continue
            else:
                putative_matches[best_position] = (pos1, best_matching_score)

    return putative_matches


def ncc_Read_Plot(img_Left, img_Right, gaussion_Window_Size, alpha, patch_window_size, ratio, with_Hog = False, threshold = 0.6):
    print('Start reading...')
    """
    This function is to help run more test on parameters and images. So encapsule all the functions
    """
    # read and transform to gray
    filename_left_image = img_Left
    filename_right_image = img_Right
    (image_width, image_height, px_array_left_original) = IORW.readRGBImageAndConvertToGreyscalePixelArray(
        filename_left_image)
    (image_width, image_height, px_array_right_original) = IORW.readRGBImageAndConvertToGreyscalePixelArray(
        filename_right_image)

    px_array_left = IPPixelOps.scaleTo0And255AndQuantize(px_array_left_original, image_width, image_height)
    px_array_right = IPPixelOps.scaleTo0And255AndQuantize(px_array_right_original, image_width, image_height)

    # Gaussian blur
    print('start detect harris corners...')
    px_array_left = IPSmooth.computeGaussianAveraging3x3(
        px_array_left, image_width, image_height)
    px_array_right = IPSmooth.computeGaussianAveraging3x3(
        px_array_right, image_width, image_height)

    # transform image to numpy array
    gray_left = np.array(px_array_left)
    gray_right = np.array(px_array_right)

    corners_In_left = harris.Harris_corner(
        gray_left, gaussion_Window_Size=gaussion_Window_Size, alpha=alpha)
    corners_In_right = harris.Harris_corner(
        gray_right, gaussion_Window_Size=gaussion_Window_Size, alpha=alpha)

    print('start computer ncc...')
    putative_matches = get_putative_matches(
        px_array_left, 
        px_array_right, 
        corners_In_left, 
        corners_In_right,
        patch_window_size=patch_window_size, 
        ratio=ratio, 
        threshold=threshold)

    # a combined image including a red matching line as a connection patch artist (from matplotlib)
    matchingImage = IPUtils.prepareMatchingImage(
        px_array_left, px_array_right, image_width, image_height)

    pyplot.figure(figsize=(20, 10))
    pyplot.imshow(matchingImage, cmap='gray')
    ax = pyplot.gca()
    ax.set_title(f"Final image of NCC, alpha: {alpha}, Window: {patch_window_size}, ratio: {ratio}, thre: {threshold}")
    print(f"Get matches: {len(putative_matches)}")
    for key_Right, (key_Left, value) in putative_matches.items():
        pointA = (key_Left[1], key_Left[0])
        pointB = (key_Right[1] + image_width, key_Right[0])
        connection = ConnectionPatch(
            pointA, pointB, "data", edgecolor='r', linewidth=0.3)
        ax.add_artist(connection)

    pyplot.show()