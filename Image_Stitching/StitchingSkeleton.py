import os
from matplotlib import pyplot
from matplotlib.patches import Circle, ConnectionPatch

from timeit import default_timer as timer

import imageIO.readwrite as IORW
import imageProcessing.pixelops as IPPixelOps
import imageProcessing.utilities as IPUtils
import imageProcessing.smoothing as IPSmooth

import phase_1.harris as harris
import phase_1.fast as fast

import phase_2.ncc as ncc

from phase_3.warping import warping


# this is a helper function that puts together an RGB image for display in matplotlib, given
# three color channels for r, g, and b, respectively
def prepareRGBImageFromIndividualArrays(r_pixel_array, g_pixel_array, b_pixel_array, image_width, image_height):
    rgbImage = []
    for y in range(image_height):
        row = []
        for x in range(image_width):
            triple = []
            triple.append(r_pixel_array[y][x])
            triple.append(g_pixel_array[y][x])
            triple.append(b_pixel_array[y][x])
            row.append(triple)
        rgbImage.append(row)
    return rgbImage


# takes two images (of the same pixel size!) as input and returns a combined image of double the image width
def prepareMatchingImage(left_pixel_array, right_pixel_array, image_width, image_height):
    matchingImage = IPUtils.createInitializedGreyscalePixelArray(image_width * 2, image_height)
    for y in range(image_height):
        for x in range(image_width):
            matchingImage[y][x] = left_pixel_array[y][x]
            matchingImage[y][image_width + x] = right_pixel_array[y][x]

    return matchingImage


# This is our code skeleton that performs the stitching
def main(
    filename_left_image = "./images/panoramaStitching/tongariro_left_01.png",
    filename_right_image = "./images/panoramaStitching/tongariro_right_01.png",
    model="homography",
    threshold = 0.7,
    alpha = 0.04,
    test=False,
    inlier_Thres = 10,
    numberOfRandomDraws = 1000
    ):
    
    # step 1: convert RGB image to gray,
    # output: [list]gray matrix(750,1000)
    print('start gray...')
    (image_width, image_height, px_array_left_original) = IORW.readRGBImageAndConvertToGreyscalePixelArray(
        filename_left_image)
    (image_width, image_height, px_array_right_original) = IORW.readRGBImageAndConvertToGreyscalePixelArray(
        filename_right_image)
    # px_array_original has 750 rows, each row is a grayscale value of 1000 points, with values between 0 and 255
    print('finish gray...')

    start = timer()
    # step2: detect harris corners
    print('start detect harris corners...')
    px_array_left = IPSmooth.computeGaussianAveraging3x3(px_array_left_original, image_width, image_height)
    px_array_right = IPSmooth.computeGaussianAveraging3x3(px_array_right_original, image_width, image_height)

    # make sure greyscale image is stretched to full 8 bit intensity range of 0 to 255
    px_array_left = IPPixelOps.scaleTo0And255AndQuantize(px_array_left, image_width, image_height)
    px_array_right = IPPixelOps.scaleTo0And255AndQuantize(px_array_right, image_width, image_height)

    # px_array has 750 rows, each row is a grayscale value of 1000 points, the grayscale value is smoothed to float
    corners_In_left = harris.Harris_corner(px_array_left, gaussion_Window_Size=5, alpha=alpha)
    corners_In_right = harris.Harris_corner(px_array_right, gaussion_Window_Size=5, alpha=alpha)

    print('strongest_corners_left: ', len(corners_In_left))
    print('strongest_corners_right: ', len(corners_In_right))

    end = timer()
    print("elapsed time corners detect: ", end - start)

    # step3: Extraction of descriptors and matching
    print('start computer ncc...')
    putative_matches = ncc.get_putative_matches(px_array_left, px_array_right, corners_In_left, corners_In_right,
                                                patch_window_size=15, ratio=0.9, threshold=threshold, with_Hog=False)

    matchingImage = IPUtils.prepareMatchingImage(
        px_array_left,
        px_array_right,
        image_width,
        image_height)

    pyplot.figure(figsize=(20, 15))
    pyplot.imshow(matchingImage, cmap='gray')
    ax = pyplot.gca()
    ax.set_title(f"Matching image, corner alpha: {alpha}, threshold: {threshold}")
    a = []
    b = []
    for key_Right, (key_Left, value) in putative_matches.items():
        # trasform points to (x, y) format
        pointA = (key_Left[1], key_Left[0])
        pointB = (key_Right[1] + image_width, key_Right[0])
        
        a.append(pointA)
        b.append( (key_Right[1], key_Right[0]) )
        connection = ConnectionPatch(
            pointA, pointB, "data", edgecolor='r', linewidth=0.3)
        ax.add_artist(connection)

    pyplot.show()

    # step4: image warping
    # Fetch the matching points of ncc

    # Get the original RGB value of the image
    (image_width, image_height, pixel_left_array_r, pixel_left_array_g, pixel_left_array_b) = \
        IORW.readRGBImageToSeparatePixelArrays(filename_left_image)
    (image_width, image_height, pixel_right_array_r, pixel_right_array_g, pixel_right_array_b) = \
        IORW.readRGBImageToSeparatePixelArrays(filename_right_image)

    # image warping
    warping(a, b, image_height, image_width, [pixel_left_array_r, pixel_left_array_g, pixel_left_array_b],
            [pixel_right_array_r, pixel_right_array_g, pixel_right_array_b], model_Name=model, inlierMappingThreshold=inlier_Thres, numberOfRandomDraws=numberOfRandomDraws)
    if test:
        warping(a, b, image_height, image_width, [pixel_left_array_r, pixel_left_array_g, pixel_left_array_b],
                [pixel_right_array_r, pixel_right_array_g, pixel_right_array_b], 
                model_Name="affine", inlierMappingThreshold=50, numberOfRandomDraws=1000)
        warping(a, b, image_height, image_width, [pixel_left_array_r, pixel_left_array_g, pixel_left_array_b],
                [pixel_right_array_r, pixel_right_array_g, pixel_right_array_b], 
                model_Name="affine", inlierMappingThreshold=100, numberOfRandomDraws=1000)
        warping(a, b, image_height, image_width, [pixel_left_array_r, pixel_left_array_g, pixel_left_array_b],
                [pixel_right_array_r, pixel_right_array_g, pixel_right_array_b], 
                model_Name="homography", inlierMappingThreshold=10, numberOfRandomDraws=500)
        warping(a, b, image_height, image_width, [pixel_left_array_r, pixel_left_array_g, pixel_left_array_b],
                [pixel_right_array_r, pixel_right_array_g, pixel_right_array_b], 
                model_Name="homography", inlierMappingThreshold=50, numberOfRandomDraws=500)
        warping(a, b, image_height, image_width, [pixel_left_array_r, pixel_left_array_g, pixel_left_array_b],
                [pixel_right_array_r, pixel_right_array_g, pixel_right_array_b], 
                model_Name="homography", inlierMappingThreshold=100, numberOfRandomDraws=1000)      




if __name__ == "__main__":
    main(test=True)
    main(filename_left_image="./images/panoramaStitching/bryce_left_02.png",filename_right_image="./images/panoramaStitching/bryce_right_02.png", test=True)
    main(filename_left_image="./images/panoramaStitching/calligraphy_left_03.png",filename_right_image="./images/panoramaStitching/calligraphy_right_03.png", test=True)
    main(filename_left_image="./images/panoramaStitching/custom_1_Left.png",filename_right_image="./images/panoramaStitching/custom_1_Right.png", test=True, threshold=0.4)
