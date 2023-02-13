
import numpy as np
from matplotlib import pyplot
from phase_3.RANSAC import RANSAC

from phase_3.Homography import Homography
from phase_3.Affine import Affine

def bilinearInterpolation(w, h, pixel_array_r, pixel_array_g, pixel_array_b):
    """
    Resample color value via interpolation of the image
    :param w:
    :param h:
    :param pixel_array_r:
    :param pixel_array_g:
    :param pixel_array_b:
    :return:
    """
    w1 = int(w)
    h2 = int(h)
    w2 = w1 + 1
    h1 = h2 + 1

    a = w - w1
    b = h - h2

    try:
        fx1y2 = (pixel_array_r[h2][w1], pixel_array_g[h2][w1], pixel_array_b[h2][w1])
        fx2y2 = (pixel_array_r[h2][w2], pixel_array_g[h2][w2], pixel_array_b[h2][w2])
        fx1y1 = (pixel_array_r[h1][w1], pixel_array_g[h1][w1], pixel_array_b[h1][w1])
        fx2y1 = (pixel_array_r[h1][w2], pixel_array_g[h1][w2], pixel_array_b[h1][w2])

        fxy_r = ((1 - a) * (1 - b) * fx1y2[0]) + (a * (1 - b) * fx2y2[0]) + ((1 - a) * b * fx1y1[0]) + (
                a * b * fx2y1[0])
        fxy_g = ((1 - a) * (1 - b) * fx1y2[1]) + (a * (1 - b) * fx2y2[1]) + ((1 - a) * b * fx1y1[1]) + (
                a * b * fx2y1[1])
        fxy_b = ((1 - a) * (1 - b) * fx1y2[2]) + (a * (1 - b) * fx2y2[2]) + ((1 - a) * b * fx1y1[2]) + (
                a * b * fx2y1[2])
    except:
        fxy_r = 0
        fxy_g = 0
        fxy_b = 0

    return fxy_r, fxy_g, fxy_b


def warping(ncc_points1, ncc_points2, image_height, image_width, pixel_left_array, pixel_right_array, model_Name = "homography", inlierMappingThreshold=2, numberOfRandomDraws = 1000):
    pixel_left_array_r = pixel_left_array[0]
    pixel_left_array_g = pixel_left_array[1]
    pixel_left_array_b = pixel_left_array[2]

    pixel_right_array_r = pixel_right_array[0]
    pixel_right_array_g = pixel_right_array[1]
    pixel_right_array_b = pixel_right_array[2]
    
    assert model_Name in ["homography", "affine"]
    if model_Name == "homography":
        model = Homography()
        n=4
    elif model_Name == "affine":
        model = Affine() 
        n=3
    _, transform = RANSAC(ncc_points1, ncc_points2, model, n=n, inlierMappingThreshold=inlierMappingThreshold, numberOfRandomDraws=numberOfRandomDraws)

    img = np.zeros([image_height, image_width * 2, 3], dtype=int)

    for height in range(image_height):  # 750
        for width in range(image_width * 2):  # 1000 * 2
            # Calculate the transformation point coordinates for each point coordinate
            (w, h) = model.transform([width, height], transform=transform)

            if width < image_width:
                if h < 0:
                    img[height][width][0] = int(pixel_left_array_r[height][width])
                    img[height][width][1] = int(pixel_left_array_g[height][width])
                    img[height][width][2] = int(pixel_left_array_b[height][width])
                else:
                    if w < 0:
                        img[height][width][0] = int(pixel_left_array_r[height][width])
                        img[height][width][1] = int(pixel_left_array_g[height][width])
                        img[height][width][2] = int(pixel_left_array_b[height][width])
                    elif 0 <= w:
                        r, g, b = bilinearInterpolation(w, h, pixel_right_array_r, pixel_right_array_g,
                                                        pixel_right_array_b)
                        if r == 0 and g == 0 and b == 0:
                            img[height][width][0] = int(pixel_left_array_r[height][width])
                            img[height][width][1] = int(pixel_left_array_g[height][width])
                            img[height][width][2] = int(pixel_left_array_b[height][width])
                        else:
                            fraction = width/image_width
                            img[height][width][0] = int(r * fraction + pixel_left_array_r[height][width] * (1-fraction))
                            img[height][width][1] = int(g * fraction + pixel_left_array_g[height][width] * (1-fraction))
                            img[height][width][2] = int(b * fraction + pixel_left_array_b[height][width] * (1-fraction))
            elif h < 0:
                # when width is larger than the width of image left but h is negative
                # meaning that the point does not exist on the right image, make it black
                img[height][width][0] = 0
                img[height][width][1] = 0
                img[height][width][2] = 0
            else:
                r, g, b = bilinearInterpolation(w, h, pixel_right_array_r, pixel_right_array_g, pixel_right_array_b)
                img[height][width][0] = int(r)
                img[height][width][1] = int(g)
                img[height][width][2] = int(b)
    pyplot.figure(figsize=(20, 10))
    pyplot.imshow(img)
    pyplot.gca().set_title(f"Stitching result, at transform model: {model_Name}, threshold: {inlierMappingThreshold}, num of try: {numberOfRandomDraws}")
    pyplot.show()