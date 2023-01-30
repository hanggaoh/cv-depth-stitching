import numpy as np
from matplotlib import pyplot
from matplotlib.patches import Circle
from imageIO import readwrite as IORW
import imageProcessing.smoothing as IPSmooth

## Sobel
def Sobel_filtering(gray):
    gray = np.array(gray)
    # get shape
    H, W = gray.shape

    # sobel kernel
    sobely = np.array(((1, 2, 1),
                        (0, 0, 0),
                        (-1, -2, -1)), dtype=np.float32)

    sobelx = np.array(((1, 0, -1),
                        (2, 0, -2),
                        (1, 0, -1)), dtype=np.float32)

    # padding
    tmp = np.pad(gray, (1, 1), 'edge')

    # prepare
    Ix = np.zeros_like(gray, dtype=np.float32)
    Iy = np.zeros_like(gray, dtype=np.float32)

    # get differential
    for y in range(H):
        for x in range(W):
            # convolution and smooth with mean value
            Ix[y, x] = np.mean(tmp[y: y + 3, x: x + 3] * sobelx)
            Iy[y, x] = np.mean(tmp[y: y + 3, x: x + 3] * sobely)

    Ix2 = Ix ** 2
    Iy2 = Iy ** 2
    Ixy = Ix * Iy

    return Ix2, Iy2, Ixy

# gaussian filtering
def gaussian_filtering(I, K_size=5, sigma=2,  msg = "harris/gaussian Filtering"):
    """
    :param I:
    :param K_size: Gaussian windows size (5x5, 7x7, 9x9), do not be larger than 11
    :param sigma: The standard deviation represents the degree of dispersion of the data.
    if 𝜎 is smaller,
    then the center coefficient of the generated template is larger and the surrounding coefficients are smaller,
    so that the smoothing effect on the image is not very obvious;
    if 𝜎 is larger,
    then the individual coefficients of the generated template are not very different from each other,
    which is more similar to the mean template, and the smoothing effect on the image is more obvious.
    :return:
    """

    # get shape
    H, W = I.shape

    ## gaussian
    I_t = np.pad(I, (K_size // 2, K_size // 2), 'edge')

    # gaussian kernel
    K = np.zeros((K_size, K_size), dtype=float)
    for x in range(K_size):
        for y in range(K_size):
            _x = x - K_size // 2
            _y = y - K_size // 2
            K[y, x] = np.exp(-(_x ** 2 + _y ** 2) / (2 * (sigma ** 2)))
    K /= (sigma * np.sqrt(2 * np.pi))
    K /= K.sum()

    # filtering
    for y in range(H):
        for x in range(W):
            I[y, x] = np.sum(I_t[y: y + K_size, x: x + K_size] * K)

    print(msg, np.shape(I))
    return I

# corner detect
def corner_detect(gray, Ix2, Iy2, Ixy, k=0.04, th=0.01):
    """
    Only put a corner into this datastructure,
    if the response function C is larger than all its 8 immediate neighbours (non maximum suppression)
    :param gray:
    :param Ix2:
    :param Iy2:
    :param Ixy:
    :param k: Harris constant, between 0.04 and 0.06
    :return:
    strongest_corners: extract 1000 strongest Harris corners as (x,y) tuples in a dict,
    which is sorted according to the strength of the Harris response function C
    """
    # get R
    # Each pixel has a harris response value R: (750, 1000)
    R = (Ix2 * Iy2 - Ixy ** 2) - k * ((Ix2 + Iy2) ** 2)

    # a simple non max suppression
    r_strongest_dict = {}
    for row in range(1, len(R) - 1):
        for col in range(1, len(R[0]) - 1):
            n1 = R[row - 1, col - 1]
            n2 = R[row - 1, col]
            n3 = R[row - 1, col + 1]
            n4 = R[row, col - 1]
            n5 = R[row, col]
            n6 = R[row, col + 1]
            n7 = R[row + 1, col - 1]
            n8 = R[row + 1, col]
            n9 = R[row + 1, col + 1]
            if n5 > n1 and n5 > n2 and n5 > n3 and n5 > n4 and n5 > n6 and n5 > n7 and n5 > n8 and n5 > n9 \
                    and n5 >= np.max(R) * th:
                r_strongest_dict[n5] = (row, col)

    print('harris/R: {}; max(R): {}'.format(np.shape(R), np.max(R)))
    r_strongest_list = sorted(r_strongest_dict, reverse=True)  #
    r_strongest_list = r_strongest_list[:1000]  # take the first 1000 R value
    r_strongest_dic_new = {}
    for i in r_strongest_list:
        r_strongest_dic_new[i] = r_strongest_dict[i]
    print(f"Returns number of corners: {len(r_strongest_list)}")
    return r_strongest_dic_new
    
def Harris_corner(gray, gaussion_Window_Size = 5, alpha = 0.04):
    

    # 1. get difference image
    Ix2, Iy2, Ixy = Sobel_filtering(gray)

    # 2. gaussian filtering
    Ix2 = gaussian_filtering(Ix2, K_size=gaussion_Window_Size, sigma=1, msg = "Filtering Ix2")
    Iy2 = gaussian_filtering(Iy2, K_size=gaussion_Window_Size, sigma=1, msg = "Filtering Iy2")
    Ixy = gaussian_filtering(Ixy, K_size=gaussion_Window_Size, sigma=1, msg = "Filtering Ixy^2")

    # 3. corner detect
    strongest_corners = corner_detect(gray, Ix2, Iy2, Ixy, k=alpha)

    return strongest_corners

def harris_Read_Plot(img_Left, img_Right, gaussion_Window_Size, alpha):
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
    
    # Gaussian blur
    print('start detect harris corners...')
    px_array_left = IPSmooth.computeGaussianAveraging3x3(px_array_left_original, image_width, image_height)
    px_array_right = IPSmooth.computeGaussianAveraging3x3(px_array_right_original, image_width, image_height)

    # transform image to numpy array
    gray_left = np.array(px_array_left)
    gray_right = np.array(px_array_right)

    corners_In_left = Harris_corner(gray_left, gaussion_Window_Size=gaussion_Window_Size, alpha=alpha)
    corners_In_Right = Harris_corner(gray_right, gaussion_Window_Size=gaussion_Window_Size, alpha= alpha)
    #%% plot the results
    fig1, axs1 = pyplot.subplots(1, 2, figsize=(12, 5.5))

    axs1[0].set_title(f'Harris response left, window size: {gaussion_Window_Size}, alpha: {alpha}')
    axs1[1].set_title(f'Harris response right, window size:{gaussion_Window_Size}, alpha: {alpha}')
    axs1[0].imshow(gray_left, cmap='gray')
    axs1[1].imshow(gray_right, cmap='gray')

    for (r_value, position) in corners_In_left.items():
        axs1[0].add_patch(Circle((position[1], position[0]), 1, color='r'))

    for (r_value, position) in corners_In_Right.items():
        axs1[1].add_patch(Circle((position[1], position[0]), 1, color='r'))
    pyplot.show()