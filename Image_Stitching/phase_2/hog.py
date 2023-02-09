import numpy as np

def get_hog(gray, cell_size=5, epsilon=1):
    """

    :param gray:
    :param cell_size: Divide the whole image into several small cell_size x cell_size cells
    :param epsilon: Histogram normalized hyperparameters
    :return:
    """

    def get_grad_xy(gray):
        """
        Magnitude and gradient
        :param gray:
        :return:
        """
        height, width = gray.shape

        # padding before grad
        gray = np.pad(gray, (1, 1), 'edge')

        # get grad x
        gx = gray[1:height + 1, 2:] - gray[1:height + 1, :width]
        # get grad y
        gy = gray[2:, 1:width + 1] - gray[:height, 1:width + 1]
        # replace 0 with
        gx[gx == 0] = 1e-6

        return gx, gy

    def get_mag_grad(gx, gy):
        """
        get magnitude and gradient
        :param gx:
        :param gy:
        :return:
        """
        # get gradient maginitude
        magnitude = np.sqrt(gx ** 2 + gy ** 2)

        # get gradient angle
        np.seterr(divide='ignore', invalid='ignore')
        gradient = np.arctan(gy / gx)
        gradient[gradient < 0] = np.pi / 2 + gradient[gradient < 0] + np.pi / 2

        return magnitude, gradient

    def gradient_histogram(gradient, magnitude, cell_size=5):
        """
        get gradient histogram
        :param gradient:
        :param magnitude:
        :param cell_size:
        :return:
        """

        # prepare quantization table
        gradient_quantized = np.zeros_like(gradient, dtype=np.int)

        # quantization base
        d = np.pi / 9

        # quantization
        for i in range(9):
            gradient_quantized[np.where(
                (gradient >= d * i) & (gradient <= d * (i + 1)))] = i

        height, width = magnitude.shape

        # get cell num
        cell_height = height // cell_size
        cell_width = width // cell_size
        histogram = np.zeros((cell_height, cell_width, 9), dtype=np.float32)

        # each pixel
        for y in range(cell_height):
            for x in range(cell_width):
                for j in range(cell_size):
                    for i in range(cell_size):
                        histogram[y, x, gradient_quantized[y * 4 + j,
                                                           x * 4 + i]] += magnitude[y * 4 + j, x * 4 + i]

        return histogram

    def normalization(histogram, epsilon=1):
        """
        histogram normalization
        :param histogram:
        :param epsilon:
        :return:
        """
        cell_height, cell_width, _ = histogram.shape
        # each histogram
        for y in range(cell_height):
            for x in range(cell_width):
                h_t = np.sqrt(np.sum(histogram[max(y - 1, 0): min(y + 2, cell_height),
                                     max(x - 1, 0): min(x + 2, cell_width)] ** 2) + epsilon)
                histogram[y, x] /= h_t

        return histogram

    gx, gy = get_grad_xy(gray)
    magnitude, gradient = get_mag_grad(gx, gy)
    histogram = gradient_histogram(gradient, magnitude, cell_size=cell_size)
    histogram = normalization(histogram, epsilon=epsilon)

    return histogram
