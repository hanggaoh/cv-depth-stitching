import numpy as np
from phase_3.Model_Base import Model_Base
class Homography(Model_Base):
    def calculate(self, points):
        """
        Direct linear transformation algorithm

        :param points: the matching points of ncc
        :return: homography matrix
        """
        matrix_A = []  # Construct matrix
        for c_point in points:
            row1 = [0, 0, 0, c_point[0][0], c_point[0][1], 1, (-1) * c_point[1][1] * c_point[0][0],
                    (-1) * c_point[1][1] * c_point[0][1], (-1) * c_point[1][1]]
            row2 = [c_point[0][0], c_point[0][1], 1, 0, 0, 0, (-1) * c_point[1][0] * c_point[0][0],
                    (-1) * c_point[1][0] * c_point[0][1], (-1) * c_point[1][0]]

            matrix_A.append(row1)
            matrix_A.append(row2)

        matrix_A = np.array(matrix_A)

        _, _, vh = np.linalg.svd(matrix_A)

        normalized_singular_vector = vh[-1] / vh[-1][-1]

        normalized_singular_vector = normalized_singular_vector.reshape((3, 3))

        # print('transformation matrix:\n{}\n'.format(normalized_singular_vector))

        return normalized_singular_vector
    def transform(self, point, transform):
        trans = [point[0], point[1], 1]
        tf_img_xy1 = np.dot(transform, trans)
        tf_img_xy1 = tf_img_xy1 / tf_img_xy1[-1]
        return tf_img_xy1[:-1]

