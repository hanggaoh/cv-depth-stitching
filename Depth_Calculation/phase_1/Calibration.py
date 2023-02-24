import numpy as np

class Calibration:
    # this class calculate calibration using dlt algorthm
    def __init__(self) -> None:
        self.normalized_singular_vector = []

    def calculate(self, points):
        """
        Direct linear transformation algorithm

        :param points: the points of [xw, yw, zw, u, v]
        :return: 3*4 transform matrix that trans world cord to u, v
        """
        matrix_A = []  # Construct matrix
        for (x, y, z, u, v) in points:
            matrix_A.append([x, y, z, 1, 0, 0, 0, 0, -u*x, -u*y, -u*z, -u])
            matrix_A.append([0, 0, 0, 0, x, y, z, 1, -v*x, -v*y, -v*z, -v])

        matrix_A = np.array(matrix_A)

        _, _, vh = np.linalg.svd(matrix_A)

        self.normalized_singular_vector = vh[-1] / vh[-1][-1]

        self.normalized_singular_vector = self.normalized_singular_vector.reshape((3, 4))

        return self.normalized_singular_vector
    
    def transForm(self, world_Cord_Frame_Point):
        """Given a world cord point and transform to u, v using the transform matrix"""
        homo_Cords = np.array([*world_Cord_Frame_Point, 1])
        pixel = np.dot(self.normalized_singular_vector, homo_Cords)
        pixel = pixel / pixel[-1]
        return pixel[:-1]