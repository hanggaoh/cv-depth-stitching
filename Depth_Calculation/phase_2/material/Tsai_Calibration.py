# COMPSCI 773: Intelligent Vision Systems
# Assignment 2 Phase 1
# Stereo Vision Pipeline
# Authors: Nicholas Berg and Neville Loh

# Aim: Optical Distortion Free Camera Calibration

# Requirements
# 1. Adapt the Python code provided to extract features points from an image of the calibration object.
# 2. Create your own python code to compute the parameters of the Tsai calibration camera calibration algorithm as seen in class.
# 3. Extend your program to compute the camer calibration error (avg + stdev) in the image plane (pixels) and the cube frame (mm).
# 4. Write a short report with tables of results from your calibration and calibration error code.

# From the python code we are given:
# Square size 33.8 mm (code takes cm as parametert)
# 10 rows by 7 columns of corners
# 1.8 cm offset from the "fold line"

# ADDITIONAL CAMERA DATA
# Camera:               FujiFilm W3
# Image Width (px):     3584 (from the image, not the sensor!)
# Sensor Width (px):    3648
# Image Height (px):    2016 (from the image, not the sensor!)
# Sensor Height (px):   2736
# Sensor Size (mm):     6.17 x 4.55 form https://www.dpreview.com/products/fujifilm/compacts/fujifilm_w3/specifications
# Pixel Width (um):     1.72
# Pixel Height (um):    2.26

import copy
# import os
import numpy as np
import pandas as pd
# import matplotlib.pyplot as plt
# import Tsai_extract_coordinates as extract
import cv2
# import datetime as datetime
import csv


class RotationMatrix:
    # A rotation matrix should have the form:
    #         [
    #         [ r1, r2, r3 ],
    #         [ r4, r5, r6 ],
    #         [ r7, r8, r9 ]
    #         ]
    def __init__(self, rotation_matrix):
        self.r11 = rotation_matrix[0][0]
        self.r12 = rotation_matrix[0][1]
        self.r13 = rotation_matrix[0][2]
        self.r21 = rotation_matrix[1][0]
        self.r22 = rotation_matrix[1][1]
        self.r23 = rotation_matrix[1][2]
        self.r31 = rotation_matrix[2][0]
        self.r32 = rotation_matrix[2][1]
        self.r33 = rotation_matrix[2][2]

    def getRotationMatrix(self):
        return [[self.r11, self.r12, self.r13],
                [self.r21, self.r22, self.r23],
                [self.r31, self.r32, self.r33]]


# CAMERA CALIBRATION BY STEPS
#   (FROM LECTURE SLIDES WEEK 8)

# DEFINITIONS:
# non-coplanar 3D points inthe calibration object with coordinates given in the 3D world reference frame:
#   [Xw, Yw, Zw] (3D coordinates in the world frame)
# Corresponding coordinates in the image plane and in pixel units of the above calibration points
#    [u, v] u is x (horizontal) v is y (vertical)
# Camera Pixel Size
#       (delta (for x and y), or delta_x and delta_y for non-square)
# Assuming no decentering distortion, that is the trace of the camera’s
# optical axis is at the center of the image plane: Image center
# coordinates cx = W/2 and cy = H/2 where W is the image width
# and H is the image height to perform a 2D translation with image
# center cx and cy from the 2D centered camera reference frame (pixel
# units) to image pixel coordinates

class TsaiCalibrationModel:
    """
    Stores the parameters of the Tsai Model:
    Consists of the following:
        RotationMatrix: A 3D rotation matrix (world reference frame to camera reference frame)
        TranslationVector: A 3D translation vector (world reference frame to camera reference frame)
        k1: Distortion removal (non-linear process) with k1 as the first order radial distortion parameter
        sx: The scale sx

    """

    def __init__(self, calibration_image, calibration_coordinates, verbose=False):
        self.__test_image = calibration_image  # Take the calibration image as a cv2 image
        self.__coordinates = calibration_coordinates  # Take a Tsai_extract_coordinate output
        self.verbose = verbose  # Verbose (more console output if set True)
        self.__cx, self.__cy = self.set_image_center_coordinates()
        self.__delta_x = 1.691 / 1000  # Width of an individual pixel in mm (from camera datasheet)
        self.__delta_y = 1.663 / 1000  # Height of an individual pixel in mm (from camera datasheet)
        self.__sx = 1  # Set default value of sx to 1 until it can be adjusted later
        self.__L = self.calculate_L()
        self.__ty = self.calculate_ty_magnitude()
        if not self.check_ty_sign_correct():
            self.__ty = -self.__ty
        self.__sx = self.calculate_sx()
        self.__tx = self.calculate_tx()
        self.__rotation_matrix_object = self.create_rotation_matrix_object()
        self.__f, self.__tz = self.calculate_f_tz()
        # print(self.__L)

    # STEP 1:
    # Find coordinates [xd, yd] in the distorted image from the lattice coordinates [u,v] assuming that
    # [cx, cy] is the image center
    #  sx is the scale, we initially set to 1 and determinate later in step 4
    def set_image_center_coordinates(self):
        image_width = self.__test_image.shape[1]
        image_height = self.__test_image.shape[0]
        cx = image_width // 2
        cy = image_height // 2
        return cx, cy

    def convert_lattice_coordinates_to_image_coordinates(self, u, v):
        xd = self.__sx * self.__delta_x * (self.__cx - u)
        yd = self.__delta_y * (self.__cy - v)
        return xd, yd

    # STEP 2:
    # Find 7 parameters of transforming image coordinates into world coordinates
    # Ultimately we are determining the parameter vector L
    # We are using L = (M^T . M)^-1 . M^T X
    def calculate_L(self):
        # From the given Tsai_extract_coordinates.py file we have the coordinates in the following form:
        # each row in coordinates is the X, Y, Z, u, v coordinates of the points
        M = []  # M is the N × 7 matrix with the row vectors miT .
        X = []  # X is the N × 1 vector of xd;i values
        for coordinate in self.__coordinates:
            u, v = coordinate[3], coordinate[4]
            xd, yd = self.convert_lattice_coordinates_to_image_coordinates(u, v)
            Xw, Yw, Zw, = coordinate[0], coordinate[1], coordinate[2]
            new_row_of_M = [yd * Xw, yd * Yw, yd * Zw, yd, -xd * Xw, -xd * Yw, -xd * Zw]
            M.append(new_row_of_M)
            X.append(xd)
        X_matrix = np.array(X)
        M_matrix = np.array(M)
        M_M_inverse = np.linalg.pinv(np.dot(np.transpose(M_matrix), M_matrix))
        L = np.dot(np.dot(M_M_inverse, np.transpose(M_matrix)), X)

        if (self.verbose):
            print(f'Matrix M (shape:{M_matrix.shape})in the calcualtion of L:')
            print(M_matrix)
            print(f'Vector X (shape:{X_matrix.shape})in the calcualtion of L:')
            print(X)
            print("finally we have L:")
            print(L)
            # L = (1/ty)*[sx*r11, sx*r12, sx*r13, sx*tx, r21, r22, r23]^T
        return L

    ## STEP 3
    # Find the Y-coordinate of the translation vector using the parameter vector L
    # Obtained at step 2 and the orthnomarlity property of the rotation matrix R
    def calculate_ty_magnitude(self):
        ty = 1.0 / np.sqrt(((self.__L[4] ** 2) + (self.__L[5] ** 2) + (self.__L[6] ** 2)))
        return ty

    ## STEP 4
    def calculate_sx(self):
        # Using slide 45 sx = abs(ty) * sqrt (a1^2 + a2^2 + a3^2)
        sx = abs(self.__ty) * np.sqrt((self.__L[0] ** 2) + (self.__L[1] ** 2) + (self.__L[2] ** 2))
        return sx

    ## STEP 5
    def check_ty_sign_correct(self):
        # Extract the furthest point in coordinates
        furthest_point = self.__coordinates[0]
        furthest_point_distance = 0
        for point in self.__coordinates:
            distance = np.sqrt((point[3] - self.__cx) ** 2 + (point[4] - self.__cy) ** 2)
            if (distance > furthest_point_distance):  # Need to fix the logic here
                furthest_point = point
                furthest_point_distance = distance
        Xw, Yw, Zw, = furthest_point[0], furthest_point[1], furthest_point[2]

        if self.verbose:
            print(f'Furthest point is {furthest_point} at distance {furthest_point_distance}')
        L = self.__L
        ty = self.__ty

        # compute the parameters:
        r11 = L[0] * ty
        r12 = L[1] * ty
        r13 = L[2] * ty
        r21 = L[4] * ty
        r22 = L[5] * ty
        r23 = L[6] * ty
        tx = L[3] * ty
        # Check that the signs agree
        sign_1 = 0 < (r11 * Xw + r12 * Yw + r13 * Zw + tx)
        sign_2 = 0 < (r21 * Xw + r22 * Yw + r23 * Zw + ty)
        # print(f'we find sign1:{sign_1} and sign2:{sign_2} for ty:{ty}')
        return sign_1 == sign_2

    ## STEP 6
    # Recalculate the 6 components of the rotation matrix R and the X-component
    # of the translation vector t
    # Using the equations from Slide 47 of CS_773_week8_Camera_calibration-1.pdf
    def caculate_row_1_and_2_of_rotation_matrix(self):
        r11 = self.__L[0] * (self.__ty / self.__sx)
        r12 = self.__L[1] * (self.__ty / self.__sx)
        r13 = self.__L[2] * (self.__ty / self.__sx)
        r21 = self.__L[4] * self.__ty
        r22 = self.__L[5] * self.__ty
        r23 = self.__L[6] * self.__ty
        if self.verbose:
            print(f'rows 1 and 2 of rotation matrix: {[[r11, r12, r13], [r21, r22, r23]]}')
        return [[r11, r12, r13], [r21, r22, r23]]

    ## STEP 7
    def calculate_row_3_of_rotation_matrix(self, top_two_rows):
        row1 = top_two_rows[0]
        row2 = top_two_rows[1]
        # given the first two rows of the rotation matrix
        # row1 = [r11, r12, r13] and row2 = [r21, r22, r23]
        row3 = np.cross(row1, row2)
        row3 = row3.tolist()
        if self.verbose:
            print(f'row 3 of rotation matrix: {row3}')
        return row3

    ## Put the Step 6 and Step 7 steps together
    def create_rotation_matrix_object(self):
        top_two_rows_rotation_matrix = self.caculate_row_1_and_2_of_rotation_matrix()
        third_row_rotation_matrix = self.calculate_row_3_of_rotation_matrix(top_two_rows_rotation_matrix)
        rotation_matrix_object = RotationMatrix(
            [top_two_rows_rotation_matrix[0], top_two_rows_rotation_matrix[1], third_row_rotation_matrix])
        return rotation_matrix_object

    ## STEP 8
    # Approximate the focal length f and the Z-coordinate of the trasnlation vector
    # taking no account of the lense distortion.
    def calculate_uys(self):
        uy_list = []
        r21 = self.__rotation_matrix_object.r21
        r22 = self.__rotation_matrix_object.r22
        r23 = self.__rotation_matrix_object.r23
        ty = self.__ty
        for point in self.__coordinates:
            uyi = r21 * point[0] + r22 * point[1] + r23 * point[2] + ty
            uy_list.append(uyi)
        return uy_list

    def calculate_uzs(self):
        uz_list = []
        r31 = self.__rotation_matrix_object.r31
        r32 = self.__rotation_matrix_object.r32
        r33 = self.__rotation_matrix_object.r33
        for point in self.__coordinates:
            uzi = r31 * point[0] + r32 * point[1] + r33 * point[2]
            uz_list.append(uzi)
        return uz_list

    def calculate_yds(self):
        yd_list = []
        for coordinate in self.__coordinates:
            u, v = coordinate[3], coordinate[4]
            xd, yd = self.convert_lattice_coordinates_to_image_coordinates(u, v)
            yd_list.append(yd)
        return yd_list

    def calculate_f_tz(self):
        uy_list = self.calculate_uys()
        uz_list = self.calculate_uzs()
        yd_list = self.calculate_yds()
        negative_yd_list = [-yd for yd in yd_list]
        big_M = np.transpose(np.array([uy_list, negative_yd_list]))
        little_M = np.transpose(np.array([uz * yd for uz, yd in zip(uz_list, yd_list)]))
        big_M_t_M_inv = np.linalg.inv(np.dot(np.transpose(big_M), big_M))
        big_M_t_little_m = np.dot(np.transpose(big_M), little_M)
        f_tz = np.dot(big_M_t_M_inv, big_M_t_little_m)
        # print(f'f_tz is {f_tz}')
        self.__f = f_tz[0]
        self.__tz = f_tz[1]
        return f_tz[0], f_tz[1]

    def calculate_tx(self):
        tx = self.__L[3] * (self.__ty / self.__sx)
        return tx

    def get_rotation_matrix(self):
        return self.__rotation_matrix_object.getRotationMatrix()

    def get_homogenous_rotation_matrix(self):
        rotation_matrix = copy.deepcopy(self.get_rotation_matrix())
        rotation_matrix[0].append(0)
        rotation_matrix[1].append(0)
        rotation_matrix[2].append(0)
        rotation_matrix.append([0, 0, 0, 1])
        return np.array(rotation_matrix)

    def get_translation_matrix(self):
        translation_matrix = [
            [1, 0, 0, self.__tx],
            [0, 1, 0, self.__ty],
            [0, 0, 1, self.__tz],
            [0, 0, 0, 1]
        ]
        return translation_matrix

    def transformation_matrix(self):
        transformation_matrix = np.dot(self.get_translation_matrix(), self.get_homogenous_rotation_matrix())
        # print(f'trasnfomraiton matrix = {transformation_matrix}')
        return transformation_matrix

    def get_camera_matrix_1(self):
        camera_matrix_1 = np.array([
            [-1 / self.__delta_x, 0, self.__cx],
            [0, -1 / self.__delta_y, self.__cy],
            [0, 0, 1]
        ])
        return camera_matrix_1

    def get_camera_matrix_2(self):
        camera_matrix_2 = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1 / self.__f, 0]
        ])
        return camera_matrix_2

    def get_combined_camera_and_transform_matrix(self):
        transformation_matrix = self.transformation_matrix()
        combined_camera_matrix = np.dot(self.get_camera_matrix_1(), self.get_camera_matrix_2())
        camera_transformation_matrix = np.dot(combined_camera_matrix, transformation_matrix)
        return camera_transformation_matrix

    def getf(self):
        return self.__f


def convert_world_cooridnates_to_pixel_coordinates(world_coordinates, tsai_model):
    """
    calculates a pixel coordinate given a world coordinate and a tsai calibration model.
    """
    camera_transformation_matrix = tsai_model.get_combined_camera_and_transform_matrix()
    new_coordinates = []
    for point in world_coordinates:
        new_point = np.dot(camera_transformation_matrix, np.array([point[0], point[1], point[2], 1]))
        distance = np.sqrt(
            (point[3] - (new_point[0] / new_point[2])) ** 2 + (point[4] - new_point[1] / new_point[2]) ** 2)
        new_coordinates.append((new_point[0] / new_point[2], new_point[1] / new_point[2], distance))
    return new_coordinates


def convert_pixel_cooridnates_to_world_coordinates(world_coordinates, tsai_model):
    """
    calculates a world coordinate given a pixel coordinate and a tsai calibration model.
    """
    new_OC_coords = []
    RT_inverted = np.linalg.inv(tsai_model.transformation_matrix())
    Oc_world = np.array(RT_inverted.dot(np.transpose([0, 0, 0, 1])))

    for point in world_coordinates:
        xd, yd = tsai_model.convert_lattice_coordinates_to_image_coordinates(point[3], point[4])
        new_OC_coords.append([xd, yd, tsai_model.getf(), 1])

    Mw = np.dot(RT_inverted, np.transpose(new_OC_coords))
    newXPlane = []
    newYPlane = []

    for i in range(Mw.shape[1]):
        t = -Oc_world[0] / (Mw[0][i] - Oc_world[0])
        t1 = -Oc_world[1] / (Mw[1][i] - Oc_world[1])

        # points in the x plane
        xx = Oc_world[0] + t * (Mw[0][i] - Oc_world[0])
        y = Oc_world[1] + t * (Mw[1][i] - Oc_world[1])
        z = Oc_world[2] + t * (Mw[2][i] - Oc_world[2])

        # points in the y plane
        x = Oc_world[0] + t1 * (Mw[0][i] - Oc_world[0])
        yy = Oc_world[1] + t1 * (Mw[1][i] - Oc_world[1])
        z2 = Oc_world[2] + t1 * (Mw[2][i] - Oc_world[2])
        newXPlane.append([xx, y, z])
        newYPlane.append([x, yy, z2])

    result = newYPlane[:len(newXPlane) // 2] + newXPlane[len(newYPlane) // 2:]

    for i, point in enumerate(result):
        x, y, z = world_coordinates[i][0], world_coordinates[i][1], world_coordinates[i][2]
        x2, y2, z2, = point[0], point[1], point[2]
        error = np.sqrt((x - x2) ** 2 + (y - y2) ** 2 + (z - z2) ** 2)
        point += [error, ]

    return result


def export_coordinates_to_csv(coordinates, mapped_2d_coordinates, mapped_3d_coordinates, camera):
    original_coordinates = pd.DataFrame(coordinates)
    original_coordinates.columns = ['X_original_input', 'Y_original_input', 'Z_original_input',
                                    'u_original_input', 'v_original_input']
    mapped_2d_from_3d = pd.DataFrame(mapped_2d_coordinates)
    mapped_2d_from_3d.columns = ['u_Tsai_mapped', 'v_Tsai_mapped', 'error_in_pixels']
    # 2d error
    mean_2d = np.mean(np.array(mapped_2d_coordinates)[:, 2])
    std_2d = np.std(np.array(mapped_2d_coordinates)[:,2])
    # 3d
    mapped_3d_from_2d = pd.DataFrame(mapped_3d_coordinates)
    mapped_3d_from_2d.columns = ['X_Tsai_mapped', 'Y_Tsai_mapped', 'Z_Tsai_mapped', 'error_in_mm']
    # 3d error
    mean_3d = np.mean(np.array(mapped_3d_coordinates)[:, 3])
    std_3d = np.std(np.array(mapped_3d_coordinates)[:,3])

    # concanate output
    output = original_coordinates.join(mapped_2d_from_3d)
    output = output.join(mapped_3d_from_2d)

    output.to_csv(f'./tsai_coordinate_output_{camera}.csv')
    print(f"{camera} 2d error mean: {mean_2d}, std: {std_2d} px")
    print(f"{camera} 3d error mean: {mean_3d}, std: {std_3d} mm")

    print("saved successfuly")


def read_csv(filename):
    csv_reader = csv.reader(open(filename))
    coordinates = []
    is_first_line = True
    for line in csv_reader:
        if is_first_line:
            is_first_line = False
            continue
        else:
            ll = []
            for l in line:
                l = float(l)
                ll.append(l)
            coordinates.append(ll)

    # print(coordinates)
    return coordinates


def get_coordinates_to_csv(image_file, csv_file, camera):
    # global TIMESTAMP
    # TIMESTAMP = datetime.datetime.utcnow().timestamp()
    # test_image = cv2.imread("./material/W3_L.jpg")
    # coordinates = read_csv('./material/W3_Coords_L.csv')
    test_image = cv2.imread(image_file)
    coordinates = read_csv(csv_file)
    tsai_model = TsaiCalibrationModel(test_image, coordinates, verbose=False)

    # Use the Tsai calibration parameters to map 3D-world-coordinates to 2D-pixel-coordinates
    mapped_2d_coordinates = convert_world_cooridnates_to_pixel_coordinates(coordinates, tsai_model)

    # Use the Tsai calibration parameters to map 2D-pixel-coordinates to 3D-world-coordinates
    mapped_3d_coordinates = convert_pixel_cooridnates_to_world_coordinates(coordinates, tsai_model)

    export_coordinates_to_csv(coordinates, mapped_2d_coordinates, mapped_3d_coordinates, camera)

# def main():
#     # global TIMESTAMP
#     # TIMESTAMP = datetime.datetime.utcnow().timestamp()
#     # # First setup the board object, the location of the test image, the coordinates extracted, and the tsai_model
#     # board = extract.TsaiBoard(33.8, 10, 7, 18,
#     #                           18)  # Square size, number of rows of corners, number of columns of corners, left offset, right offset
#     test_image = cv2.imread("./material/W3_L.jpg")
#     # coordinates = extract.GetTsaiGrid(test_image, board, debug=False)
#     coordinates = read_csv('./material/W3_Coords_L.csv')
#     tsai_model = TsaiCalibrationModel(test_image, coordinates, verbose=False)
#
#     # Use the Tsai calibration parameters to map 3D-world-coordinates to 2D-pixel-coordinates
#     mapped_2d_coordinates = convert_world_cooridnates_to_pixel_coordinates(coordinates, tsai_model)
#
#     # Use the Tsai calibration parameters to map 2D-pixel-coordinates to 3D-world-coordinates
#     mapped_3d_coordinates = convert_pixel_cooridnates_to_world_coordinates(coordinates, tsai_model)
#
#     export_coordinates_to_csv(coordinates, mapped_2d_coordinates, mapped_3d_coordinates,'W3_L')
#
#
# if __name__ == "__main__":
#     main()
