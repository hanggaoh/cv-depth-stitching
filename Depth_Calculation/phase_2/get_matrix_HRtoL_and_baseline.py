from cv2 import mean
import numpy as np
import cv2
import csv

from material.Tsai_Calibration import TsaiCalibrationModel, convert_pixel_cooridnates_to_world_coordinates, convert_world_cooridnates_to_pixel_coordinates


def calculate_Distance_Two_2d_Points(point_L, point_R):
    """Point L and R should have same demension"""
    return np.linalg.norm(np.array(point_L) - np.array(point_R))

def calculate_Calibration_Error_LtR(coordinatesL, coordinatesR, model_L, model_R):
    """
    :param: coordinatesL: actual coordinates, formats [[x, y, z, u, v], ...]
    :param: model_R used to transform world coordinates to cam coordinats
    :return: mean and standard deviation of errors from left to right
    """
    error = []
    for (row1, row2) in zip(coordinatesL, coordinatesR):
        actual_point = row2[3:5]
        projectPoints = convert_world_cooridnates_to_pixel_coordinates([row1], model_R)[0][:2]
        error.append(calculate_Distance_Two_2d_Points(actual_point, projectPoints))
    # print(f"mean: {np.mean(error), np.std(error)}")
    return (np.mean(error), np.std(error))


def get_matrix_HRtoL_and_baseline(img_file_L, csv_file_L, img_file_R, csv_file_R, camera):
    def read_csv(filename):
        csv_reader = csv.reader(open(filename))
        coordinates = []
        isFirstLine = True
        for line in csv_reader:
            if isFirstLine:
                isFirstLine = False
                continue
            else:
                ll = []
                for l in line:
                    l = float(l)
                    ll.append(l)
                coordinates.append(ll)

        # print(coordinates)
        return coordinates

    test_imageL = cv2.imread(img_file_L)
    coordinatesL = read_csv(csv_file_L)
    tsai_modelL = TsaiCalibrationModel(test_imageL, coordinatesL, verbose=False)
    RtL = tsai_modelL.transformation_matrix()

    test_imageR = cv2.imread(img_file_R)
    coordinatesR = read_csv(csv_file_R)
    tsai_modelR = TsaiCalibrationModel(test_imageR, coordinatesR, verbose=False)

    print('\n\ncamera: {}'.format(camera))
    print("Focal length left: ", tsai_modelL.getf())
    print("Focal length right: ", tsai_modelR.getf())
    k_left = np.dot(tsai_modelL.get_camera_matrix_1(), abs(tsai_modelL.get_camera_matrix_2()[:,:3]))
    k_right = np.dot(tsai_modelR.get_camera_matrix_1(), abs(tsai_modelR.get_camera_matrix_2()[:,:3]))
    print("Left intrinsic matrix: ", k_left)
    print("Right intrinsic matrix: ", k_right)

    np.save(f"K_left_{camera}.npy", k_left)
    np.save(f"K_right_{camera}.npy", k_right)

    print("Left Rotation matrix: ", tsai_modelL.get_rotation_matrix())
    print("Right Rotation matrix: ", tsai_modelR.get_rotation_matrix())

    print("Left translation matrix: ", np.array(tsai_modelL.get_translation_matrix())[:3,3])
    print("Right translation matrix: ", np.array(tsai_modelR.get_translation_matrix())[:3,3])
    np.save(f"M_left_{camera}.npy", tsai_modelL.transformation_matrix())
    np.save(f"M_right_{camera}.npy", tsai_modelR.transformation_matrix())
    RtR = tsai_modelR.transformation_matrix()
    # error L to R
    (mean_Error_L, std_Error_L) = calculate_Calibration_Error_LtR(coordinatesL, coordinatesR, tsai_modelL, tsai_modelR)
    (mean_Error_R, std_Error_R) = calculate_Calibration_Error_LtR(coordinatesR, coordinatesL, tsai_modelR, tsai_modelL)
    print(f"{camera} Left to Right Error, mean: {mean_Error_L}, std: {std_Error_L}")
    print(f"{camera} Right to Left Error, mean: {mean_Error_R}, std: {std_Error_R}")

    # Transform H_{RtoL}
    HRtoL = np.dot(np.linalg.inv(RtR), RtL)
    print('HRtoL matrix: {}'.format(HRtoL))

    test_imageL = cv2.imread(img_file_L)
    test_imageR = cv2.imread(img_file_R)

    centerXL = test_imageL.shape[1]//2
    centerYL = test_imageL.shape[0]//2

    centerXR = test_imageR.shape[0]//2
    centerYR = test_imageR.shape[1]//2

    # WOL/WOR
    WOL = convert_pixel_cooridnates_to_world_coordinates([[0, 0, 0, centerXL, centerYL]], tsai_modelL)[0][:3]
    WOR = convert_pixel_cooridnates_to_world_coordinates([[0, 0, 0, centerXR, centerYR]], tsai_modelR)[0][:3]
    print('WOL: {}'.format(WOL))
    print('WOR: {}'.format(WOR))

    # baseline b
    b = np.linalg.norm(np.array(WOL) - np.array(WOR), ord=None, axis=None, keepdims=False)
    print('baseline: {}'.format(b))
    print('----------')
