
from math import *
from multiprocessing import set_forkserver_preload
import numpy as np


def euclideanDistance2d(x):
    # euclidean distance from x to (0,0)
    return sqrt((x[0]*x[0]) + (x[1]*x[1]))


def match_Sign(x, y):
    # returns true if x and y have same sign
    return (x < 0.0 and y < 0.0) or (x >= 0.0 and y >= 0.0)


def matrix_To_Euler(M):
    heading = atan2(-M[2][0], M[0][0])
    attitude = asin(M[1][0])
    bank = atan2(-M[1][2], M[1][1])
    return (heading, attitude, bank)


def euler_To_Matrix(heading, attitude, bank):
    # Convert euler angles back to matrix
    sin_a, cos_a = sin(attitude), cos(attitude)
    sin_b, cos_b = sin(bank), cos(bank)
    sin_h, cos_h = sin(heading), cos(heading)

    return [
        [
            cos_h * cos_a,
            (-cos_h * sin_a * cos_b) + (sin_h * sin_b),
            (cos_h * sin_a * sin_b) + (sin_h * cos_b)
        ],
        [
            sin_a,
            cos_a * cos_b,
            -cos_a * sin_b
        ],
        [
            -sin_h * cos_a,
            (sin_h * sin_a*cos_b) + (cos_h * sin_b),
            (-sin_h * sin_a*sin_b) + (cos_h * cos_b)
        ]
    ]


def make_Orthonormal(M):
    euler = matrix_To_Euler(M)
    matrix = euler_To_Matrix(*euler)
    return matrix


class Tsai:
    def __init__(self, cx, cy, delta_x=None, delta_y=None) -> None:
        self.cx = cx
        self.cy = cy
        if delta_x and delta_y:
            self.is_Known_Delts = True
            self.delta_x = delta_x
            self.delta_y = delta_y
        else:
            self.is_Known_Delts = False
    # give the data to this object

    def setData(self, data):
        self.cord_World = data[:, :3]
        self.ucvc = [[point[-2] - self.cx, self.cy - point[-1]] for point in data]
        if self.is_Known_Delts:
            self.cord_Cam = np.array(
                [self.uv_To_Cam(point[-2:]) for point in data])
            self.__calculate()
    # call this function to calculate all the parameters

    def __calculate(self):
        self.L = self.__calculate_L()
        self.Ty = self.__calculate_Ty()
        self.Tx = self.__calculate_Tx()
        self.R = self.__calculate_R()
        (self.f, self.Tz) = self.__calculate_f_Tz()
        self.K = [
            [-1 / self.delta_x, 0, self.cx],
            [0, 1 / self.delta_y, -self.cy],
            [0, 0, 1]]
        self.R1 = [[1, 0, 0, 0],
                   [0, 1, 0, 0],
                   [0, 0, 1 / self.f, 0]]
        self.RT = [[self.R[0][0], self.R[0][1], self.R[0][2], self.Tx],
                   [self.R[1][0], self.R[1][1], self.R[1][2], self.Ty],
                   [self.R[2][0], self.R[2][1], self.R[2][2], self.Tz],
                   [0,0,0,1]]
        self.RT_inv = np.linalg.pinv(self.RT)
        self.Oc = np.dot(self.RT_inv, np.transpose([0,0,0,1]))
        # self.KRT = np.dot(np.dot(self.K, self.R1), self.RT)
    # helper trans pixel cordinates to camera cordinates

    def uv_To_Cam(self, point):
        if self.is_Known_Delts:
            return [self.delta_x * (point[0] - self.cx), self.delta_y * (self.cy - point[1])]
        else:
            return [point[0] - self.cx, self.cy - point[1]]

    def cam_To_uv(self, point):
        u = point[0] / self.delta_x + self.cx
        v = self.cy - point[1] / self.delta_y
        return (u, v)

    def world_To_Cam(self, point):
        z = np.dot(self.R[2], point) + self.Tz
        x = self.sx * self.f * (np.dot(self.R[0], point) + self.Tx) / z
        y = self.f * (np.dot(self.R[1], point) + self.Ty) / z
        return self.cam_To_uv((x, y))
    
    def cam_To_World(self):
        world_List = []
        for point in self.ucvc[:70]:
            x = np.dot(self.RT_inv, [*point, self.f, 1])
            t  = self.Oc[1] / (x[1] - self.Oc[1])
            world = self.Oc - t*(x-self.Oc)
            world = world/world[-1]
            world_List.append(world)
        for point in self.ucvc[:70]:
            x = np.dot(self.RT_inv, [*point, self.f, 1])
            t  = self.Oc[0] / (x[0] - self.Oc[0])
            world = self.Oc - t*(x-self.Oc)
            world = world/world[-1]
            world_List.append(world)
        return world_List
            
    # step 2 calculate L
    def __calculate_L(self):
        M = self.__construct_M()
        Xd = self.__construct_Xd()
        M_inv = np.linalg.pinv(M)
        return np.dot(M_inv, Xd)
    # step 2 helper construct M matrix

    def __construct_M(self):
        M = []
        for (d, w) in zip(self.cord_Cam, self.cord_World):
            (xd, yd) = d
            (xw, yw, zw) = w
            M.append([yd*xw, yd*yw, yd*zw, yd, -xd*xw, -xd*yw, -xd*zw])
        return np.array(M)
    # step 2 helper construct xd matrix

    def __construct_Xd(self):
        return self.cord_Cam[:, 0]

    # step 3 calculate ty
    def __calculate_Ty(self):
        [a1, a2, a3, a4, a5, a6, a7] = self.L
        (furthest_Point_World, furthest_Point_cam) = max(zip(self.cord_World,
                                                             self.cord_Cam), key=lambda point: euclideanDistance2d(point[1]))
        ty = 1.0 / sqrt(a5**2 + a6**2 + a7**2)
        tx = a4 * ty
        # step 4 calculate sx
        self.sx = abs(ty) * sqrt(a1**2 + a2**2 + a3**2)
        r1 = np.array([a1, a2, a3]) * ty
        r2 = np.array([a5, a6, a7]) * ty

        xt = np.dot(r1, furthest_Point_World) + tx
        yt = np.dot(r2, furthest_Point_World) + ty

        # step 5 find sign of Ty
        if (match_Sign(xt, furthest_Point_cam[0]) and match_Sign(yt, furthest_Point_cam[1])):
            return ty
        else:
            return -ty
    # step 6 a recalculate Rotation

    def __calculate_R(self):
        R_raw = self.__calculate_Rotation_Raw()
        # step 7 make orthonomormality
        R = make_Orthonormal(R_raw)
        return R

    # step 6 a helper calculate the matrix raw

    def __calculate_Rotation_Raw(self):
        r1 = self.L[:3] * self.Ty / self.sx
        r2 = self.L[4:7] * self.Ty
        r3 = np.cross(r1, r2)
        return np.hstack([r1, r2, r3]).reshape(3, 3)

    # step 6 b recalculate Tx
    def __calculate_Tx(self):
        return self.L[3] * self.Ty / self.sx

    # step 8 approximate f and z
    def __calculate_f_Tz(self):
        uy = np.add([np.dot(self.R[1], point)
                    for point in self.cord_World], self.Ty)
        uz = np.array([np.dot(self.R[2], point) for point in self.cord_World])
        yd = self.cord_Cam[:, 1]
        M = np.column_stack((uy, -yd))

        # Find an approximation of P
        inverseM = np.linalg.pinv(M)
        x = uz * yd
        return np.dot(inverseM, x)  # [ f, tz ]


    def get_homogenous_rotation_matrix(self):
        rotation_matrix =[
            [*self.R[0], 0],
            [*self.R[1], 0],
            [*self.R[2], 0]
        ]
        rotation_matrix.append([0, 0, 0, 1])
        return np.array(rotation_matrix)

    def get_translation_matrix(self):
        translation_matrix = [
            [1, 0, 0, self.Tx],
            [0, 1, 0, self.Ty],
            [0, 0, 1, self.Tz],
            [0, 0, 0, 1]
        ]
        return translation_matrix

    def transformation_matrix(self):
        transformation_matrix = np.dot(self.get_translation_matrix(), self.get_homogenous_rotation_matrix())
        return transformation_matrix

    def get_camera_matrix_1(self):
        camera_matrix_1 = np.array([
            [-1 / self.delta_x, 0, self.cx],
            [0, -1 / self.delta_y, self.cy],
            [0, 0, 1]
        ])
        return camera_matrix_1

    def get_camera_matrix_2(self):
        camera_matrix_2 = np.array([
            [1, 0, 0, 0],
            [0, 1, 0, 0],
            [0, 0, 1 / self.f, 0]
        ])
        return camera_matrix_2