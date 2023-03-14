
import numpy as np

class Rectification:
    """
    This class takes in calibration parameters of stereo images and 
    output the homography transformation matrix for left and right images
    """
    def __init__(self, K1, K2, R1, R2, t1, t2) -> None:
        self.K_new = self.calculate_K_new(K1, K2)
        self.c1 = self.calculate_C(R1, t1)
        self.c2 = self.calculate_C(R2, t2)
        self.baseline = self.c1 - self.c2
        self.R_new = self.calculate_R_new(R1)
        self.H = self.calculate_H(K1, K2, np.c_[R1, t1], np.c_[R2, t2])

    def calculate_C(self, R, t):
        return -np.transpose(R).dot(t)

    def calculate_K_new(self, K1, K2):
        K_new = np.add(K1, K2)/2
        # K_new[0,1] = 0
        return K_new
    
    
    def calculate_R_new(self, R1):
        Vx = self.normalize(self.baseline)
        Vy = self.normalize(np.cross(R1[2], Vx))
        Vz = self.normalize(np.cross(Vx, Vy))
        R_new = np.array([Vx, Vy, Vz])
        return R_new

    def calculate_H(self, k1, k2, M1, M2):
        P_old1 = np.dot(k1, M1)
        P_old2 = np.dot(k2, M2)

        Mnew1 = np.c_[self.R_new, M1[:, -1]]
        Mnew2 = np.c_[self.R_new, M2[:, -1]]

        Pn1 = np.dot(self.K_new, Mnew1)
        Pn2 = np.dot(self.K_new, Mnew2)
        H1 = Pn1[:, :3].dot(np.linalg.pinv(P_old1[:, :3]))
        H2 = Pn2[:, :3].dot(np.linalg.pinv(P_old2[:, :3]))
        # print(H1)
        return (H1, H2)


    def normalize(self, mat):
        return mat / np.linalg.norm(mat)