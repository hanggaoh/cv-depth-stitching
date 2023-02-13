
import numpy as np
from phase_3.Model_Base import Model_Base
#%%
class Affine(Model_Base):
    def trans(self, point):
        mat = []
        mat.append([*point, 0, 0, 1, 0])
        mat.append([0, 0, *point, 0, 1])
        return np.array(mat)

    def calculate(self, selected_points):
        src = []
        dist = []
        for pair in selected_points:
            src.append([*pair[0], 0, 0, 1, 0])
            src.append([0, 0, *pair[0], 0, 1])
            dist.append(pair[1][0])
            dist.append(pair[1][1])
        src = np.array(src)
        dist = np.array(dist)

        ATA = np.dot(src.T, src)
        ATB = np.dot(src.T, dist)

        result = np.dot(np.linalg.pinv(ATA), ATB)
        return result

    def transform(self, point, transform):
        result = np.dot(self.trans(point), transform)
        return result