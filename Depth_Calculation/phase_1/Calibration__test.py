
import numpy as np
from Calibration import Calibration

if __name__ == "__main__":
    corners = np.load("../data/corners.npy")
    print("corner.shape: ", corners.shape)
    for i in range(10):
        print(f"world cord: {corners[i][:3]}, u v: {corners[i][-2:]}")
    calbration = Calibration()
    projection_Matrix = calbration.calculate(corners)
    print(projection_Matrix)
    for point in corners:
        (u, v) = calbration.transForm(point[:3])
        print(f"Actual (u, v): ({point[3]}, {point[4]}), calculated (u, v): ({u}, {v})")