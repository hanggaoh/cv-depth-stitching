from Rectification import Rectification

import numpy as np
from main import transform_Image


if __name__ == "__main__":
    camera = "W3"
    K1 = np.load(f"../phase_2/K_left_{camera}.npy")
    print(f"K left: \n{K1}")
    K2 = np.load(f"../phase_2/K_right_{camera}.npy")
    print(f"K right: \n{K2}")

    M1 = np.load(f"../phase_2/M_left_{camera}.npy")
    print(f"M left: \n{M1}")
    M2 = np.load(f"../phase_2/M_right_{camera}.npy")
    print(f"M right: \n{M2}")
    rect = Rectification(K1=K1,
                         K2=K2,
                         R1=M1[:3,:3],
                         R2=M2[:3,:3],
                         t1=M1[:3, 3],
                         t2=M2[:3, 3])

    h1, h2 = rect.H

    transform_Image(f"../phase_2/material/{camera}_L.jpg", h1, f"{camera}_L.jpg")
    transform_Image(f"../phase_2/material/{camera}_R.jpg", h2, f"{camera}_R.jpg")
