import numpy as np
import random
from RANSAC import *

# for testing
ncc_points1 = np.load('dataForTest/candidatesA.npy')
ncc_points2 = np.load('dataForTest/candidatesB.npy')

n = 4
inlierMappingThreshold = 1
numberOfRandomDraws = 1001

_, params = RANSAC(ncc_points1, ncc_points2, n=4, inlierMappingThreshold=100, numberOfRandomDraws=100)
print(params)