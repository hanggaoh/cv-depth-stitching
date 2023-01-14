# Requirement
We listed the required packages in [requirements.txt](requirements.txt). Install them first. The opencv packages are only used to input/ouput images and to some basic transformations like perspective tranformation used in rectification.

# Image stitching
Phase 1 is to calculate all the corners. In phase 2, we calculate the matching pairs of descriptors of corners. Finally, we implemented affine and homography to stitching the images. In the main() function, it takes several arguments such as the file names and alpha, theshold for ncc algorthm, for better functionality and testing different images and parameters.

# 3D deepth calculation
To run the program:

for phase_1
```
cd Assignment2/phase_1
python main.py
```
for phase_2
```
cd Assignment2/phase_2
python main.py
```
for phase_3
```
cd Assignment2/phase_3
python main.py
```
