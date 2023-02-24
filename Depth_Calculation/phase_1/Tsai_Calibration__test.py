
from Tsai_Calibration import *
from Error import Error

corners = np.load("../data/corners.npy")

Cx , Cy = 3584/2, 2016/2
cali  = Tsai(Cx, Cy, delta_x=1.69, delta_y=1.69)
cali.setData(corners)
print("f: ", cali.f)
print("Tz: ", cali.Tz)
# cali.cam_To_World()

pair = []
for i in range(len(corners)):

    xct, yct = cali.world_To_Cam(cali.cord_World[i])
    print(i)
    print(f"xct: {xct}, yct: {yct}, xc: {corners[i][-2]}, yc: {corners[i][-1]}")
    pair.append([corners[i][-2:], [xct, yct]])
print(pair[:10])
image_Error = Error()
image_Error.addData(np.array(pair))
image_Error.visual_Error_In_Imamge(path_Image="../data/test_img1.JPG")
# for i in range(10):
#     print(f"World Cord: {cali.cord_World[i]}, cam cord: {cali.cord_Cam[i]}")

cali.cam_To_World()
