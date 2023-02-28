import matplotlib.pyplot as plt
import csv
import cv2
import numpy as np

def cost_Function(k1, new_coordinates):
    sum = 0
    for row in new_coordinates:
        (Xu, Yu, Xd, Yd) = row
        Xu_Telda = Xd* (1 - k1*(Xd ** 2 + Yd ** 2))
        Yu_Telda = Yd* (1 - k1*(Xd ** 2 + Yd ** 2))
        sum += np.linalg.norm([Xu- Xu_Telda, Yu - Yu_Telda])
    return np.mean(sum)
count = 0
def optimize_K1(low, high, new_coordinates, threshold):
    global count 
    count+= 1
    avg = (high + low)/2
    cost = cost_Function(avg, new_coordinates)
    if cost < threshold or count > 100:
        return avg

    cost1 = cost_Function((low + avg)/2, new_coordinates)
    cost2 = cost_Function((avg + high)/2, new_coordinates)

    if cost1 < cost2:
        return optimize_K1(low, avg, new_coordinates, threshold)
    else:
        return optimize_K1(avg, high, new_coordinates, threshold)

def get_k1(img_file, csv_file, camera):
    print(f"camera: {camera}")
    img = cv2.imread(img_file)
    image_width = img.shape[1]
    image_height = img.shape[0]

    print('image_width:{}, image_height:{}'.format(image_width, image_height))

    # img = mpimg.imread('./material/W3_L.jpg')
    # plt.imshow(img)

    csv_reader = csv.reader(open(csv_file))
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

    new_coordinates = []
    # k1s = []
    for coordinate in coordinates:
        Xu = coordinate[4]
        Yu = coordinate[5]
        Xd = coordinate[6]
        Yd = coordinate[7]

        # plt.plot(Xu, Yu, 'o', color='red')
        # plt.plot(Xd, Yd, 'o', color='green')

        #  Convert the coordinate system from the origin as the lower left corner to the image midpoint
        Xu = Xu - (image_width // 2)
        Yu = (image_height // 2) - Yu
        Xd = Xd - (image_width // 2)
        Yd = (image_height // 2) - Yd

        new_coordinates.append([Xu, Yu, Xd, Yd])

        plt.plot(Xu, Yu, 'o', color='red')
        plt.plot(Xd, Yd, 'o', color='green')
        plt.title(camera)
        plt.legend(labels=['actual', 'estimated'], loc='best')

        # deltai = ((Xd - Xu) ** 2 + (Yd - Yu) ** 2) ** 0.5
        # phi = ((Xd ** 2 + Yd ** 2) ** 2) ** 0.5
        #
        # k1 = deltai / ((phi) ** 3)
        # k1s.append(k1)

    # get the k1 low boundary
    dist = 0
    low_coord = []
    for coordinate in new_coordinates:
        x = coordinate[0]
        y = coordinate[1]
        if dist == 0:
            dist = (x ** 2 + y ** 2) ** 0.5
        else:
            if (x ** 2 + y ** 2) ** 0.5 > dist:
                dist = (x ** 2 + y ** 2) ** 0.5
                low_coord = coordinate

    Xd = low_coord[2]
    Xu = low_coord[0]
    Yd = low_coord[3]
    Yu = low_coord[1]
    deltai = ((Xd - Xu) ** 2 + (Yd - Yu) ** 2) ** 0.5
    phi = ((Xd ** 2 + Yd ** 2) ** 2) ** 0.5
    low_k1 = deltai / ((phi) ** 3)
    print('low_k1: {}'.format(low_k1))

    # get the k1 high boundary
    dist = 0
    high_coord = []
    for coordinate in new_coordinates:
        x = coordinate[0]
        y = coordinate[1]
        if dist == 0:
            dist = (x ** 2 + y ** 2) ** 0.5
        else:
            if (x ** 2 + y ** 2) ** 0.5 < dist:
                dist = (x ** 2 + y ** 2) ** 0.5
                high_coord = coordinate

    Xd = high_coord[2]
    Xu = high_coord[0]
    Yd = high_coord[3]
    Yu = high_coord[1]
    deltai = ((Xd - Xu) ** 2 + (Yd - Yu) ** 2) ** 0.5
    phi = ((Xd ** 2 + Yd ** 2) ** 2) ** 0.5
    high_k1 = deltai / ((phi) ** 3)
    print('high_k1: {}'.format(high_k1))

    # The blue + indicates the closest and furthest points from the image center
    plt.plot(low_coord[0], low_coord[1], '+', color='blue')
    plt.plot(high_coord[0], high_coord[1], '+', color='blue')

    # Half splitting using κ1 low and high boundaries
    # half_k1 = (high_k1 - low_k1) / 2
    # 

    plt.show()
    global count
    count = 0
    k1 = optimize_K1(low_k1, high_k1, new_coordinates, 100)
    print('k1 optimized: {}'.format(k1))