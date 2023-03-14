import cv2
import numpy as np


def costFunctions(func, left, right, height, width, window_size, offset):
    if func == 'SAD':
        pass
    elif func == 'SSD':
        ssd_total = 0
        for x in range(-(window_size // 2), (window_size // 2)):
            for y in range(-(window_size // 2), (window_size // 2)):
                ssd = int(left[height + x, width + y] - int(right[height + x, width + y - offset]))
                ssd_total += ssd * ssd
        return ssd_total
    elif func == 'NCC':
        ncc_total = 0
        for x in range(-(window_size // 2), (window_size // 2)):
            for y in range(-(window_size // 2), (window_size // 2)):
                ncc_total += int(left[height + x, width + y] * int(right[height + x, width + y - offset]))
        ncc_mag = 0
        for x in range(-(window_size // 2), (window_size // 2)):
            for y in range(-(window_size // 2), (window_size // 2)):
                ncc_mag += (int(int(left[height + x, width + y] ** 2)) + (
                    int(right[height + x, width + y - offset])) ** 2)
        ncc_mag += 10 ** -8
        return np.round(ncc_total / ncc_mag, 2)


def getDepthMap(left, right, window_size, max_offset, func):
    global best_score_temp, best_offset
    depth = np.zeros_like(right)
    rows, cols = depth.shape
    offset_factor = 255 / max_offset
    for row in range((window_size // 2), rows - (window_size // 2)):
        for col in range((window_size // 2), cols - (window_size // 2)):
            best_score = 65536
            for offset in range(max_offset):
                if func == 'SSD':
                    best_score_temp = costFunctions('SSD', left, right, row, col, window_size, offset)
                elif func == 'NCC':
                    best_score_temp = costFunctions('NCC', left, right, row, col, window_size, offset)
                elif func == 'SAD':
                    pass

                if best_score_temp <= best_score:
                    best_score = best_score_temp
                    best_offset = offset
            depth[row, col] = best_offset * offset_factor
    return depth


def getError(depth, gt):
    return np.sum(np.abs(depth - gt)) / (depth.shape[0] * depth.shape[1])



def stereoMatching(left_file, right_file, gt_file):
    left = cv2.imread(left_file, cv2.IMREAD_GRAYSCALE)
    right = cv2.imread(right_file, cv2.IMREAD_GRAYSCALE)
    if gt_file:
        ground = cv2.imread(gt_file, cv2.IMREAD_GRAYSCALE)

    print("SSD")
    depth1 = getDepthMap(left, right, 3, 30, "SSD")
    cv2.imwrite("output_ssd.png", depth1)
    if gt_file:
        error = getError(depth1, ground)
        print("Stereo-matching error: ", error)

    print("NCC")
    depth2 = getDepthMap(left, right, 3, 30, "NCC")
    cv2.imwrite("output_ncc.png", depth2)
    
    if gt_file:
        error = getError(depth2, ground)
        print("Stereo-matching error: ", error)