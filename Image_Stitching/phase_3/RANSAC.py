
import numpy as np
import random

def combine(l, n):
    """
    In a set of points l, take the non-repeating n points by the number of n
    :param l:
    :param n:
    :return:
    """
    answers = []
    one = [0] * n

    def next_c(li=0, ni=0):
        if ni == n:
            copy_one = one[:]
            answers.append(copy_one)
            return
        for lj in range(li, len(l)):
            one[ni] = l[lj]
            next_c(lj + 1, ni + 1)

    next_c()
    return answers


def pointsAreCollinear(p1, p2, p3):
    """
    Used to calculate whether the 3 points are co-linear
    :param p1:
    :param p2:
    :param p3:
    :return:
    """
    areaOfTriangle = 0.5 * (p1[0] * (p2[1] - p3[1]) +
                            p2[0] * (p3[1] - p1[1]) + p3[0] * (p1[1] - p2[1]))
    return areaOfTriangle < 1e-5


def RANSAC(points1, points2, model, n=4, inlierMappingThreshold=2, numberOfRandomDraws=1001):
    """
    find the transformation with the largest number of inlier
    :param points1:
    :param points2:
    :param n: seed group of matches
    :param inlierMappingThreshold:
    :param numberOfRandomDraws:
    :return: the transformation with the largest number of inlier
    """

    best_inliers = []
    max_inlier_nums = 0
    # Get all matches and save them to candidates
    candidates = []
    best_transformation = []
    for pointA, pointB in zip(points1, points2):
        candidates.append([pointA, pointB])

    for index in range(numberOfRandomDraws):
        flag = 1
        # Randomly select n non-repeating points
        selected_points = random.sample(candidates, n)

        # Take out the left point of the 4 non-repeating points
        temp_list = []
        for point in selected_points:
            temp_list.append(point[0])

        # Take all 3 sets of 4 non-repeating points and use them in the following calculation of non-coincidence
        for i in combine(temp_list, 3):
            # Check that any 3 points are not co-located
            if pointsAreCollinear(i[0], i[1], i[2]):
                flag = 0
                break

        if flag == 0:
            continue

        # Compute the transformation based on the 4 points randomly taken out
        transformation = model.calculate(selected_points)
        inlier_nums = 0
        inliers = []
        # For the current transformation, how many inlier of all matching points
        for candidate in candidates:
            left_point = candidate[0]
            right_point = candidate[1]

            tfed_right_point = model.transform(
                point=left_point, transform=transformation)

            if abs(int(tfed_right_point[0]) - right_point[0]) < inlierMappingThreshold and \
                    abs(int(tfed_right_point[1]) - right_point[1]) < inlierMappingThreshold:
                inlier_nums = inlier_nums + 1
                inliers.append((left_point, right_point))

        if inlier_nums > n and inlier_nums > max_inlier_nums:
            best_inliers = inliers
            best_transformation = transformation
            max_inlier_nums = inlier_nums
    best_transformation = model.calculate(best_inliers)
    # global best_transformation
    # for value in best_inliers.values():
    #     best_transformation = value[1]
    # # print('best transformation:\n{}\n'.format(best_transformation))
    return best_inliers, best_transformation
