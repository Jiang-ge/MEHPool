import math
import MyFileOperator
import numpy as np
from sklearn.neighbors import NearestNeighbors
from datetime import datetime
from functools import reduce
from scipy.spatial.distance import cdist
import MyFileOperator
import matplotlib.pyplot as plt
import random

def read_file_3(path):
    readfile = open(path, "r")
    readAllLine = readfile.readlines()
    lineNum = len(readAllLine)
    i = 0
    returnData = np.empty([lineNum, 3], dtype=float)
    for readline in readAllLine:
        returnData[i, 0] = float(readline.split(',')[0])
        returnData[i, 1] = float(readline.split(',')[1])
        returnData[i, 2] = float(readline.split(',')[2])
        i = i + 1
    readfile.close()
    return returnData

import matplotlib.font_manager as font_manager
# path = '../0Data/Aluto/0Raw/'
# # path_r1 = path+'test.txt'
# path_r1 = 'level.txt'
#
# # plot global histogram
# returnData = read_file_3(path_r1)
# list_a = returnData[:, 1].tolist()
# list_b = returnData[:, 2].tolist()
#
# x = plt.figure()
# font = font_manager.FontProperties(family='Arial',  # 'Times new roman',
#                                    weight='bold', size=18)
# a = x.add_subplot(111)
# a.bar(range(len(list_a)), list_a, color='#00528a')
# a.legend(['Number of points'], bbox_to_anchor=(-0.108, 0.9, 1., .102), prop=font)
# a.set_ylim([0, 5000])
# # a.set_xlabel('The elevation of points', fontsize=10)
# # a.set_ylabel('The number of points', fontsize=10)
#
# b = plt.twinx()
# b.plot(range(len(list_b)), list_b, color='#D95E03', linewidth=3)
# b.legend(['Summation of entropy'], bbox_to_anchor=(0, 0.8, 1., .102), prop=font)
# b.set_ylim([0, 2.8])
# # plt.xlabel('Elevation difference')
# # b.set_ylabel('The summation of entropy', fontsize=10)
# plt.show()
#
# a = 1

def optimalNeighbor_ch123(lastOptimalNeighbor, pos, centerPoint):
    # cut = int(len(lastOptimalNeighbor)/100)
    cut = 100
    infor_diff = abs(lastOptimalNeighbor[:, pos] - centerPoint_e)
    infor_max = max(infor_diff)
    infor_min = min(infor_diff)
    div = (infor_max - infor_min) / cut
    if div == 0:   # infor_max=infor_min
        return lastOptimalNeighbor
    else:
        level = np.empty(shape=(cut, 3), dtype=float)
        for i in range(len(level)):
            level[i, 0] = i
            level[i, 1] = 0
            level[i, 2] = 0

        for j in range(len(infor_diff)):
            groupNum = int(infor_diff[j] / div)
            if groupNum > (cut - 1):
                level[(cut - 1), 1] = level[(cut - 1), 1] + 1
            else:
                level[groupNum, 1] = level[groupNum, 1] + 1

        for t in range(len(level)):
            entropy_left = 0
            entropy_right = 0
            if t > 0:
                sum_left = np.sum(level[0:t, 1])
                sum_right = np.sum(level[t:, 1])
                for t_left in range(t):
                    if level[t_left, 1] != 0:
                        p_left = level[t_left, 1] / sum_left
                        entropy_left = entropy_left - p_left * math.log(p_left)
                for t_right in range(cut - t):
                    t_right = t_right + t
                    if level[t_right, 1] != 0:
                        p_right = level[t_right, 1] / sum_right
                        entropy_right = entropy_right - p_right * math.log(p_right)
                entropy_sum = entropy_left + entropy_right
                level[t-1, 2] = entropy_sum
        return level


def readData_7(path):
    readfile = open(path, "r")
    readAllLine = readfile.readlines()
    lineNum = len(readAllLine)
    i = 0
    returnData = np.empty([lineNum, 7], dtype=float)
    for readline in readAllLine:
        returnData[i, 0] = float(readline.split(',')[0])
        returnData[i, 1] = float(readline.split(',')[1])
        returnData[i, 2] = float(readline.split(',')[2])
        returnData[i, 3] = float(readline.split(',')[3])
        returnData[i, 4] = float(readline.split(',')[4])
        returnData[i, 5] = float(readline.split(',')[5])
        returnData[i, 6] = float(readline.split(',')[6])
        if returnData[i, 6] == 1:
            returnData[i, 2] = random.uniform(0, 0.4)
        i = i + 1
    readfile.close()
    return returnData

def write(path, level):
    writefilePosition = open(path, "a")
    writefilePosition.seek(0)
    writefilePosition.truncate()
    for i in range(len(level)):
        writefilePosition.writelines(
            [str(level[i, 0]), ', ', str(level[i, 1]), ', ', str(level[i, 2]), '\n'])
    writefilePosition.close()



# path = 'Data_train_cut.txt'
# data = readData_7(path)
# centerPoint_e = 0
# level = optimalNeighbor_ch123(data, 2, centerPoint_e)  # e
# write('level.txt', level)


# path_r1 = 'level.txt'
# font = font_manager.FontProperties(family='Arial',  # 'Times new roman',
#                                    weight='bold', size=18)
#
# returnData = read_file_3(path_r1)
# list_a = returnData[:7, 1].tolist()
# list_b = returnData[7:40, 1].tolist()
# list_c = returnData[40:, 1].tolist()
#
# x = plt.figure()
# a = x.add_subplot(111)
# a.bar(range(len(list_a)), list_a, color='#ae926d', label='Road points')
# a.bar(range(len(list_a), len(list_a)+len(list_b)), list_b, color='#80c366',  label='Tree points')
# a.bar(range(len(list_a)+len(list_b), len(list_a)+len(list_b)+len(list_c)),  list_c, color='#00528a',  label='House points')
# a.legend(['Road points', 'Tree points', 'House points'], bbox_to_anchor=(0.5, 1), loc='best', prop=font)
# plt.show()


path_r1 = 'level.txt'
font = font_manager.FontProperties(family='Arial',  # 'Times new roman',
                                   weight='bold', size=18)

returnData = read_file_3(path_r1)
list_a = returnData[:7, 1].tolist()
list_b = returnData[7:36, 1].tolist()
list_c = returnData[36:, 1].tolist()

x = plt.figure()
a = x.add_subplot(111)
a.bar(range(len(list_a)), list_a, color='#ae926d', label='Road points')
a.bar(range(len(list_a), len(list_a)+len(list_b)), list_b, color='#80c366',  label='Tree points')
a.bar(range(len(list_a)+len(list_b), len(list_a)+len(list_b)+len(list_c)),  list_c, color='#00528a',  label='House points')
# a.legend(['Road points', 'Tree/House points'], bbox_to_anchor=(0.32, 1), loc='best', prop=font)
a.legend(['Road points', 'Tree points', 'House points'], bbox_to_anchor=(0.44, 1), loc='best', prop=font)
plt.show()

# calculate the entropy of two thresholds
entropy_left = 0
entropy_middle = 0
entropy_right = 0
sum_left = np.sum(level[0:7, 1])
sum_middle = np.sum(level[7:40, 1])
sum_right = np.sum(level[40:, 1])
for t_left in range(7):
    if level[t_left, 1] != 0:
        p_left = level[t_left, 1] / sum_left
        entropy_left = entropy_left - p_left * math.log(p_left)
for t_middle in range(33):
    t_middle = t_middle + 7
    if level[t_middle, 1] != 0:
        p_middle = level[t_middle, 1] / sum_middle
        entropy_middle = entropy_middle - p_middle * math.log(p_middle)
for t_right in range(60):
    t_right = t_right + 40
    if level[t_right, 1] != 0:
        p_right = level[t_right, 1] / sum_right
        entropy_right = entropy_right - p_right * math.log(p_right)
entropy_sum = entropy_left + entropy_middle + entropy_right






