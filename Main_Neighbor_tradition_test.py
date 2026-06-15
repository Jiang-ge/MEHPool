import math
import MyFileOperator
import numpy as np
from sklearn.neighbors import NearestNeighbors
from datetime import datetime
import Utils_homogeneous
from Utils_tradition import write_x, adjacencyMatrix

def Step1_Neighbor_maxEnt_test():
    neighborNum = 100
    path = '../0Data/'
    data = MyFileOperator.read_file_8(path + 'Data_test.txt')
    data_str = 'test_'
    writefilePosition = open(path + data_str + 'Neighbors_100.txt', "a")
    writefilePosition.seek(0)
    writefilePosition.truncate()

    nbrs = NearestNeighbors(n_neighbors=neighborNum, algorithm='kd_tree').fit(data[:, 1:4])
    distances, indices = nbrs.kneighbors(data[:, 1:4])
    for n in range(len(data)):
        print('-----------------------------------test: ' + str(n) + '------------------------------------------')
        neighbor = data[indices[n, :], 0]
        for k in range(len(neighbor)):
            writefilePosition.writelines([str(data[n, 0]), ', ', str(neighbor[k]), '\n'])
    writefilePosition.close()

















