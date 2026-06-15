import math
import MyFileOperator
import numpy as np
from sklearn.neighbors import NearestNeighbors
from datetime import datetime
import Utils_homogeneous
from Utils_tradition import write_x, adjacencyMatrix

def Step1_OptimalNeighbor_maxEnt_train():
    neighborNum = 6000
    re_neighborNum_thr = 10
    re_neighborNum = 15
    path = '../0Data/'
    data = MyFileOperator.read_file_8(path + 'Data_train.txt')
    data_str = 'train'
    writefilePosition_e_x = open(path + 'OptimalNeighbor_e/' + data_str + '_e_x.txt', "a")
    writefilePosition_e_x.seek(0)
    writefilePosition_e_x.truncate()
    writefilePosition_e_edge = open(path + 'OptimalNeighbor_e/' + data_str + '_e_edge.txt', "a")
    writefilePosition_e_edge.seek(0)
    writefilePosition_e_edge.truncate()
    writefilePosition_ch1_x = open(path + 'OptimalNeighbor_ch1/' + data_str + '_ch1_x.txt', "a")
    writefilePosition_ch1_x.seek(0)
    writefilePosition_ch1_x.truncate()
    writefilePosition_ch1_edge = open(path + 'OptimalNeighbor_ch1/' +data_str + '_ch1_edge.txt', "a")
    writefilePosition_ch1_edge.seek(0)
    writefilePosition_ch1_edge.truncate()
    writefilePosition_ch2_x = open(path + 'OptimalNeighbor_ch2/' +data_str + '_ch2_x.txt', "a")
    writefilePosition_ch2_x.seek(0)
    writefilePosition_ch2_x.truncate()
    writefilePosition_ch2_edge = open(path + 'OptimalNeighbor_ch2/' +data_str + '_ch2_edge.txt', "a")
    writefilePosition_ch2_edge.seek(0)
    writefilePosition_ch2_edge.truncate()
    writefilePosition_ch3_x = open(path + 'OptimalNeighbor_ch3/' +data_str + '_ch3_x.txt', "a")
    writefilePosition_ch3_x.seek(0)
    writefilePosition_ch3_x.truncate()
    writefilePosition_ch3_edge = open(path + 'OptimalNeighbor_ch3/' +data_str + '_ch3_edge.txt', "a")
    writefilePosition_ch3_edge.seek(0)
    writefilePosition_ch3_edge.truncate()
    writefilePosition_e213_x = open(path + 'OptimalNeighbor_e213/' + data_str + '_e213_x.txt', "a")
    writefilePosition_e213_x.seek(0)
    writefilePosition_e213_x.truncate()
    writefilePosition_e213_edge = open(path + 'OptimalNeighbor_e213/' + data_str + '_e213_edge.txt', "a")
    writefilePosition_e213_edge.seek(0)
    writefilePosition_e213_edge.truncate()
    writefilePosition_y = open(path + data_str + '_y.txt', "a")
    writefilePosition_y.seek(0)
    writefilePosition_y.truncate()

    nbrs = NearestNeighbors(n_neighbors=neighborNum, algorithm='kd_tree').fit(data[:, 1:4])
    distances, indices = nbrs.kneighbors(data[:400000, 1:4])
    for n in range(len(data)):
        centerPoint = np.array([data[n, :]])
        neighbor = data[indices[n, :]]
        # for elevation
        optimalNeighbor_e_refine = Utils_homogeneous.homogeneousPointsSearch(neighbor, 3, centerPoint)
        write_x(writefilePosition_e_x, n, optimalNeighbor_e_refine)
        adjacencyMatrix(writefilePosition_e_edge, n, optimalNeighbor_e_refine)
        # for channel 2
        optimalNeighbor_ch2_refine = Utils_homogeneous.homogeneousPointsSearch(neighbor, 4, centerPoint)
        write_x(writefilePosition_ch2_x, n, optimalNeighbor_ch2_refine)
        adjacencyMatrix(writefilePosition_ch2_edge, n, optimalNeighbor_ch2_refine)
        # for channel 1
        optimalNeighbor_ch1_refine = Utils_homogeneous.homogeneousPointsSearch(neighbor, 5, centerPoint)
        write_x(writefilePosition_ch1_x, n, optimalNeighbor_ch1_refine)
        adjacencyMatrix(writefilePosition_ch1_edge, n, optimalNeighbor_ch1_refine)
        # for channel 3
        optimalNeighbor_ch3_refine = Utils_homogeneous.homogeneousPointsSearch(neighbor, 6, centerPoint)
        write_x(writefilePosition_ch3_x, n, optimalNeighbor_ch3_refine)
        adjacencyMatrix(writefilePosition_ch3_edge, n, optimalNeighbor_ch3_refine)
        # for elevation and channel 123
        e213 = np.array(list(set(optimalNeighbor_e_refine[:, 0]).intersection(optimalNeighbor_ch2_refine[:, 0], optimalNeighbor_ch1_refine[:, 0], optimalNeighbor_ch3_refine[:, 0])), dtype=int)
        if len(e213) >= re_neighborNum_thr:
            optimalNeighbor_e213_refine = data[e213, :]
        else:
            nbrs_small = NearestNeighbors(n_neighbors=re_neighborNum, algorithm='kd_tree').fit(neighbor[:, 1:4])
            dis, ind = nbrs_small.kneighbors(np.array([centerPoint[0, 1:4]]))
            optimalNeighbor_e213_refine = neighbor[ind[0, :]]
        write_x(writefilePosition_e213_x, n, optimalNeighbor_e213_refine)
        adjacencyMatrix(writefilePosition_e213_edge, n, optimalNeighbor_e213_refine)
        # for y
        writefilePosition_y.writelines([str(n), ', ', str(data[n, 7]), '\n'])
        print('-----------------------------------train: ' + str(n) + '------------------------------------------')
    writefilePosition_e_x.close()
    writefilePosition_e_edge.close()
    writefilePosition_ch2_x.close()
    writefilePosition_ch2_edge.close()
    writefilePosition_ch1_x.close()
    writefilePosition_ch1_edge.close()
    writefilePosition_ch3_x.close()
    writefilePosition_ch3_edge.close()
    writefilePosition_e213_x.close()
    writefilePosition_e213_edge.close()
    writefilePosition_y.close()
a = 1
















