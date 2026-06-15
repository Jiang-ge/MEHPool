import math
import MyFileOperator
import numpy as np
from sklearn.neighbors import NearestNeighbors
from datetime import datetime
import Utils_homogeneous
from Utils_tradition import write_x, adjacencyMatrix

def Step1_Neighbor_maxEnt_train():
    neighborNum = 10
    path = '../0Data/TUDataset/'
    data = MyFileOperator.read_file_8(path + 'Data_train.txt')
    data_str = 'train_'
    writefilePosition = open(path + data_str + 'Neighbors_10.txt', "a")
    writefilePosition.seek(0)
    writefilePosition.truncate()

    nbrs = NearestNeighbors(n_neighbors=neighborNum, algorithm='kd_tree').fit(data[:, 1:4])
    distances, indices = nbrs.kneighbors(data[:, 1:4])
    for n in range(len(data)):
        print('-----------------------------------train: ' + str(n) + '------------------------------------------')
        neighbor = data[indices[n, :], 0]
        for k in range(len(neighbor)):
            writefilePosition.writelines([str(data[n, 0]), ', ', str(neighbor[k]), '\n'])
    writefilePosition.close()

    #
    # writefilePosition = open(path + data_str + 'y.txt', "a")
    # writefilePosition.seek(0)
    # writefilePosition.truncate()
    # for n in range(len(data)):
    #     writefilePosition.writelines([str(data[n, 7]), '\n'])
    # writefilePosition.close()





# Step1_Neighbor_maxEnt_train()











