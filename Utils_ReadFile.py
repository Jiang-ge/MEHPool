import MyFileOperator
import numpy as np
import torch

def readFile(data_x, data_edge_index, data_y):
    # read x
    x_train = MyFileOperator.read_file_7(data_x)
    x_id = -1
    x_list = []
    for i in range(len(x_train)):
        if x_id != x_train[i, 0]:
            x_id = x_train[i, 0]
            print('read x:' + str(x_id))
            x = torch.tensor((x_train[np.where(x_train[:, 0] == x_id)])[:, 1:7], dtype=torch.float32)
            x_list.append(x)

    # read edge_index
    edge_train = MyFileOperator.read_file_3(data_edge_index)
    edge_id = -1
    edge_index_list = []
    for i in range(len(edge_train)):
        if edge_id != edge_train[i, 0]:
            edge_id = edge_train[i, 0]
            print('read edge:' + str(edge_id))
            edge_index = torch.tensor((edge_train[np.where(edge_train[:, 0] == edge_id)])[:, 1:3].T, dtype=torch.int64)
            edge_index_list.append(edge_index)

    # read y
    print('y')
    y = MyFileOperator.read_file_2(data_y)
    y = torch.tensor(y, dtype=torch.int64)

    return x_list, edge_index_list, y




