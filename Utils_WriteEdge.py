import MyFileOperator
import numpy as np
import torch
from sklearn.neighbors import NearestNeighbors
from scipy.spatial import cKDTree
from torch_geometric.utils import remove_self_loops

def adjacencyMatrix(neighbor_x):
    mps = 0.03
    tree = cKDTree(neighbor_x[:, 1:4])
    indices = tree.query_ball_point(neighbor_x[:, 1:4], mps)
    adjacencyMatrixList = []
    for i in range(len(neighbor_x)):
        if len(indices[i]) != 1:
            for j in range(len(indices[i])):
                if i != indices[i][j]:
                    adjacencyMatrixList.append([neighbor_x[i, 0], neighbor_x[indices[i][j], 0]])
        else:
            # have no neighbor points within 1 mps, then search one nearest neighbor points by knn
            nbrs = NearestNeighbors(n_neighbors=2, algorithm='kd_tree').fit(neighbor_x[:, 1:4])
            distance, indice = nbrs.kneighbors(np.array([neighbor_x[i, 1:4]]))
            adjacencyMatrixList.append([neighbor_x[i, 0], neighbor_x[indice[0, 1], 0]])
    adjacencyMatrix = np.array(adjacencyMatrixList)
    return adjacencyMatrix

def writeEdge(data, neighbors, n):
    neighbors_id = neighbors[np.where(neighbors[:, 0] == data[n, 0])]
    neighbor_x = data[neighbors_id[:, 1], :]
    neighbor_x[:, 0] = np.array(list(range(len(neighbor_x))))
    edge_index = adjacencyMatrix(neighbor_x)
    return edge_index




# print('-----------------------------------------------------read train set------------------------------------------------------')
# path_r1 = '../0Data/TUDataset/train/raw/'
# train_data = MyFileOperator.read_file_7(path_r1+'train_raw.txt')
# train_neighbors = MyFileOperator.read_file_2(path_r1+'train_node_labels.txt')
# writefilePosition = open(path_r1 +'train_A.txt', "a")
# writefilePosition.seek(0)
# writefilePosition.truncate()
# for n in range(len(train_data)):
#     print('train_edge: '+str(n))
#     edge_index = writeEdge(train_data[:, :4], train_neighbors, n)
#     for k in range(len(edge_index)):
#         writefilePosition.writelines([str(int(train_data[n, 0])), ', ', str(int(edge_index[k, 0])), ', ', str(int(edge_index[k, 1])), '\n'])
# writefilePosition.close()


print('-----------------------------------------------------read test set------------------------------------------------------')
path_r2 = '../0Data/TUDataset/test/raw/'
test_data = MyFileOperator.read_file_7(path_r2+'test_raw.txt')
test_neighbors = MyFileOperator.read_file_2(path_r2+'test_node_labels.txt')
writefilePosition = open(path_r2 +'test_A.txt', "a")
writefilePosition.seek(0)
writefilePosition.truncate()
for n in range(len(test_data)):
    print('test_edge: ' + str(n))
    edge_index = writeEdge(test_data[:, :4], test_neighbors, n)
    for k in range(len(edge_index)):
        writefilePosition.writelines([str(int(test_data[n, 0])), ', ', str(int(edge_index[k, 0])), ', ', str(int(edge_index[k, 1])), '\n'])
writefilePosition.close()