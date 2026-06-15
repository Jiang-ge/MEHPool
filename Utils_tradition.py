import MyFileOperator
import numpy as np
from sklearn.neighbors import NearestNeighbors
from scipy.spatial import cKDTree

def write_x(writefilePosition_x, n, optimalNeighbor_e_refine):
    for i in range(len(optimalNeighbor_e_refine)):
        writefilePosition_x.writelines([str(n), ', ', str(optimalNeighbor_e_refine[i, 0]), '\n'])





def adjacencyMatrix(writefilePosition_edge, n, selectNeighbor):
    # calculate the mean point spacing
    data = selectNeighbor
    try:
        nbrs = NearestNeighbors(n_neighbors=2, algorithm='kd_tree').fit(data[:, 1:4])
        distances, indices = nbrs.kneighbors(data[:, 1:4])
    except:
        a = 1
    mps = np.mean(distances[:, 1])
    # search nearest neighbor points within 1 mps
    tree = cKDTree(data[:, 1:4])
    indices = tree.query_ball_point(data[:, 1:4], mps)
    adjacencyMatrixList = []
    for i in range(len(data)):
        for j in range(len(indices[i])):
            if len(indices[i]) != 1:
                if i != indices[i][j]:
                    adjacencyMatrixList.append([i, indices[i][j]])
            else:
                # have no neighbor points within 1 mps, then search one nearest neighbor points by knn
                nbrs = NearestNeighbors(n_neighbors=2, algorithm='kd_tree').fit(data[:, 1:4])
                distances, indice = nbrs.kneighbors(np.array([data[i, 1:4]]))
                adjacencyMatrixList.append([i, indice[0, 1]])
    edge_index = np.array(adjacencyMatrixList)

    for i_edge in range(len(edge_index)):
        writefilePosition_edge.writelines(
            [str(n), ', ', str(edge_index[i_edge, 0]), ', ', str(edge_index[i_edge, 1]), '\n'])
    return adjacencyMatrix