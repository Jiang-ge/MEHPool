import MyFileOperator
import numpy as np
from sklearn.neighbors import NearestNeighbors
from scipy.spatial import cKDTree
"""
Author: Benny
Date: Nov 2019
"""
import argparse
import os
import torch
import datetime
import logging
from pathlib import Path
import sys
import importlib
import numpy as np
import Utils_MaxEnt

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ROOT_DIR = BASE_DIR
sys.path.append(os.path.join(ROOT_DIR, 'models'))

def adjacencyMatrix(data):
    # calculate the mean point spacing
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
                    adjacencyMatrixList.append([data[i, 0], data[indices[i][j], 0]])
            else:
                # have no neighbor points within 1 mps, then search one nearest neighbor points by knn
                nbrs = NearestNeighbors(n_neighbors=2, algorithm='kd_tree').fit(data[:, 1:4])
                distance, indice = nbrs.kneighbors(np.array([data[i, 1:4]]))
                adjacencyMatrixList.append([data[i, 0], data[indice[0, 1], 0]])
    adjacencyMatrix = np.array(adjacencyMatrixList)
    return adjacencyMatrix



def inplace_relu(m):
    classname = m.__class__.__name__
    if classname.find('ReLU') != -1:
        m.inplace=True

def parse_args():
    parser = argparse.ArgumentParser('Model')
    parser.add_argument('--model', type=str, default='Utils_MaxEnt', help='model name [default: pointnet_sem_seg]')
    parser.add_argument('--batch_size', type=int, default=100, help='Batch Size during training [default: 16]')
    parser.add_argument('--epoch', default=20, type=int, help='Epoch to run [default: 32]')
    parser.add_argument('--learning_rate', default=0.001, type=float, help='Initial learning rate [default: 0.001]')
    parser.add_argument('--gpu', type=str, default='0', help='GPU to use [default: GPU 0]')
    parser.add_argument('--optimizer', type=str, default='Adam', help='Adam or SGD [default: Adam]')
    parser.add_argument('--log_dir', type=str, default=None, help='Log path [default: None]')
    parser.add_argument('--decay_rate', type=float, default=1e-4, help='weight decay [default: 1e-4]')
    parser.add_argument('--npoint', type=int, default=1024, help='Point Number [default: 4096]')
    parser.add_argument('--step_size', type=int, default=10, help='Decay step for lr decay [default: every 10 epochs]')
    parser.add_argument('--lr_decay', type=float, default=0.7, help='Decay rate for lr decay [default: 0.7]')
    parser.add_argument('--test_area', type=int, default=5, help='Which area to use for test, option: 1-6 [default: 5]')

    return parser.parse_args()




def main(args, data, num_class, num_channel, path):
    def log_string(str):
        logger.info(str)
        print(str)

    '''HYPER PARAMETER'''
    # os.environ["CUDA_VISIBLE_DEVICES"] = args.gpu
    if torch.cuda.is_available():
        device = "cuda:0"
        print('using GPU')
    else:
        device = "cpu"
        print('using CPU')
    device = torch.device(device)

    '''CREATE DIR'''
    timestr = str(datetime.datetime.now().strftime('%Y-%m-%d_%H-%M'))
    experiment_dir = Path('./log/')
    experiment_dir.mkdir(exist_ok=True)
    experiment_dir = experiment_dir.joinpath('sem_seg')
    experiment_dir.mkdir(exist_ok=True)
    if args.log_dir is None:
        experiment_dir = experiment_dir.joinpath(timestr)
    else:
        experiment_dir = experiment_dir.joinpath(args.log_dir)
    experiment_dir.mkdir(exist_ok=True)
    checkpoints_dir = experiment_dir.joinpath('checkpoints/')
    checkpoints_dir.mkdir(exist_ok=True)
    log_dir = experiment_dir.joinpath('logs/')
    log_dir.mkdir(exist_ok=True)

    '''LOG'''
    args = parse_args()
    logger = logging.getLogger("Model")
    logger.setLevel(logging.INFO)
    formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    file_handler = logging.FileHandler('%s/%s.txt' % (log_dir, args.model))
    file_handler.setLevel(logging.INFO)
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    log_string('PARAMETER ...')
    log_string(args)


    # '''MODEL LOADING'''
    MODEL = importlib.import_module(args.model)

    NUM_class = num_class  # for Tobermory dataset
    NUM_channel = num_channel  # elevation, intensity
    classifier = MODEL.get_model(NUM_class, NUM_channel).to(device)
    criterion = MODEL.get_loss().to(device)
    classifier.apply(inplace_relu)

    data_str = 'val'
    writefilePosition_x = open(path+data_str+'_x.txt', "a")
    writefilePosition_x.seek(0)
    writefilePosition_x.truncate()
    writefilePosition_edge = open(path+data_str+'_edge.txt', "a")
    writefilePosition_edge.seek(0)
    writefilePosition_edge.truncate()
    writefilePosition_y = open(path+data_str+'_y.txt', "a")
    writefilePosition_y.seek(0)
    writefilePosition_y.truncate()
    cut = 2
    seg = int(len(data) / cut)
    nbrs = NearestNeighbors(n_neighbors=6000, algorithm='kd_tree').fit(data[:, 1:4])
    for seg_i in range(cut):
        data_cut = data[seg_i*seg : (seg_i+1)*seg, :]
        distances, indices = nbrs.kneighbors(data_cut[:, 1:4])

        for n in range(len(data_cut)):
            # if n == 1339 or n == 1338:
            print("----------------The ID of points: "+str(n + seg_i*seg)+"-------------------")
            # a = indices[n, :]
            neighbor = data[indices[n, :]]
            diff = np.hstack((np.array([neighbor[:, 0]]).T, abs(neighbor[:, 3:7] - data_cut[n, 3:7])))
            level = Utils_MaxEnt.devide_to_level(diff)
            if level == 'error':
                selectNeighbor = neighbor
            else:
                level = torch.tensor(level).to(device)
                diff_tensor = torch.tensor(diff[:, 1:]).to(device)

                if args.optimizer == 'Adam':
                    optimizer = torch.optim.Adam(
                        classifier.parameters(),
                        lr=args.learning_rate,
                        betas=(0.9, 0.999),
                        eps=1e-08,
                        weight_decay=args.decay_rate
                    )
                else:
                    optimizer = torch.optim.SGD(classifier.parameters(), lr=args.learning_rate, momentum=0.9)

                def bn_momentum_adjust(m, momentum):
                    if isinstance(m, torch.nn.BatchNorm2d) or isinstance(m, torch.nn.BatchNorm1d):
                        m.momentum = momentum


                LEARNING_RATE_CLIP = 1e-5
                MOMENTUM_ORIGINAL = 0.1
                MOMENTUM_DECCAY = 0.5
                MOMENTUM_DECCAY_STEP = args.step_size

                global_epoch = 0
                start_epoch = 0
                loss_sum = 0
                t = 0
                classifier = classifier.train()
                for epoch in range(start_epoch, args.epoch):
                    '''Train on chopped scenes'''
                    # log_string('**** Epoch %d (%d/%s) ****' % (global_epoch + 1, epoch + 1, args.epoch))
                    lr = max(args.learning_rate * (args.lr_decay ** (epoch // args.step_size)), LEARNING_RATE_CLIP)
                    # log_string('Learning rate:%f' % lr)
                    for param_group in optimizer.param_groups:
                        param_group['lr'] = lr
                    momentum = MOMENTUM_ORIGINAL * (MOMENTUM_DECCAY ** (epoch // MOMENTUM_DECCAY_STEP))
                    if momentum < 0.01:
                        momentum = 0.01
                    # print('BN momentum updated to: %f' % momentum)
                    classifier = classifier.apply(lambda x: bn_momentum_adjust(x, momentum))

                    optimizer.zero_grad()
                    points = diff_tensor.float()
                    points = points.unsqueeze(1)
                    points = points.transpose(2, 1)
                    threshold_pred = classifier(points)
                    loss, threshold_pred = criterion(threshold_pred, level)
                    loss = torch.tensor(loss, requires_grad=True)
                    loss.backward()
                    optimizer.step()
                    # log_string('Training loss: %f' % (loss))
                    loss_sum += loss
                    global_epoch += 1

                log_string('Training mean loss: %f' % (loss_sum / global_epoch))
                selectNeighbor = neighbor[np.where((diff[:, 1] < max(diff[:, 1]) * threshold_pred[0, 0].item()) & (diff[:, 2] < max(diff[:, 2]) * threshold_pred[0, 0].item())
                                                   & (diff[:, 3] < max(diff[:, 3]) * threshold_pred[0, 0].item()) & (diff[:, 4] < max(diff[:, 4]) * threshold_pred[0, 0].item()))]
                while len(selectNeighbor) < 10: # if the number of the selected neighbor points = 1, then re-train this center point
                    # selectNeighbor = Utils_AdjacencyMatrix.re_train(args, classifier, criterion, diff_tensor, level, neighbor, diff)
                    if t == threshold_pred.shape[1]-1:
                        if len(selectNeighbor) == 1:
                            selectNeighbor = neighbor
                        break
                    selectNeighbor = neighbor[np.where((diff[:, 1] < max(diff[:, 1]) * threshold_pred[0, t+1].item()) & (diff[:, 2] < max(diff[:, 2]) * threshold_pred[0, t+1].item())
                                                       & (diff[:, 3] < max(diff[:, 3]) * threshold_pred[0, t+1].item()) & (diff[:, 4] < max(diff[:, 4]) * threshold_pred[0, t+1].item()))]
                    t = t + 1

            for i_x in range(len(selectNeighbor)):
                writefilePosition_x.writelines(
                    [str(data_cut[n, 0]), ', ', str(selectNeighbor[i_x, 1]), ', ', str(selectNeighbor[i_x, 2]),
                     ', ', str(selectNeighbor[i_x, 3]), ', ', str(selectNeighbor[i_x, 4]),
                     ', ', str(selectNeighbor[i_x, 5]), ', ', str(selectNeighbor[i_x, 6]), '\n'])

            edge_index = adjacencyMatrix(selectNeighbor)
            for i_edge in range(len(edge_index)):
                writefilePosition_edge.writelines(
                    [str(data_cut[n, 0]), ', ', str(edge_index[i_edge, 0]), ', ', str(edge_index[i_edge, 1]), '\n'])

            writefilePosition_y.writelines([str(data_cut[n, 0]), ', ', str(data_cut[n, 7]), '\n'])
    writefilePosition_x.close()
    writefilePosition_edge.close()
    writefilePosition_y.close()



def optimalNeighborSelection_val():
    args = parse_args()
    NUM_class = 8
    NUM_channel = 4
    path = '../0Data/'
    data_train = MyFileOperator.read_file_8(path + 'Data_val.txt')
    main(args, data_train, NUM_class, NUM_channel, path)



optimalNeighborSelection_val()


