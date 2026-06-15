import torch
import torch.nn as nn
import torch.nn.parallel
import torch.utils.data
import torch.nn.functional as F
import numpy as np
import math
import sys

class get_model(nn.Module):
    def __init__(self, num_class, channel):
        super(get_model, self).__init__()
        self.k = num_class
        self.conv1_en = torch.nn.Conv1d(channel, 64, 1)
        self.conv2_en = torch.nn.Conv1d(64, 128, 1)
        self.conv3_en = torch.nn.Conv1d(128, 1024, 1)
        self.bn1_en = nn.BatchNorm1d(64)
        self.bn2_en = nn.BatchNorm1d(128)
        self.bn3_en = nn.BatchNorm1d(1024)
        self.conv1_de = nn.Linear(1024, 512)
        self.conv2_de = nn.Linear(512, 256)
        self.conv3_de = nn.Linear(256, self.k)
        self.dropout = nn.Dropout(p=0.4)
        self.bn1_de = nn.BatchNorm1d(512)
        self.bn2_de = nn.BatchNorm1d(256)
        self.bn3_de = nn.BatchNorm1d(128)

    def forward(self, x):
        x = F.relu(self.bn1_en(self.conv1_en(x)))
        x = F.relu(self.bn2_en(self.conv2_en(x)))
        x = self.bn3_en(self.conv3_en(x))
        x = torch.max(x, 2, keepdim=True)[0]
        x = x.view(-1, 1024)
        x = F.relu(self.bn1_de(self.conv1_de(x)))
        x = F.relu(self.bn2_de(self.dropout(self.conv2_de(x))))
        x = self.conv3_de(x)
        # xx = x.detach().numpy()
        x = torch.min(x, 0, keepdim=True)[0]
        x = torch.sigmoid(x)
        return x

class get_loss(torch.nn.Module):
    def __init__(self):
        super(get_loss, self).__init__()

    def forward(self, threshold_pred, level):
        entropy_sum = 0
        cut = level.shape[0]
        threshold_pred = torch.sort(threshold_pred, dim=-1)
        threshold_pred = threshold_pred[0]
        T1 = round(threshold_pred[0, 0].item() * cut)
        T2 = round(threshold_pred[0, 1].item() * cut)
        T3 = round(threshold_pred[0, 2].item() * cut)
        T4 = round(threshold_pred[0, 3].item() * cut)
        T5 = round(threshold_pred[0, 4].item() * cut)
        T6 = round(threshold_pred[0, 5].item() * cut)
        T7 = round(threshold_pred[0, 6].item() * cut)
        for i in range(level.shape[1]-1):
            Sum1 = torch.sum(level[:T1, i+1])
            Sum2 = torch.sum(level[T1:T2, i+1])
            Sum3 = torch.sum(level[T2:T3, i+1])
            Sum4 = torch.sum(level[T3:T4, i+1])
            Sum5 = torch.sum(level[T4:T5, i+1])
            Sum6 = torch.sum(level[T5:T6, i+1])
            Sum7 = torch.sum(level[T6:T7, i+1])
            Sum8 = torch.sum(level[T7:, i + 1])
            for t1 in range(T1):
                if level[t1, i+1].item() != 0:
                    P1 = level[t1, i+1].item() / Sum1
                    entropy_sum = entropy_sum - P1 * math.log(P1)
            if T2 != T1:
                for t2 in range(T2-T1):
                    t2 = T1 + t2
                    if level[t2, i+1].item() != 0:
                        P2 = level[t2, i+1].item() / Sum2
                        entropy_sum = entropy_sum - P2 * math.log(P2)
            if T3 != T2:
                for t3 in range(T3-T2):
                    t3 = T2 + t3
                    if level[t3, i+1].item() != 0:
                        P3 = level[t3, i+1].item() / Sum3
                        entropy_sum = entropy_sum - P3 * math.log(P3)
            if T4 != T3:
                for t4 in range(T4-T3):
                    t4 = T3 + t4
                    if level[t4, i+1].item() != 0:
                        P4 = level[t4, i+1].item() / Sum4
                        entropy_sum = entropy_sum - P4 * math.log(P4)
            if T5 != T4:
                for t5 in range(T5-T4):
                    t5 = T4 + t5
                    if level[t5, i+1].item() != 0:
                        P5 = level[t5, i+1].item() / Sum5
                        entropy_sum = entropy_sum - P5 * math.log(P5)
            if T6 != T5:
                for t6 in range(T6-T5):
                    t6 = T5 + t6
                    if level[t6, i+1].item() != 0:
                        P6 = level[t6, i+1].item() / Sum6
                        entropy_sum = entropy_sum - P6 * math.log(P6)
            if T7 != T6:
                for t7 in range(T7-T6):
                    t7 = T6 + t7
                    if level[t7, i+1].item() != 0:
                        P7 = level[t7, i+1].item() / Sum7
                        entropy_sum = entropy_sum - P7 * math.log(P7)
            if T7 < cut:
                for t8 in range(cut-T7):
                    t8 = T7 + t8
                    if level[t8, i+1].item() != 0:
                        P8 = level[t8, i+1].item() / Sum8
                        entropy_sum = entropy_sum - P8 * math.log(P8)


        loss = 100 - entropy_sum
        if loss < 0:
            sys.exit()
        # print('Threshold: '+ str(T1))
        return loss, threshold_pred


def devide_to_level(diff):
    cut = 100
    max_e = max(diff[:, 1])
    div_e = max_e / cut
    max_i2 = max(diff[:, 2])
    div_i2 = max_i2 / cut
    max_i1 = max(diff[:, 3])
    div_i1 = max_i1 / cut
    max_i3 = max(diff[:, 4])
    div_i3 = max_i3 / cut
    if div_e == 0:   # infor_max=infor_min
        return 'error'
    else:
        level = np.empty(shape=(cut, 5), dtype=float)
        for i in range(len(level)):
            level[i, 0] = i
            level[i, 1] = 0
            level[i, 2] = 0
            level[i, 3] = 0
            level[i, 4] = 0

        for i in range(len(diff)):
            groupNum_e = int(diff[i, 1] / div_e)
            if groupNum_e > (cut - 1):
                level[(cut - 1), 1] = level[(cut - 1), 1] + 1
            else:
                level[groupNum_e, 1] = level[groupNum_e, 1] + 1

            groupNum_i2 = int(diff[i, 2] / div_i2)
            if groupNum_i2 > (cut - 1):
                level[(cut - 1), 2] = level[(cut - 1), 2] + 1
            else:
                level[groupNum_i2, 2] = level[groupNum_i2, 2] + 1

            groupNum_i1 = int(diff[i, 3] / div_i1)
            if groupNum_i1 > (cut - 1):
                level[(cut - 1), 3] = level[(cut - 1), 3] + 1
            else:
                level[groupNum_i1, 3] = level[groupNum_i1, 3] + 1

            groupNum_i3 = int(diff[i, 4] / div_i3)
            if groupNum_i3 > (cut - 1):
                level[(cut - 1), 4] = level[(cut - 1), 4] + 1
            else:
                level[groupNum_i3, 4] = level[groupNum_i3, 4] + 1
    return level

