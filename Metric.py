import numpy as np
import MyFileOperator
# # 计算mIoU

#
# 添加 predicted label
path_train = '../0Data/'
raw_data = MyFileOperator.read_file_8(path_train + 'Data_test.txt')
path = '../0Data/MaxEnt/'
label = MyFileOperator.readData_2(path + '3RandomForests_labelResult_e213.txt')
j = 0


path_w = '../0Data/MaxEnt/'
writefilePosition = open(path_w + '3RandomForests_raw_labelResult_e213.txt', "a")
writefilePosition.seek(0)
writefilePosition.truncate()
for j in range(len(raw_data)):
    writefilePosition.writelines([str(raw_data[j, 0]), ', ', str(raw_data[j, 1]), ', ', str(raw_data[j, 2]),
                                  ', ', str(raw_data[j, 3]), ', ', str(raw_data[j, 4]), ', ', str(raw_data[j, 5]),
                                  ', ', str(raw_data[j, 6]), ', ', str(raw_data[j, 7]), ', ', str(label[j, 1]), '\n'])
writefilePosition.close()



returnData = label
num0 = 0
num1 = 0
num2 = 0
num3 = 0
num4 = 0
num5 = 0
num6 = 0
num7 = 0
correctNum0 = 0
correctNum1 = 0
correctNum2 = 0
correctNum3 = 0
correctNum4 = 0
correctNum5 = 0
correctNum6 = 0
correctNum7 = 0

for i in range(len(returnData)):
    if returnData[i, 0] == 0:
        num0 = num0 + 1
        if returnData[i, 1] == 0:
            correctNum0 = correctNum0 + 1
    elif returnData[i, 0] == 1:
        num1 = num1 + 1
        if returnData[i, 1] == 1:
            correctNum1 = correctNum1 + 1
    elif returnData[i, 0] == 2:
        num2 = num2 + 1
        if returnData[i, 1] == 2:
            correctNum2 = correctNum2 + 1
    elif returnData[i, 0] == 3:
        num3 = num3 + 1
        if returnData[i, 1] == 3:
            correctNum3 = correctNum3 + 1
    elif returnData[i, 0] == 4:
        num4 = num4 + 1
        if returnData[i, 1] == 4:
            correctNum4 = correctNum4 + 1
    elif returnData[i, 0] == 5:
        num5 = num5 + 1
        if returnData[i, 1] == 5:
            correctNum5 = correctNum5 + 1
    elif returnData[i, 0] == 6:
        num6 = num6 + 1
        if returnData[i, 1] == 6:
            correctNum6 = correctNum6 + 1
    elif returnData[i, 0] == 7:
        num7 = num7 + 1
        if returnData[i, 1] == 7:
            correctNum7 = correctNum7 + 1

TP0 = correctNum0
FN0 = num0 - correctNum0
TP1 = correctNum1
FN1 = num1 - correctNum1
TP2 = correctNum2
FN2 = num2 - correctNum2
TP3 = correctNum3
FN3 = num3 - correctNum3
TP4 = correctNum4
FN4 = num4 - correctNum4
TP5 = correctNum5
FN5 = num5 - correctNum5
TP6 = correctNum6
FN6 = num6 - correctNum6
TP7 = correctNum7
FN7 = num7 - correctNum7

sum = TP0+FN0+TP1+FN1+TP2+FN2+TP3+FN3+TP4+FN4+TP6+FN6+TP7+FN7
nonCar0 = returnData[np.where(returnData[:, 0] != 0)]
FP0 = len(nonCar0[np.where(nonCar0[:, 1] == 0)])
nonRoad1 = returnData[np.where(returnData[:, 0] != 1)]
FP1 = len(nonRoad1[np.where(nonRoad1[:, 1] == 1)])
nonHouse2 = returnData[np.where(returnData[:, 0] != 2)]
FP2 = len(nonHouse2[np.where(nonHouse2[:, 1] == 2)])
nonFence3 = returnData[np.where(returnData[:, 0] != 3)]
FP3 = len(nonFence3[np.where(nonFence3[:, 1] == 3)])
nonTree4 = returnData[np.where(returnData[:, 0] != 4)]
FP4 = len(nonTree4[np.where(nonTree4[:, 1] == 4)])
nonTree5 = returnData[np.where(returnData[:, 0] != 5)]
FP5 = len(nonTree5[np.where(nonTree5[:, 1] == 5)])
nonGrass6 = returnData[np.where(returnData[:, 0] != 6)]
FP6 = len(nonGrass6[np.where(nonGrass6[:, 1] == 6)])
nonWater7 = returnData[np.where(returnData[:, 0] != 7)]
FP7 = len(nonWater7[np.where(nonWater7[:, 1] == 7)])

precision0 = TP0/(TP0+FP0)
recall0 = TP0/(TP0+FN0)
F0 = 2*(precision0*recall0)/(precision0+recall0)
precision1 = TP1/(TP1+FP1)
recall1 = TP1/(TP1+FN1)
F1 = 2*(precision1*recall1)/(precision1+recall1)
precision2 = TP2/(TP2+FP2)
recall2 = TP2/(TP2+FN2)
F2 = 2*(precision2*recall2)/(precision2+recall2)
precision3 = TP3/(TP3+FP3)
recall3 = TP3/(TP3+FN3)
F3 = 2*(precision3*recall3)/(precision3+recall3)
precision4 = TP4/(TP4+FP4)
recall4 = TP4/(TP4+FN4)
F4 = 2*(precision4*recall4)/(precision4+recall4)
precision5 = TP5/(TP5+FP5)
recall5 = TP5/(TP5+FN5)
F5 = 2*(precision5*recall5)/(precision5+recall5)
precision6 = TP6/(TP6+FP6)
recall6 = TP6/(TP6+FN6)
F6 = 2*(precision6*recall6)/(precision6+recall6)
precision7 = TP7/(TP7+FP7)
recall7 = TP7/(TP7+FN7)
F7 = 2*(precision7*recall7)/(precision7+recall7)
print('F0: '+str(F0))
print('F1: '+str(F1))
print('F2: '+str(F2))
print('F3: '+str(F3))
print('F4: '+str(F4))
print('F5: '+str(F5))
print('F6: '+str(F6))
print('F7: '+str(F7))
mF = (F0+F1+F2+F3+F4+F5+F6+F7)/8
print('mF: '+str(mF))


IoU0 = TP0/(TP0+FP0+FN0)
IoU1 = TP1/(TP1+FP1+FN1)
IoU2 = TP2/(TP2+FP2+FN2)
IoU3 = TP3/(TP3+FP3+FN3)
IoU4 = TP4/(TP4+FP4+FN4)
IoU5 = TP5/(TP5+FP5+FN5)
IoU6 = TP6/(TP6+FP6+FN6)
IoU7 = TP7/(TP7+FP7+FN7)
print('IoU0: '+str(IoU0))
print('IoU1: '+str(IoU1))
print('IoU2: '+str(IoU2))
print('IoU3: '+str(IoU3))
print('IoU4: '+str(IoU4))
print('IoU5: '+str(IoU5))
print('IoU6: '+str(IoU6))
print('IoU7: '+str(IoU7))
mIoU = (IoU0+IoU1+IoU2+IoU3+IoU4+IoU5+IoU6+IoU7)/8
print('mIoU: '+str(mIoU))
