import numpy as np

from sklearn import *


np.set_printoptions(threshold=np.inf)

trainlable = "D:\\yj-student\\datasets\\yanjiusheng\\rumen\\CWRU\\x\\1\\train.txt"
testlable = "D:\\yj-student\\datasets\\yanjiusheng\\rumen\\CWRU\\x\\1\\test.txt"

jplace5 = "D:\\yj-student\\datasets\\yanjiusheng\\rumen\\CWRU\\x\\1\\te1\\"


if __name__ == '__main__':


    x_label = np.loadtxt(trainlable)

    print(x_label.shape)
    y_label = np.loadtxt(testlable)

    print(y_label.shape)


    X_train1 = np.loadtxt(jplace5 + "output_sample_total_train.txt")
    y_test1 = np.loadtxt(jplace5 + "output_sample_total_test.txt")

    print(X_train1.shape)
    print(y_test1.shape)


    # 利用SVM模型分类
    svm2 = svm.LinearSVC(max_iter=100000)
    svm2.fit(X_train1, x_label)

    print("ACC:")
    print(svm2.score(y_test1, y_label) * 100, '%')

