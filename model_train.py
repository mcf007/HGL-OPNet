import numpy as np
import cv2
from sklearn.neighbors import NearestNeighbors
from scipy.sparse import csr_matrix
import scipy.sparse as sp
import time
np.set_printoptions(threshold=np.inf)
m=32
n=32
p=3
para=int((p-1)/2)
B=4

train_num=[36]
v=3

stage1_k=4
stage2_k=8

file_name2="D:\\yj-student\\datasets\\yanjiusheng\\rumen\\{0}\\{1}\\{2}\\train{3}\\"
saveplace2="D:\\yj-student\\datasets\\yanjiusheng\\rumen\\{0}\\{1}\\{2}\\lv{3}\\"


shitu = ['x', 'y', 'z']
datasets=['CWRU']


def after_center_pztch(stg_output):

    X = np.zeros((p * p, (m-2*para) * (n-2*para)),np.float32)
    X_total = np.zeros((p * p, (m-2*para) * (n-2*para) * stg_output.shape[2]),np.float32)
    index = 0
    for i in range(stg_output.shape[2]):
        sample2=stg_output[:,:,i]

        for j in range(para, m-para):
            for k in range(para, n -para):
                patch = np.array(sample2[(j-para):(j+para+1),(k-para):(k+para+1)]).ravel()

                X[:, index] = patch -patch.sum()/len(patch)
                index = index + 1

        X_total[:, i * ((m-2*para) * (n-2*para)):(i * ((m-2*para) * (n-2*para)) + (m-2*para) * (n-2*para))] = X
        index=0
    return X_total


def read_image(file_name,train_num):
    orig_sample = np.zeros((m, n, train_num),np.float32)
    for i in range(train_num):
        image=cv2.imread(file_name+str(i)+".jpg",0)
        orig_sample[:,:,i]=image
    return orig_sample


def cal_conv(X_total,stage_k):
    vals1 = np.zeros([p*p],np.float32)
    vecs1 = np.zeros([p*p, p*p],np.float32)
    ex_vecs=np.zeros((stage_k,p*p),np.float32)
    X_conv=X_total.dot(X_total.transpose())
    cv2.eigen(X_conv, vals1, vecs1)
    ex_vecs=vecs1[0:stage_k,:]
    return ex_vecs


def pca_juanji(pca_kernal,stage_k,stg_output,train_num):
    stg_output1 = np.zeros((m, n, train_num * stage_k), np.float32)

    x_filter=np.zeros((m,n),np.float32)
    for j in range(stage_k):
        pca_convkernal = np.array(pca_kernal[:, :, j])
        for i in range(train_num):
            sample = stg_output[:, :, i]
            sample2 = cv2.copyMakeBorder(sample, para, para, para, para, borderType=cv2.BORDER_CONSTANT, value=0)
            pca_convkernal2=pca_convkernal.ravel()
            for k in range(para,m+para):
                for z in range(para,n+para):
                    patch = np.array(sample2[(k - para):(k + para + 1), (z - para):(z + para + 1)]).ravel()
                    result=0
                    for a in range(len(pca_convkernal2)):
                        result=result+patch[a]*pca_convkernal2[a]
                    x_filter[k-para][z-para]=result
            stg_output1[:, :, j * train_num + i] = x_filter

    return stg_output1



def generate_orthogonal_matrix(d, m):

    if d < m:
        raise ValueError("error:d<m!")

    random_matrix = np.random.rand(d, m)

    q, _ = np.linalg.qr(random_matrix)
    return q


def PCA_ONPP6(X, n_neighbors, n_components):


    nbrs = NearestNeighbors(n_neighbors=n_neighbors + 1).fit(X)
    distances, indices = nbrs.kneighbors(X)

    indices = indices[:, 1:]  # 1000*10 每个点的最近邻索引

    rows = []
    cols = []
    data = []
    for i in range(X.shape[0]):

        Z = X[i] - X[indices[i]]
        C = Z @ Z.T
        C.flat[::n_neighbors + 1] += 1e-3
        w = np.linalg.solve(C, np.ones(n_neighbors))
        w /= np.sum(w)

        rows.extend([i] * n_neighbors)
        cols.extend(indices[i])
        data.extend(w)

    W = csr_matrix((data, (rows, cols)), shape=(X.shape[0], X.shape[0]))

    I = sp.identity(X.shape[0], format='csr')

    M_hat = X.T @ (I - W.T) @ (I - W) @ X

    num = X.shape[0]
    St = X.T @ X
    St = 1 / num * St
    U = generate_orthogonal_matrix(X.shape[1], n_components)
    quan_num = 100


    while quan_num:

        temp3 = np.trace(U.T @ St @ U) / np.trace(U.T @ M_hat @ U)
        s_t = np.sqrt(np.trace(U.T @ St @ U)) / np.trace(U.T @ M_hat @ U)

        M_hat2 = 0.001*np.eye(M_hat.shape[0], M_hat.shape[1])-(s_t ** 2) * M_hat
        B_t = s_t / np.sqrt(np.trace(U.T @ St @ U)) * St @ U
        Q = 2 * M_hat2 @ U + 2 * B_t
        U2, lamda, V2 = np.linalg.svd(Q)
        U = U2[:, 0:n_components] @ V2

        temp4 = np.trace(U.T @ St @ U) / np.trace(U.T @ M_hat @ U)
        #print(abs(temp4 - temp3)/abs(temp4))
        quan_num = quan_num - 1



    return U


if __name__ == '__main__':

    for c in range(0,1):
        for bl in range(0,1):
            for a in range(0,1):

                stage1_pca_kernal1 = np.zeros((p, p, stage1_k), np.float32)
                stage1_pca_kernal2 = np.zeros((p, p, stage1_k), np.float32)
                stage1_pca_kernal3 = np.zeros((p, p, stage1_k), np.float32)
                stage2_pca_kernal1 = np.zeros((p, p, stage2_k), np.float32)
                stage2_pca_kernal2 = np.zeros((p, p, stage2_k), np.float32)
                stage2_pca_kernal3 = np.zeros((p, p, stage2_k), np.float32)

                orig_sample1 = read_image(file_name2.format(datasets[c],shitu[0],bl+1,a+1),train_num[c*7+bl])
                orig_sample2 = read_image(file_name2.format(datasets[c],shitu[1],bl+1,a+1),train_num[c*7+bl])
                orig_sample3 = read_image(file_name2.format(datasets[c],shitu[2],bl+1,a+1),train_num[c*7+bl])
                start_time= time.time()

                X_total1 = after_center_pztch(orig_sample1)
                X_total2 = after_center_pztch(orig_sample2)
                X_total3 = after_center_pztch(orig_sample3)

                print("datasets:{0},bili:{1},num:{2},train:{3}start!".format(datasets[c],bl+1,train_num[c*7+bl],a + 1))
                ex_vecs1 = cal_conv(X_total1, stage1_k)
                ex_vecs2 = cal_conv(X_total2, stage1_k)
                ex_vecs3 = cal_conv(X_total3, stage1_k)



                for i in range(stage1_k):
                    stage1_pca_kernal1[:, :, i] = ex_vecs1[i].reshape((p, p))
                    stage1_pca_kernal2[:, :, i] = ex_vecs2[i].reshape((p, p))
                    stage1_pca_kernal3[:, :, i] = ex_vecs3[i].reshape((p, p))

                print("stag1_filter:\n")
                place1 = saveplace2.format(datasets[c],shitu[0],bl+1,a+1)
                place2 = saveplace2.format(datasets[c],shitu[1],bl+1,a+1)
                place3 = saveplace2.format(datasets[c],shitu[2],bl+1,a+1)
                for i in range(stage1_k):
                    print(stage1_pca_kernal1[:, :, i])
                    print(stage1_pca_kernal2[:, :, i])
                    print(stage1_pca_kernal3[:, :, i])

                    np.savetxt(place1 + "stage1_pca_kernal%d.txt" % (i + 1),
                               stage1_pca_kernal1[:, :, i])
                    np.savetxt(place2 + "stage1_pca_kernal%d.txt" % (i + 1),
                               stage1_pca_kernal2[:, :, i])
                    np.savetxt(place3 + "stage1_pca_kernal%d.txt" % (i + 1),
                               stage1_pca_kernal3[:, :, i])



                stg1_output1_1=pca_juanji(stage1_pca_kernal1,stage1_k,orig_sample1,train_num[c*7+bl])
                stg1_output1_2 = pca_juanji(stage1_pca_kernal2, stage1_k, orig_sample2,train_num[c*7+bl])
                stg1_output1_3 = pca_juanji(stage1_pca_kernal3, stage1_k, orig_sample3,train_num[c*7+bl])

                X_total1_1=  after_center_pztch(stg1_output1_1)
                X_total1_2 = after_center_pztch(stg1_output1_2)
                X_total1_3 = after_center_pztch(stg1_output1_3)

                ex_vecs_stage2_1=  PCA_ONPP6(X_total1_1.T, 8, stage2_k)
                ex_vecs_stage2_2 = PCA_ONPP6(X_total1_2.T, 8, stage2_k)
                ex_vecs_stage2_3 = PCA_ONPP6(X_total1_3.T, 8, stage2_k)
                end_time= time.time()
                execution_time= end_time - start_time

                print(f"time: {execution_time} seconds!")

                for i in range(stage2_k):
                    stage2_pca_kernal1[:,:,i]=ex_vecs_stage2_1[:,i].reshape((p,p))
                    stage2_pca_kernal2[:, :, i] = ex_vecs_stage2_2[:,i].reshape((p, p))
                    stage2_pca_kernal3[:, :, i] = ex_vecs_stage2_3[:,i].reshape((p, p))


                print("stag2_filter:\n")
                for i in range(stage2_k):
                    print(stage2_pca_kernal1[:,:,i])
                    print(stage2_pca_kernal2[:, :, i])
                    print(stage2_pca_kernal3[:, :, i])

                    np.savetxt(saveplace2.format(datasets[c],shitu[0],bl+1,a+1) + "stage2_pca_kernal%d.txt" % (i + 1),
                               stage2_pca_kernal1[:, :, i])
                    np.savetxt(saveplace2.format(datasets[c],shitu[1],bl+1,a+1) + "stage2_pca_kernal%d.txt" % (i + 1),
                               stage2_pca_kernal2[:, :, i])
                    np.savetxt(saveplace2.format(datasets[c],shitu[2],bl+1,a+1) + "stage2_pca_kernal%d.txt" % (i + 1),
                               stage2_pca_kernal3[:, :, i])


                print("datasets:{0},bili:{1},num:{2},train:{3}stop!".format(datasets[c],bl+1,train_num[c*7+bl],a + 1))



