import cv2
import numpy as np
from skimage.feature import graycomatrix, graycoprops
from sklearn import linear_model
import random
import time
np.set_printoptions(threshold=np.inf)
B = 8
m = 32
n = 32
p = 3
para = int((p - 1) / 2)
train_num=[36]
test_num = [1980]
v=3
d=88

trainplace2 = "D:\\yj-student\\datasets\\yanjiusheng\\rumen\\{0}\\{1}\\{2}\\train{3}\\"
testplace2 = "D:\\yj-student\\datasets\\yanjiusheng\\rumen\\{0}\\{1}\\{2}\\test{3}\\"
vplace2 = "D:\\yj-student\\datasets\\yanjiusheng\\rumen\\{0}\\{1}\\{2}\\lv{3}\\"
jplace2 = "D:\\yj-student\\datasets\\yanjiusheng\\rumen\\{0}\\{1}\\{2}\\te{3}\\"

shitu = ['x', 'y', 'z']
datasets=['CWRU']
stage1_k = 4
stage2_k = 8

b_num=int((m*n)/(B*B))
suiji_num=10


def read_image(file_name, num):
    orig_sample = np.zeros((m, n, num), np.float32)
    for i in range(num):
        image = cv2.imread(file_name + str(i) + ".jpg", 0)
        orig_sample[:, :, i] = image
    return orig_sample


def read_pca_kernal(file_name, stage_k, ceng):
    stage_pca_kernal = np.zeros((p, p, stage_k), np.float32)
    for i in range(stage_k):
        stage_pca_kernal[:, :, i] = np.loadtxt(file_name + "stage" + str(ceng) + "_pca_kernal" + str(i + 1) + ".txt")
    return stage_pca_kernal


def pca_filter(sample, pca_kernal):
    x_filter = np.zeros((m, n), np.float32)
    pca_convkernal2 = pca_kernal.ravel()
    result = 0
    for k in range(para, m + para):
        for z in range(para, n + para):
            patch = np.array(sample[(k - para):(k + para + 1), (z - para):(z + para + 1)]).ravel()
            result = 0
            for a in range(len(pca_convkernal2)):
                result = result + patch[a] * pca_convkernal2[a]
            x_filter[k - para][z - para] = result
    return x_filter


def output_character(single_sample, stage1_pca_kernal, stage1_k, stage2_pca_kernal, stage2_k):

    stage1_output = np.zeros((m, n, stage1_k), np.float32)
    stage2_output = np.zeros((m, n, stage1_k * stage2_k), np.float32)
    stage2_output_dec = np.zeros((m, n, stage1_k), np.float32)
    sample2 = cv2.copyMakeBorder(single_sample, para, para, para, para, borderType=cv2.BORDER_CONSTANT,
                                 value=0)
    for j in range(stage1_k):
        pca_convkernal = stage1_pca_kernal[:, :, j]
        x_filter = pca_filter(sample2, pca_convkernal)
        stage1_output[:, :, j] = x_filter
    index = 0
    for i in range(stage1_k):
        sample2 = cv2.copyMakeBorder(stage1_output[:, :, i], para, para, para, para, borderType=cv2.BORDER_CONSTANT,
                                     value=0)
        for j in range(stage2_k):
            pca_convkernal = stage2_pca_kernal[:, :, j]
            x_filter = pca_filter(sample2, pca_convkernal)
            stage2_output[:, :, index] = x_filter
            index = index + 1

    return stage2_output



def dictionary(output_sample_total_train,temp,N):

    vec=np.zeros((B*B,b_num),np.float32)
    vec2 = np.zeros((B * B, temp*b_num), np.float32)
    vec3 = np.zeros((B * B, N*temp*b_num), np.float32)
    for i in range(N):
        data1=output_sample_total_train[:,:,(i*temp):(i*temp+temp)]
        for j in range(temp):
            data2=data1[:,:,j]
            r = 0
            for k in range(0, m, B):
                for h in range(0, n, B):
                    block_vec = data2[k:(k + B), h:(h + B)].ravel()
                    vec[:,r]=block_vec
                    r=r+1
            vec2[:,(j*b_num):(j*b_num+b_num)]=vec
        vec3[:,(i*temp*b_num):(i*temp*b_num+temp*b_num)]=vec2
    return vec3

class KSVD(object):
    def __init__(self, n_components, max_iter=30, tol=1e-6,
                 n_nonzero_coefs=None):

        self.dictionary = None
        self.sparsecode = None
        self.max_iter = max_iter
        self.tol = tol
        self.n_components = n_components
        self.n_nonzero_coefs = n_nonzero_coefs

    def _initialize(self, y):

        self.dictionary = np.random.randn(y.shape[0],self.n_components)

    def _update_dict(self, y, d, x):

        for i in range(self.n_components):
            index = np.nonzero(x[i, :])[0]
            if len(index) == 0:
                continue

            d[:, i] = 0
            r = (y - np.dot(d, x))[:, index]
            u, s, v = np.linalg.svd(r, full_matrices=False)
            d[:, i] = u[:, 0].T
            x[i, index] = s[0] * v[0, :]
        return d, x

    def fit(self, y):

        self._initialize(y)
        for i in range(self.max_iter):

            x = linear_model.orthogonal_mp(self.dictionary, y, n_nonzero_coefs=self.n_nonzero_coefs)


            print("iteration{0}/{1}".format(i+1,self.max_iter))

            self.dictionary,_ = self._update_dict(y, self.dictionary, x)


        return self.dictionary



def sparse_chuli(sample,di,n):
    sparsecode = linear_model.orthogonal_mp(di, sample, n_nonzero_coefs=None)
    vec=np.zeros(sparsecode.shape[0],np.float32)
    total_vec=np.zeros(sparsecode.shape[0]*(int(sample.shape[1]/b_num)),np.float32)
    for i in range(n):
        data=sparsecode[:,(i*b_num):(i*b_num+b_num)]
        for j in range(sparsecode.shape[0]):
            vec[j] = max(abs(data)[j])
        total_vec[(i*len(vec)):(i*len(vec)+len(vec))]=vec
    return total_vec


if __name__ == '__main__':

    for c in range(0,1):
        for bl in range(0,1):
            for a in range(0,1):



                orig_trainsample1 = read_image(trainplace2.format(datasets[c],shitu[0],bl+1,a+1), train_num[c*7+bl])
                orig_trainsample2 = read_image(trainplace2.format(datasets[c],shitu[1],bl+1,a+1), train_num[c*7+bl])
                orig_trainsample3 = read_image(trainplace2.format(datasets[c],shitu[2],bl+1,a+1), train_num[c*7+bl])

                orig_testsample1 = read_image(testplace2.format(datasets[c],shitu[0],bl+1,a+1), test_num[c*7+bl])
                orig_testsample2 = read_image(testplace2.format(datasets[c],shitu[1],bl+1,a+1), test_num[c*7+bl])
                orig_testsample3 = read_image(testplace2.format(datasets[c],shitu[2],bl+1,a+1), test_num[c*7+bl])

                stage1_pca_kernal1 = read_pca_kernal(vplace2.format(datasets[c],shitu[0],bl+1,a+1), stage1_k, 1)
                stage1_pca_kernal2 = read_pca_kernal(vplace2.format(datasets[c],shitu[1],bl+1,a+1), stage1_k, 1)
                stage1_pca_kernal3 = read_pca_kernal(vplace2.format(datasets[c],shitu[2],bl+1,a+1), stage1_k, 1)

                stage2_pca_kernal1 = read_pca_kernal(vplace2.format(datasets[c],shitu[0],bl+1,a+1), stage2_k, 2)
                stage2_pca_kernal2 = read_pca_kernal(vplace2.format(datasets[c],shitu[1],bl+1,a+1), stage2_k, 2)
                stage2_pca_kernal3 = read_pca_kernal(vplace2.format(datasets[c],shitu[2],bl+1,a+1), stage2_k, 2)

                num = int(stage1_k * stage2_k * d)
                total_train_bianma = np.zeros((train_num[c*7+bl], num * v), np.float32)
                total_test_bianma = np.zeros((test_num[c*7+bl], num * v), np.float32)

                output_sample = np.zeros(num, np.float32)
                output_sample_total_train = np.zeros((m, n, stage1_k * stage2_k * v * train_num[c*7+bl]),
                                                     np.float32)
                output_sample_total_test = np.zeros((m, n, stage1_k * stage2_k * v * test_num[c*7+bl]),
                                                    np.float32)

                print("datasets:{0},bili:{1},num:{2},train:{3}start!".format(datasets[c],bl+1,train_num[c*7+bl],a + 1))
                start_time = time.time()
                temp = stage1_k * stage2_k * v
                temp2= stage1_k * stage2_k

                for i in range(train_num[c*7+bl]):
                    output_sample123=np.zeros((m,n,temp),np.float32)
                    output_sample1 = output_character(orig_trainsample1[:, :, i], stage1_pca_kernal1, stage1_k,
                                                     stage2_pca_kernal1, stage2_k)
                    output_sample2 = output_character(orig_trainsample2[:, :, i], stage1_pca_kernal2, stage1_k,
                                                      stage2_pca_kernal2, stage2_k)
                    output_sample3 = output_character(orig_trainsample3[:, :, i], stage1_pca_kernal3, stage1_k,
                                                      stage2_pca_kernal3, stage2_k)
                    output_sample123[:,:,0:temp2]=output_sample1
                    output_sample123[:, :, temp2:(2*temp2)] = output_sample2
                    output_sample123[:, :, (2*temp2):(3*temp2)] = output_sample3
                    output_sample_total_train[:,:,(i*temp):(i*temp+temp)] = output_sample123



                total_train=dictionary(output_sample_total_train,temp,train_num[c*7+bl])
                ksvd = KSVD(d)

                Dic= ksvd.fit(total_train)
                end_time = time.time()
                execution_time = end_time - start_time

                print(f"time: {execution_time} seconds")

                print("Dictionary training completed, start feature extraction!")
                for i in range(train_num[c*7+bl]):
                    total_train_bianma[i]=sparse_chuli(total_train[:,(i*temp*b_num):(i*temp*b_num+temp*b_num)],Dic,temp)
                    print("train: The {0} th sheet has been completed!".format(i + 1))

                for i in range(test_num[c*7+bl]):
                    output_sample123 = np.zeros((m, n, temp), np.float32)
                    output_sample1 = output_character(orig_testsample1[:, :, i], stage1_pca_kernal1, stage1_k,
                                                      stage2_pca_kernal1, stage2_k)
                    output_sample2 = output_character(orig_testsample2[:, :, i], stage1_pca_kernal2, stage1_k,
                                                      stage2_pca_kernal2, stage2_k)
                    output_sample3 = output_character(orig_testsample3[:, :, i], stage1_pca_kernal3, stage1_k,
                                                      stage2_pca_kernal3, stage2_k)
                    output_sample123[:, :, 0:temp2] = output_sample1
                    output_sample123[:, :, temp2:(2 * temp2)] = output_sample2
                    output_sample123[:, :, (2 * temp2):(3 * temp2)] = output_sample3
                    output_sample_total_test[:, :, (i * temp):(i * temp + temp)] = output_sample123

                total_test = dictionary(output_sample_total_test, temp, test_num[c*7+bl])

                for i in range(test_num[c*7+bl]):
                    total_test_bianma[i]=sparse_chuli(total_test[:,(i*temp*b_num):(i*temp*b_num+temp*b_num)],Dic,temp)
                    print("test: The {0} th sheet has been completed!".format(i + 1))

                print("datasets:{0},bili:{1},num:{2},train:{3}stop!".format(datasets[c],bl+1,train_num[c*7+bl],a + 1))
                np.savetxt(jplace2.format(datasets[c],shitu[0],bl+1,a+1) + 'output_sample_total_train.txt',
                           total_train_bianma)
                np.savetxt(jplace2.format(datasets[c],shitu[0],bl+1,a+1) + 'output_sample_total_test.txt',
                           total_test_bianma)

