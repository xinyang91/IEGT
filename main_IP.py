import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.autograd import Variable
import numpy as np
import os
import math
import argparse
import scipy as sp
import pickle
import random
import scipy.io as sio
from sklearn.decomposition import PCA
from sklearn import metrics
import matplotlib.pyplot as plt
from scipy.io import loadmat
from sklearn import preprocessing
from sklearn.neighbors import KNeighborsClassifier
from matplotlib import pyplot
from matplotlib.colors import ListedColormap
import time
import utils
import models
import numbers
from einops import rearrange
from itertools import repeat
import collections.abc
# np.random.seed(1337)

parser = argparse.ArgumentParser(description="Few Shot Visual Recognition")
parser.add_argument("-f","--feature_dim",type = int, default = 160)
parser.add_argument("-d","--tar_input_dim",type = int, default = 200) # PaviaU=103；salinas=204
parser.add_argument("-n","--n_dim",type = int, default = 100)
parser.add_argument("-w","--class_num",type = int, default = 16)
parser.add_argument("-s","--shot_num_per_class",type = int, default = 1)
parser.add_argument("-b","--query_num_per_class",type = int, default = 19)
parser.add_argument("-e","--episode",type = int, default= 20000)
parser.add_argument("-t","--test_episode", type = int, default = 600)
parser.add_argument("-l","--learning_rate", type = float, default = 0.001)
parser.add_argument("-g","--gpu",type=int, default=0)
parser.add_argument("-u","--hidden_unit",type=int,default=10)
# target
parser.add_argument("-m","--test_class_num",type=int, default=16)
parser.add_argument("-z","--test_lsample_num_per_class",type=int,default=5, help='5 4 3 2 1')

args = parser.parse_args(args=[])

# Hyper Parameters
FEATURE_DIM = args.feature_dim
TAR_INPUT_DIMENSION = args.tar_input_dim
N_DIMENSION = args.n_dim
CLASS_NUM = args.class_num
SHOT_NUM_PER_CLASS = args.shot_num_per_class
QUERY_NUM_PER_CLASS = args.query_num_per_class
EPISODE = args.episode
TEST_EPISODE = args.test_episode
LEARNING_RATE = args.learning_rate
GPU = args.gpu
HIDDEN_UNIT = args.hidden_unit

# Hyper Parameters in target domain data set
TEST_CLASS_NUM = args.test_class_num # the number of class
TEST_LSAMPLE_NUM_PER_CLASS = args.test_lsample_num_per_class # the number of labeled samples per class 5 4 3 2 1

utils.same_seeds(0)
def _init_():
    if not os.path.exists('checkpoints'):
        os.makedirs('checkpoints')
    if not os.path.exists('classificationMap'):
        os.makedirs('classificationMap')
_init_()#创建文件


## target domain data set
# load target domain data set
def load_data_ip(image_file, label_file):
    image_data = sio.loadmat(image_file)
    label_data = sio.loadmat(label_file)
    data_all = image_data['indian_pines_corrected']
    label = label_data['indian_pines_gt']
    gt = label.reshape(np.prod(label.shape[:2]), )#(207400,)

    data = data_all.reshape(np.prod(data_all.shape[:2]), np.prod(data_all.shape[2:]))  #(207400,103)
    print(data.shape) #
    data_scaler = preprocessing.scale(data)
    data_scaler = data_scaler.reshape(data_all.shape[0], data_all.shape[1], data_all.shape[2])#(610,340,103)

    return data_scaler, gt
test_data = '/code/DMCM-main/Datasets/IP/Indian_pines_corrected.mat'
test_label = '/code/DMCM-main/Datasets/IP/Indian_pines_gt.mat'
Data_Band_Scaler, GroundTruth = load_data_ip(test_data, test_label)

# get train_loader and test_loader
def get_train_test_loader(Data_Band_Scaler, GroundTruth, class_num, shot_num_per_class, HalfWidth=4):
    print(Data_Band_Scaler.shape) # (145, 145, 220)
    [nRow, nColumn, nBand] = Data_Band_Scaler.shape

    '''label start'''
    num_class = int(np.max(GroundTruth))
    data_band_scaler = utils.flip(Data_Band_Scaler)#(435,435,220)
    gt1=GroundTruth.reshape(145,145)
    groundtruth = utils.flip(gt1) #(435,435)
    del Data_Band_Scaler
    del GroundTruth

    # HalfWidth = 5   #2对应patch的大小为5    3对应patch的大小为7  4对应patch的大小为9  5对应patch的大小为11  
    G = groundtruth[nRow - HalfWidth:2 * nRow + HalfWidth, nColumn - HalfWidth:2 * nColumn + HalfWidth]#(153,153)
    data = data_band_scaler[nRow - HalfWidth:2 * nRow + HalfWidth, nColumn - HalfWidth:2 * nColumn + HalfWidth,:]#(153,153,220)

    [Row, Column] = np.nonzero(G)  # (10249,) (10249,)
    # print(Row)
    del data_band_scaler
    del groundtruth

    nSample = np.size(Row)#10249
    print('number of sample', nSample)

    # Sampling samples
    train = {}
    test = {}
    da_train = {} # Data Augmentation
    m = int(np.max(G))  # 9
    nlabeled =TEST_LSAMPLE_NUM_PER_CLASS
    print('labeled number per class:', nlabeled)
    print((200 - nlabeled) / nlabeled + 1)
    print(math.ceil((200 - nlabeled) / nlabeled) + 1)

    for i in range(m):
        indices = [j for j, x in enumerate(Row.ravel().tolist()) if G[Row[j], Column[j]] == i + 1]
        np.random.shuffle(indices)
        nb_val = shot_num_per_class
        train[i] = indices[:nb_val]
        da_train[i] = []
        for j in range(math.ceil((200 - nlabeled) / nlabeled) + 1):
            da_train[i] += indices[:nb_val]
        test[i] = indices[nb_val:]

    train_indices = []
    test_indices = []
    da_train_indices = []
    for i in range(m):
        train_indices += train[i]
        test_indices += test[i]
        da_train_indices += da_train[i]
    np.random.shuffle(test_indices)

    print('the number of train_indices:', len(train_indices))  # 16*5;520
    print('the number of test_indices:', len(test_indices))  # 10169;9729
    print('the number of train_indices after data argumentation:', len(da_train_indices))  # 520
    print('labeled sample indices:',train_indices)

    nTrain = len(train_indices)
    nTest = len(test_indices)
    da_nTrain = len(da_train_indices)

    imdb = {}
    imdb['data'] = np.zeros([2 * HalfWidth + 1, 2 * HalfWidth + 1, nBand, nTrain + nTest], dtype=np.float32)  # (9,9,100,n)
    imdb['Labels'] = np.zeros([nTrain + nTest], dtype=np.int64)
    imdb['set'] = np.zeros([nTrain + nTest], dtype=np.int64)

    RandPerm = train_indices + test_indices

    RandPerm = np.array(RandPerm)

    for iSample in range(nTrain + nTest):
        imdb['data'][:, :, :, iSample] = data[Row[RandPerm[iSample]] - HalfWidth:  Row[RandPerm[iSample]] + HalfWidth + 1,
                                         Column[RandPerm[iSample]] - HalfWidth: Column[RandPerm[iSample]] + HalfWidth + 1, :]
        imdb['Labels'][iSample] = G[Row[RandPerm[iSample]], Column[RandPerm[iSample]]].astype(np.int64)

    imdb['Labels'] = imdb['Labels'] - 1  # 1-16 0-15
    imdb['set'] = np.hstack((np.ones([nTrain]), 3 * np.ones([nTest]))).astype(np.int64)
    print('Data is OK.')

    train_dataset = utils.matcifar(imdb, train=True, d=3, medicinal=0)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=class_num * shot_num_per_class,shuffle=False, num_workers=0)
    del train_dataset

    test_dataset = utils.matcifar(imdb, train=False, d=3, medicinal=0)
    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=100, shuffle=False, num_workers=0)
    del test_dataset
    del imdb

    # Data Augmentation for target domain for training
    imdb_da_train = {}
    imdb_da_train['data'] = np.zeros([2 * HalfWidth + 1, 2 * HalfWidth + 1, nBand, da_nTrain],  dtype=np.float32)  # (9,9,100,n)
    imdb_da_train['Labels'] = np.zeros([da_nTrain], dtype=np.int64)
    imdb_da_train['set'] = np.zeros([da_nTrain], dtype=np.int64)

    da_RandPerm = np.array(da_train_indices)
    for iSample in range(da_nTrain):  # radiation_noise，flip_augmentation
        imdb_da_train['data'][:, :, :, iSample] = utils.flip_augmentation(
            data[Row[da_RandPerm[iSample]] - HalfWidth:  Row[da_RandPerm[iSample]] + HalfWidth + 1,
            Column[da_RandPerm[iSample]] - HalfWidth: Column[da_RandPerm[iSample]] + HalfWidth + 1, :])
        imdb_da_train['Labels'][iSample] = G[Row[da_RandPerm[iSample]], Column[da_RandPerm[iSample]]].astype(np.int64)

    imdb_da_train['Labels'] = imdb_da_train['Labels'] - 1  # 1-16 0-15
    imdb_da_train['set'] = np.ones([da_nTrain]).astype(np.int64)
    print('ok')

    return train_loader, test_loader, imdb_da_train ,G,RandPerm,Row, Column,nTrain

def get_target_dataset(Data_Band_Scaler, GroundTruth, class_num, shot_num_per_class,HalfWidth=4):
    train_loader, test_loader, imdb_da_train,G,RandPerm,Row, Column,nTrain = get_train_test_loader(Data_Band_Scaler=Data_Band_Scaler,  GroundTruth=GroundTruth, \
                                                                     class_num=class_num,shot_num_per_class=shot_num_per_class,HalfWidth=HalfWidth)  # 9 classes and 5 labeled samples per class
    train_datas, train_labels = next(iter(train_loader))
    print('train labels:', train_labels) #80
    print('size of train datas:', train_datas.shape) # size of train datas:torch.Size([80, 220, 9, 9]); torch.Size([45, 103, 9, 9])

    print(imdb_da_train.keys())#dict_keys(['data', 'Labels', 'set'])
    print(imdb_da_train['data'].shape)  # (9, 9, 220, 3200); (9, 9, 100, 225)
    print(imdb_da_train['Labels'].shape) #(3200,)
    del Data_Band_Scaler, GroundTruth

    # target data with data augmentation
    target_da_datas = np.transpose(imdb_da_train['data'], (3, 2, 0, 1))  # (3200, 220, 9, 9);(9,9,100, 1800)->(1800, 100, 9, 9)
    print(target_da_datas.shape) #(3200, 220, 9, 9)
    target_da_labels = imdb_da_train['Labels']  #(3200,);(1800,)
    print('target data augmentation label:', target_da_labels)

    # metatrain data for few-shot classification
    target_da_train_set = {}
    for class_, path in zip(target_da_labels, target_da_datas):
        if class_ not in target_da_train_set:
            target_da_train_set[class_] = []
        target_da_train_set[class_].append(path)
    target_da_metatrain_data = target_da_train_set
    print(target_da_metatrain_data.keys())

    # target domain : batch samples for domian adaptation
    print(imdb_da_train['data'].shape)  # (9, 9, 220, 3200);(9, 9, 100, 225)
    print(imdb_da_train['Labels'].shape)#(3200,)
    target_dataset = utils.matcifar(imdb_da_train, train=True, d=3, medicinal=0)
    target_loader = torch.utils.data.DataLoader(target_dataset, batch_size=128, shuffle=True, num_workers=0)
    del target_dataset

    return train_loader, test_loader, target_da_metatrain_data, target_loader,G,RandPerm,Row, Column,nTrain


#model


def to_3d(x):
    return rearrange(x, 'b c h w -> b (h w) c')

def to_4d(x, h, w):
    return rearrange(x, 'b (h w) c -> b c h w', h=h, w=w)

class Mapping(nn.Module):
    def __init__(self, in_dimension, out_dimension):
        super(Mapping, self).__init__()
        self.preconv = nn.Conv2d(in_dimension, out_dimension, 1, 1, bias=False)
        self.preconv_bn = nn.BatchNorm2d(out_dimension)

    def forward(self, x):
        x = self.preconv(x)
        x = self.preconv_bn(x)
        return x

class WithBias_LayerNorm(nn.Module):
    def __init__(self, normalized_shape):
        super(WithBias_LayerNorm, self).__init__()
        if isinstance(normalized_shape, numbers.Integral):
            normalized_shape = (normalized_shape,)
        normalized_shape = torch.Size(normalized_shape)

        assert len(normalized_shape) == 1

        self.weight = nn.Parameter(torch.ones(normalized_shape))
        self.bias = nn.Parameter(torch.zeros(normalized_shape))
        self.normalized_shape = normalized_shape

    def forward(self, x):
        mu = x.mean(-1, keepdim=True)
        sigma = x.var(-1, keepdim=True, unbiased=False)
        return (x - mu) / torch.sqrt(sigma + 1e-5) * self.weight + self.bias


#空间注意力
class LayerNorm(nn.Module):
    def __init__(self, dim, LayerNorm_type):
        super(LayerNorm, self).__init__()
        if LayerNorm_type == 'BiasFree':
            self.body = BiasFree_LayerNorm(dim)
        else:
            self.body = WithBias_LayerNorm(dim)

    def forward(self, x):
        h, w = x.shape[-2:]
        return to_4d(self.body(to_3d(x)), h, w)


class Token_Selective_Attention(nn.Module):
    def __init__(self, dim, num_heads, bias, k, group_num):
        super(Token_Selective_Attention, self).__init__()
        self.num_heads = num_heads
        self.k = k
        self.group_num = group_num
        self.dim_group = dim // group_num
        self.temperature = nn.Parameter(torch.ones(1, num_heads, 1, 1))

        self.qkv = nn.Conv3d(self.group_num, self.group_num * 3, kernel_size=(1, 1, 1), bias=False)
        self.qkv_conv = nn.Conv3d(self.group_num * 3, self.group_num * 3, kernel_size=(1, 3, 3), padding=(0, 1, 1),
                                  groups=self.group_num * 3, bias=bias)  # 331
        self.project_out = nn.Conv2d(dim, dim, kernel_size=1, bias=bias)
        self.attn1 = torch.nn.Parameter(torch.tensor([0.2]), requires_grad=True)
        self.w = nn.Parameter(torch.ones(2))

        self.token_gate = nn.Sequential(
            nn.Conv1d(self.num_heads, self.num_heads, kernel_size=1),
            nn.Sigmoid()
        )


    def forward(self, x):
        b, c, h, w = x.shape
        x = x.reshape(b, self.group_num, c // self.group_num, h, w)
        b, t, c, h, w = x.shape

        q, k, v = self.qkv_conv(self.qkv(x)).chunk(3, dim=1)

        q = rearrange(q, 'b t (head c) h w -> b head c (h w t)', head=self.num_heads)
        k = rearrange(k, 'b t (head c) h w -> b head c (h w t)', head=self.num_heads)
        v = rearrange(v, 'b t (head c) h w -> b head c (h w t)', head=self.num_heads)

        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        _, _, _, N = q.shape

        attn_logit = (q.transpose(-2, -1) @ k) * self.temperature  # [b, head, N, N]

        # ========== Step 1: 熵敏感稀疏 mask ==========
        attn_softmax = attn_logit.softmax(dim=-1).clamp(min=1e-6)  # 防止log(0)
        entropy = -(attn_softmax * attn_softmax.log()).sum(dim=-1, keepdim=True)  # [b, head, N, 1]

        threshold = entropy.median(dim=2, keepdim=True).values
        entropy_mask = (entropy < threshold).float()  # shape: [b, head, N, 1]

        # 保证每个 query 至少保留一个token，防止全部为0
        top_value_idx = attn_logit.max(dim=-1, keepdim=True).indices
        entropy_mask.scatter_(2, top_value_idx, 1.0)

        # ========== Step 2: Learnable Gating ==========
        # 使用 q 计算每个 query 的重要性 gate
        gate_input = q.mean(dim=2)  # [b, head, N]
        gate = self.token_gate(gate_input)  # [b, head, N]
        gate = gate.unsqueeze(-1)  # [b, head, N, 1]

        # ========== Step 3: 结合 mask + gate ==========
        mask = entropy_mask * gate  # [b, head, N, 1]
        attn_mask = mask.expand(-1, -1, -1, N)  # 扩展成 attention 的形状

        # 避免全部为 0 的位置，至少保留一个最大值
        attn_mask = attn_mask + 1e-6  # 保证至少不为0
        attn = attn_logit.masked_fill(attn_mask.squeeze(-1) <= 1e-6, -1e9)
        attn = attn.softmax(dim=-1)

        # ========== Step 4: attention output ==========
        out = (attn @ v.transpose(-2, -1)).transpose(-2, -1)
        out = rearrange(out, 'b head c (h w t) -> b t (head c) h w', head=self.num_heads, h=h, w=w)
        out = out.reshape(b, -1, h, w)
        out = self.project_out(out)

        return out




class FFN(nn.Module):
    def __init__(self, dim, bias,kernel_size):
        super(FFN, self).__init__()
        if kernel_size not in [3, 5, 7]:
            raise ValueError("Invalid kernel_size. Must be 3, 5, or 7.")

        self.kernel_size = kernel_size
        hidden_features = 180

        self.project_in = nn.Conv2d(dim, hidden_features, kernel_size=1, bias=bias)
        self.dwconv3x3 = nn.Conv2d(hidden_features, hidden_features, kernel_size=3, stride=1, padding=1,groups=hidden_features, bias=bias) #dwconv
        self.dwconv5x5 = nn.Conv2d(hidden_features, hidden_features, kernel_size=5, stride=1, padding=2,
                                   groups=hidden_features, bias=bias)
        self.dwconv7x7 = nn.Conv2d(hidden_features, hidden_features, kernel_size=7, stride=1, padding=3,
                                   groups=hidden_features, bias=bias)
        self.relu3 = nn.ReLU()
        self.project_out = nn.Conv2d(hidden_features, dim, kernel_size=1, bias=bias)

    def forward(self, x):
        x = self.project_in(x)
        if self.kernel_size == 3:
            x = self.relu3(self.dwconv3x3(x))
        elif self.kernel_size == 5:
            x = self.relu3(self.dwconv5x5(x))
        elif self.kernel_size == 7:
            x = self.relu3(self.dwconv7x7(x))
        x = self.project_out(x)

        return x


class Transformer_TSFA(nn.Module):
    def __init__(self, dim, num_heads, ffn_expansion_factor, bias, LayerNorm_type, kernel_size, k, group_num):
        super(Transformer_TSFA, self).__init__()

        self.norm1 = LayerNorm(dim, LayerNorm_type)
        self.attn_selective = Token_Selective_Attention(dim, num_heads, bias, k, group_num)
        self.norm2 = LayerNorm(dim, LayerNorm_type)

        self.ffn_conv = FFN(dim, bias, kernel_size)

    def forward(self, x):
        x = x + self.attn_selective(self.norm1(x))  # selective_Attention_topk

        x = x + self.ffn_conv(self.norm2(x))

        return x


class HyperCLR(nn.Module):
    def __init__(self, TAR_INPUT_DIMENSION=200, N_DIMENSION=100, embed_dim=100,
                 img_size=128,
                 patch_size=4,
                 norm_layer=nn.LayerNorm,
                 num_heads=5,
                 drop_rate=0.,
                 num_classes=16,
                 kernel_size=3,
                 k=0.8,
                 group_num=4, reduction_ratio=8,
                groups = 1):
        # 调用Module的初始化
        super(HyperCLR, self).__init__()
        self.target_mapping = Mapping(TAR_INPUT_DIMENSION, N_DIMENSION)
        # self.conv0 = nn.Conv2d(N_DIMENSION, embed_dim, 3, 1, 1)
        
        #基于token选择的空间注意力
        self.blocks_TSFA = Transformer_TSFA(
                dim=embed_dim, num_heads=num_heads, ffn_expansion_factor=2, bias=False, LayerNorm_type='WithBias',
                kernel_size=kernel_size, k=k, group_num=group_num
            )
        
        # 增强的空间注意力组件
        self.spatial_att = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim//reduction_ratio, 1),
            nn.GELU(),
            nn.Conv2d(embed_dim//reduction_ratio, 1, kernel_size=3, padding=1),
            nn.Sigmoid()
        )
        
        # 光谱协同注意力机制
        self.spectral_att = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(embed_dim, embed_dim//reduction_ratio, 1),
            nn.GELU(),
            nn.Conv2d(embed_dim//reduction_ratio, embed_dim, 1),
            nn.Sigmoid()
        )
        
        
        # ==== 增强可解释性的动态权重生成器 ====
        # 空间-光谱交互层
        self.interaction_layer = nn.Sequential(
            nn.Conv2d(embed_dim, embed_dim//reduction_ratio, 1),
            nn.GELU(),
            nn.Conv2d(embed_dim//reduction_ratio, embed_dim, 1),
            nn.GroupNorm(group_num, embed_dim)
        )
        
        # 可解释性权重生成
        self.weight_conv = nn.Sequential(
            nn.Conv2d(embed_dim, 1, kernel_size=1),
            nn.Sigmoid()
        )
        
        # 可视化辅助层（不影响计算）
        self.visualization_hook = nn.Identity()

        #分类头
        self.AP2 = nn.AvgPool3d(kernel_size=(4,2,2))
        self.fc2=nn.Linear(400, 16)
        
        
    def forward(self, x): # 16,200,9,9
        
        
        #先降维
        x = self.target_mapping(x)  # 16,100,9,9

        b, c, h, w = x.size() # 16,100,9,9

        # 应用空间注意力
        x = self.blocks_TSFA(x) # 16,100,9,9
            
        # 空间注意力增强
        spatial_mask = self.spatial_att(x)  # [16, 1, 9, 9]
        spatial_enhanced = x * spatial_mask  # [16, 100, 9, 9]
        
        # 光谱协同注意力
        spectral_mask = self.spectral_att(x)  # [16, 100, 1, 1]
        spectral_enhanced = x * spectral_mask  # [16, 100, 9, 9]
        
        # 特征融合与提取
        features = spatial_enhanced + spectral_enhanced
        
        # ==== 修正的双路径动态权重生成 ====
        # 路径1：空间指导光谱 (保持空间结构)
        # 空间重要性扩展：将[16,1,9,9]扩展到与光谱特征相同的通道数
        spatial_importance = spatial_mask.expand(-1, c, -1, -1)  # [16,100,9,9]
        # 光谱特征加权：空间重要位置的光谱特征
        path1 = spectral_enhanced * spatial_importance  # [16,100,9,9]
        
        # 路径2：光谱指导空间 (保持光谱信息)
        # 光谱重要性扩展：将[16,100,1,1]扩展到完整空间尺寸
        spectral_importance = spectral_mask.expand(-1, -1, h, w)  # [16,100,9,9]
        # 空间特征加权：重要光谱通道的空间特征
        path2 = spatial_enhanced * spectral_importance  # [16,100,9,9]
        
        # 双路径融合 (元素级相加)
        fused_weights = path1 + path2  # [16,100,9,9]
        
        # 空间-光谱交互
        interaction = self.interaction_layer(features)  # [16,100,9,9]
        
        # 最终权重生成
        weights = self.weight_conv(interaction * fused_weights)  # [16,1,9,9]
        
        # 可视化辅助
        self.visualization_hook({
            'spatial_mask': spatial_mask,
            'spectral_mask': spectral_mask,
            'path1': path1,
            'path2': path2,
            'fused_weights': fused_weights,
            'final_weights': weights
        })
        
        # 加权融合
        x = x * (1 - weights) + features * weights

        AP2 = self.AP2(x) # 16,32,4,4

        L = AP2.reshape([AP2.shape[0], -1]) # 16,512
        z=self.fc2(L) # 16,16
        return L



def weights_init(m):
    classname = m.__class__.__name__
    if classname.find('Conv') != -1:
        nn.init.xavier_uniform_(m.weight, gain=1)
        if m.bias is not None:
            m.bias.data.zero_()
    elif classname.find('BatchNorm') != -1:
        nn.init.normal_(m.weight, 1.0, 0.02)
        m.bias.data.zero_()
    elif classname.find('Linear') != -1:

        nn.init.xavier_normal_(m.weight)
        if m.bias is not None:
            m.bias.data = torch.ones(m.bias.data.size())

crossEntropy = nn.CrossEntropyLoss().cuda()

def euclidean_metric(a, b):
    n = a.shape[0]
    m = b.shape[0]
    a = a.unsqueeze(1).expand(n, m, -1)
    b = b.unsqueeze(0).expand(n, m, -1)
    logits = -((a - b)**2).sum(dim=2)
    return logits

def build_class_reps_and_covariance_estimates(context_features, context_labels):
    class_representations={}
    class_precision_matrices={}
    task_covariance_estimate = estimate_cov(context_features)
    for c in torch.unique(context_labels):
        # filter out feature vectors which have class c
        class_mask = torch.eq(context_labels, c)
        class_mask_indices = torch.nonzero(class_mask)
        class_features = torch.index_select(context_features, 0, torch.reshape(class_mask_indices, (-1,)).cuda())
        # mean pooling examples to form class means
        class_rep = mean_pooling(class_features)
        # updating the class representations dictionary with the mean pooled representation
        class_representations[c.item()] = class_rep
        """
        Calculating the mixing ratio lambda_k_tau for regularizing the class level estimate with the task level estimate."
        Then using this ratio, to mix the two estimate; further regularizing with the identity matrix to assure invertability, and then
        inverting the resulting matrix, to obtain the regularized precision matrix. This tensor is then saved in the corresponding
        dictionary for use later in infering of the query data points.
        """
        lambda_k_tau = (class_features.size(0) / (class_features.size(0) + 1))
        class_precision_matrices[c.item()] = torch.inverse(
            (lambda_k_tau * estimate_cov(class_features)) + ((1 - lambda_k_tau) * task_covariance_estimate) \
            + torch.eye(class_features.size(1), class_features.size(1)).cuda(0))
    return class_representations,class_precision_matrices

def mean_pooling(x):
    return torch.mean(x, dim=0, keepdim=True)

def estimate_cov(examples, rowvar=False, inplace=False):
    if examples.dim() > 2:
        raise ValueError('m has more than 2 dimensions')
    if examples.dim() < 2:
        examples = examples.view(1, -1)
    if not rowvar and examples.size(0) != 1:
        examples = examples.t()
    factor = 1.0 / (examples.size(1) - 1)
    if inplace:
        examples -= torch.mean(examples, dim=1, keepdim=True)
    else:
        examples = examples - torch.mean(examples, dim=1, keepdim=True)
    examples_t = examples.t()
    return factor * examples.matmul(examples_t).squeeze()


def MD_distance(support_feature, support_labels, query_features):
    NUM_SAMPLES=1
    class_representations, class_precision_matrices = build_class_reps_and_covariance_estimates(support_feature, support_labels)

    class_means = torch.stack(list(class_representations.values())).squeeze(1)
    class_precision_matrices = torch.stack(list(class_precision_matrices.values()))

    # grabbing the number of classes and query examples for easier use later in the function
    number_of_classes = class_means.size(0)
    number_of_targets = query_features.size(0)

    repeated_target = query_features.repeat(1, number_of_classes).view(-1, class_means.size(1))
    repeated_class_means = class_means.repeat(number_of_targets, 1)
    repeated_difference = (repeated_class_means - repeated_target)
    repeated_difference = repeated_difference.view(number_of_targets, number_of_classes,
                                                   repeated_difference.size(1)).permute(1, 0, 2)
    first_half = torch.matmul(repeated_difference, class_precision_matrices)
    sample_logits = torch.mul(first_half, repeated_difference).sum(dim=2).transpose(1, 0) * -1

    # return split_first_dim_linear(sample_logits, [NUM_SAMPLES, query_features.shape[0]])
    return sample_logits

class MMD_loss(nn.Module):
    def __init__(self, kernel_type='rbf', kernel_mul=2.0, kernel_num=5):
        super(MMD_loss, self).__init__()
        self.kernel_num = kernel_num
        self.kernel_mul = kernel_mul
        self.fix_sigma = None
        self.kernel_type = kernel_type

    def guassian_kernel(self, source, target, kernel_mul=2.0, kernel_num=5, fix_sigma=None):
        n_samples = int(source.size()[0]) + int(target.size()[0])
        total = torch.cat([source, target], dim=0)
        total0 = total.unsqueeze(0).expand(
            int(total.size(0)), int(total.size(0)), int(total.size(1)))
        total1 = total.unsqueeze(1).expand(
            int(total.size(0)), int(total.size(0)), int(total.size(1)))
        L2_distance = ((total0-total1)**2).sum(2)
        if fix_sigma:
            bandwidth = fix_sigma
        else:
            bandwidth = torch.sum(L2_distance.data) / (n_samples**2-n_samples)
        bandwidth /= kernel_mul ** (kernel_num // 2)
        bandwidth_list = [bandwidth * (kernel_mul**i)
                          for i in range(kernel_num)]
        kernel_val = [torch.exp(-L2_distance / bandwidth_temp)
                      for bandwidth_temp in bandwidth_list]
        return sum(kernel_val)

    def linear_mmd2(self, f_of_X, f_of_Y):
        loss = 0.0
        delta = f_of_X.float().mean(0) - f_of_Y.float().mean(0)
        loss = delta.dot(delta.T)
        return loss

    def forward(self, source, target):
        if self.kernel_type == 'linear':
            return self.linear_mmd2(source, target)
        elif self.kernel_type == 'rbf':
            batch_size = int(source.size()[0])
            kernels = self.guassian_kernel(
                source, target, kernel_mul=self.kernel_mul, kernel_num=self.kernel_num, fix_sigma=self.fix_sigma)
            with torch.no_grad():
                XX = torch.mean(kernels[:batch_size, :batch_size])
                YY = torch.mean(kernels[batch_size:, batch_size:])
                XY = torch.mean(kernels[:batch_size, batch_size:])
                YX = torch.mean(kernels[batch_size:, :batch_size])
                loss = torch.mean(XX + YY - XY - YX)
            torch.cuda.empty_cache()
            return loss


def DPAN_distance(support_features, support_labels, query_features, lambda_rep=0.1, gamma=0.3, tau=0.1):
    """
    基于动态原型自适应网络(DPAN)的距离计算方法
    严格适配输入维度: 
        support_features: [16, 400]
        support_labels: [16]
        query_features: [304, 400]
    返回:
        logits: [304, n_classes]
        rep_loss: 标量
    """
    device = support_features.device
    
    # 获取唯一类别和类别数
    classes, class_counts = torch.unique(support_labels, return_counts=True)
    n_classes = classes.size(0)
    
    # 1. 原型初始化
    prototypes = torch.zeros(n_classes, 400, device=device)
    for i, c in enumerate(classes):
        class_mask = (support_labels == c)
        class_features = support_features[class_mask]
        prototypes[i] = class_features.mean(dim=0)
    
    # 2. 特征空间变换（类内紧致性增强）
    # 创建支持标签到类索引的映射
    label_to_idx = {c.item(): i for i, c in enumerate(classes)}
    support_indices = torch.tensor([label_to_idx[c.item()] for c in support_labels], device=device)
    
    # 计算每个样本到其类原型的偏移
    prototypes_per_sample = prototypes[support_indices]
    support_offsets = support_features - prototypes_per_sample
    
    # 应用类内缩放因子
    intra_scale = 0.5 * torch.ones(n_classes, device=device)
    intra_scale_per_sample = intra_scale[support_indices]
    
    # 增强后的支持集特征
    enhanced_support = prototypes_per_sample + intra_scale_per_sample.unsqueeze(1) * support_offsets
    
    # 3. 查询引导原型自适应
    # 计算查询样本与初始原型的余弦相似度
    norm_prototypes = F.normalize(prototypes, p=2, dim=1)
    norm_query = F.normalize(query_features, p=2, dim=1)
    query_sim = torch.mm(norm_query, norm_prototypes.t())
    
    # 生成软标签权重
    query_weights = F.softmax(query_sim / tau, dim=1)
    
    # 更新原型：加权融合支持集和查询集
    adapted_prototypes = torch.zeros_like(prototypes)
    for i, c in enumerate(classes):
        # 支持集样本贡献
        class_mask = (support_labels == c)
        n_support_c = class_mask.sum().item()
        if n_support_c > 0:
            support_contrib = enhanced_support[class_mask].mean(dim=0)
        else:
            support_contrib = torch.zeros(400, device=device)
        
        # 查询集样本贡献（加权平均）
        query_weight_sum = query_weights[:, i].sum()
        if query_weight_sum > 1e-8:
            query_contrib = (query_weights[:, i] @ query_features) / query_weight_sum
        else:
            query_contrib = torch.zeros(400, device=device)
        
        # 平衡支持集和查询集的贡献
        adapted_prototypes[i] = (1 - gamma) * support_contrib + gamma * query_contrib
    
    # 4. 类间边界优化（排斥损失）
    if n_classes > 1:
        # 计算所有原型对之间的欧氏距离
        proto_dist = torch.cdist(adapted_prototypes, adapted_prototypes, p=2)
        
        # 创建掩码排除对角线
        mask = torch.eye(n_classes, device=device) == 0
        
        # 计算排斥损失（最小化类间相似度）
        valid_dists = proto_dist[mask]
        rep_loss = torch.sum(1.0 / (valid_dists + 1e-8)) / (n_classes * (n_classes - 1))
    else:
        rep_loss = torch.tensor(0.0, device=device)
    
    # 5. 计算马氏距离 =============================================================
    # 计算全局协方差矩阵（使用所有支持集样本）
    n_support = support_features.size(0)
    mean_support = torch.mean(support_features, dim=0)
    
    # 计算协方差矩阵
    cov = torch.mm((support_features - mean_support).t(), support_features - mean_support) / (n_support - 1)
    
    # 正则化协方差矩阵（防止奇异）
    reg = 0.01 * torch.eye(cov.size(0), device=device)
    cov_reg = cov + reg
    
    # 计算协方差矩阵的逆
    try:
        inv_cov = torch.inverse(cov_reg)
    except:
        # 如果求逆失败，使用单位矩阵作为回退
        inv_cov = torch.eye(cov.size(0), device=device)
    
    # 计算查询样本与原型之间的马氏距离
    dists = []
    for i in range(n_classes):
        # 计算查询特征与原型i的差值
        diff = query_features - adapted_prototypes[i]
        # 计算马氏距离：sqrt((x - μ)^T Σ^{-1} (x - μ))
        mahalanobis = torch.sqrt(torch.sum(diff @ inv_cov * diff, dim=1))
        dists.append(mahalanobis)
    
    # 组合所有距离
    dists = torch.stack(dists, dim=1)
    logits = -dists
    # ============================================================================
    
    return logits, rep_loss



def count_parameters(model):
    """统计模型参数量"""
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total_params, trainable_params

# run 10 times
nDataSet =5 #5
acc = np.zeros([nDataSet, 1])
A = np.zeros([nDataSet, CLASS_NUM])
k = np.zeros([nDataSet, 1])
best_predict_all = []
best_acc_all = 0.0
best_G,best_RandPerm,best_Row, best_Column,best_nTrain = None,None,None,None,None


# seeds = [1236, 1330, 1235, 1233, 1229]
seeds = [1236, 1330, 1337, 1233, 1229]
for iDataSet in range(nDataSet):
    # load target domain data for training and testing
    np.random.seed(seeds[iDataSet])
    train_loader, test_loader, target_da_metatrain_data, target_loader,G,RandPerm,Row, Column,nTrain = get_target_dataset(
        Data_Band_Scaler=Data_Band_Scaler, GroundTruth=GroundTruth,class_num=TEST_CLASS_NUM, shot_num_per_class=TEST_LSAMPLE_NUM_PER_CLASS,HalfWidth=4)
    # model
    feature_encoder = HyperCLR() 

    feature_encoder.apply(weights_init)

    feature_encoder.cuda()

    # 统计并打印各模型参数量
    print("\n模型参数量统计:")
    total_params_all = 0
    for name, model in zip(
        ["Feature Encoder"], 
        [feature_encoder]
    ):
        total_params, trainable_params = count_parameters(model)
        print(f"{name} - 总参数: {total_params:,} | 可训练参数: {trainable_params:,}")
        total_params_all += total_params
    print(f"模型总参数量: {total_params_all:,}\n")


    feature_encoder.train()

    # optimizer
    feature_encoder_optim = torch.optim.Adam(feature_encoder.parameters(), lr=args.learning_rate)

    print("Training...")

    last_accuracy = 0.0
    best_episdoe = 0
    train_loss = []
    test_acc = []
    running_D_loss, running_F_loss = 0.0, 0.0
    running_label_loss = 0
    total_hit, total_num = 0.0, 0.0
    test_acc_list = []

    target_iter = iter(target_loader)
    len_dataloader = len(target_loader)
    train_start = time.time()
    for episode in range(600):  # EPISODE = 2000
        # get domain adaptation data from  source domain and target domain

        try:
            target_data, target_label = next(target_iter)
        except Exception as err:
            target_iter = iter(target_loader)
            target_data, target_label = next(target_iter)


        # target domain few-shot + domain adaptation
        '''Few-shot classification for target domain data set'''
        # get few-shot classification samples
        task = utils.Task(target_da_metatrain_data, TEST_CLASS_NUM, SHOT_NUM_PER_CLASS, QUERY_NUM_PER_CLASS)  # 5， 1，15
        support_dataloader = utils.get_HBKC_data_loader(task, num_per_class=SHOT_NUM_PER_CLASS, split="train", shuffle=False)
        query_dataloader = utils.get_HBKC_data_loader(task, num_per_class=QUERY_NUM_PER_CLASS, split="test", shuffle=True)

        # sample datas
        supports, support_labels = next(iter(support_dataloader))  # (5, 100, 9, 9)
        querys, query_labels = next(iter(query_dataloader))  # querys 304,200,9,9
        
        
        # calculate features
        support_features = feature_encoder(supports.cuda())  # torch.Size([409, 32, 7, 3, 3])
        query_features = feature_encoder(querys.cuda())  # query_features([304,400])

        # print(support_features.shape) # 16,400
        # print(support_labels.shape) # 16
        # print(query_features.shape) # 304,400


        logits, rep_loss = DPAN_distance(support_features, support_labels, query_features)
        f_loss = crossEntropy(logits, query_labels.long().cuda())
        # 总损失（分类损失 + 排斥损失）
        lambda_rep = 0.1  # 排斥损失权重
        loss = f_loss + lambda_rep * rep_loss


        # Update parameters
        feature_encoder.zero_grad()
        
        loss.backward()

        feature_encoder_optim.step()

        # domain_classifier_optim.step()

        total_hit += torch.sum(torch.argmax(logits, dim=1).cpu() == query_labels).item()
        total_num += querys.shape[0]

        if (episode + 1) % 10 == 0:  # display
            train_loss.append(loss.item())
            print('episode {:>3d}:  , fsl loss: {:6.4f}, acc {:6.4f}, loss: {:6.4f}'.format(episode + 1, \
                                                                                                                
                                                                                                                f_loss.item(),
                                                                                                                total_hit / total_num,
                                                                                                                loss.item()))

        if (episode + 1) % 20 == 0 or episode == 0:
            # test
            print("Testing ...")
            train_end = time.time()
            feature_encoder.eval()
            total_rewards = 0
            counter = 0
            accuracies = []
            predict = np.array([], dtype=np.int64)
            labels = np.array([], dtype=np.int64)

            train_datas, train_labels = next(iter(train_loader))  # 80,200,9,9    #80
            train_features = feature_encoder(Variable(train_datas).to(GPU))  # 80,768

            max_value = train_features.max()
            min_value = train_features.min()
            print(max_value.item())
            print(min_value.item())
            train_features = (train_features - min_value) * 1.0 / (max_value - min_value)


            KNN_classifier = KNeighborsClassifier(n_neighbors=1)
            KNN_classifier.fit(train_features.cpu().detach().numpy(), train_labels)

            test_labels_all, feature_emb = [], []
            for test_datas, test_labels in test_loader:
                batch_size = test_labels.shape[0]
                test_features = feature_encoder(Variable(test_datas).to(GPU))

                feature_emb.append(test_features.cpu().detach().numpy())
                test_features = (test_features - min_value) * 1.0 / (max_value - min_value)

                predict_labels = KNN_classifier.predict(test_features.cpu().detach().numpy())
                test_labels = test_labels.numpy()
                test_labels_all.append(test_labels)

                rewards = [1 if predict_labels[j] == test_labels[j] else 0 for j in range(batch_size)]

                total_rewards += np.sum(rewards)
                counter += batch_size

                predict = np.append(predict, predict_labels)
                labels = np.append(labels, test_labels)

                accuracy = total_rewards / 1.0 / counter  #
                accuracies.append(accuracy)

            test_accuracy = 100. * total_rewards / len(list(test_loader.dataset))

            print('\t\tAccuracy: {}/{} ({:.2f}%)\n'.format(total_rewards, len(list(test_loader.dataset)),
                                                            100. * total_rewards / len(list(test_loader.dataset))))
            print('seeds:', seeds[iDataSet])
            test_end = time.time()

            # Training mode
            feature_encoder.train()
            if test_accuracy > last_accuracy:
                # save networks
                torch.save(feature_encoder.state_dict(),str("checkpoints/DFSL_feature_encoder_" + "IP_" +str(iDataSet) +"iter_" + str(TEST_LSAMPLE_NUM_PER_CLASS) +"shot.pkl"))
                print("save networks for episode:",episode+1)
                last_accuracy = test_accuracy
                best_episdoe = episode

                acc[iDataSet] = 100. * total_rewards / len(test_loader.dataset)
                OA = acc
                C = metrics.confusion_matrix(labels, predict)
                A[iDataSet, :] = np.diag(C) / np.sum(C, 1, dtype=np.float64)

                k[iDataSet] = metrics.cohen_kappa_score(labels, predict)

            print('best episode:[{}], best accuracy={}'.format(best_episdoe + 1, last_accuracy))

    if test_accuracy > best_acc_all:
        best_predict_all = predict
        best_G,best_RandPerm,best_Row, best_Column,best_nTrain = G, RandPerm, Row, Column, nTrain
    print('iter:{} best episode:[{}], best accuracy={}'.format(iDataSet, best_episdoe + 1, last_accuracy))
    print('***********************************************************************************')

AA = np.mean(A, 1)

AAMean = np.mean(AA,0)
AAStd = np.std(AA)

AMean = np.mean(A, 0)
AStd = np.std(A, 0)

OAMean = np.mean(acc)
OAStd = np.std(acc)

kMean = np.mean(k)
kStd = np.std(k)
print ("train time per DataSet(s): " + "{:.5f}".format(train_end-train_start))
print("test time per DataSet(s): " + "{:.5f}".format(test_end-train_end))
print ("average OA: " + "{:.2f}".format( OAMean) + " +- " + "{:.2f}".format( OAStd))
print ("average AA: " + "{:.2f}".format(100 * AAMean) + " +- " + "{:.2f}".format(100 * AAStd))
print ("average kappa: " + "{:.4f}".format(100 *kMean) + " +- " + "{:.4f}".format(100 *kStd))
print ("accuracy for each class: ")
for i in range(CLASS_NUM):
    print ("Class " + str(i) + ": " + "{:.2f}".format(100 * AMean[i]) + " +- " + "{:.2f}".format(100 * AStd[i]))


best_iDataset = 0
for i in range(len(acc)):
    print('{}:{}'.format(i, acc[i]))
    if acc[i] > acc[best_iDataset]:
        best_iDataset = i
print('best acc all={}'.format(acc[best_iDataset]))

#################classification map################################

for i in range(len(best_predict_all)):  # predict ndarray <class 'tuple'>: (9729,)
    best_G[best_Row[best_RandPerm[best_nTrain + i]]][best_Column[best_RandPerm[best_nTrain + i]]] = best_predict_all[i] + 1

hsi_pic = np.zeros((best_G.shape[0], best_G.shape[1], 3))
for i in range(best_G.shape[0]):
    for j in range(best_G.shape[1]):
        if best_G[i][j] == 0:
            hsi_pic[i, j, :] = [0, 0, 0]
        if best_G[i][j] == 1:
            hsi_pic[i, j, :] = [0, 0, 1]
        if best_G[i][j] == 2:
            hsi_pic[i, j, :] = [0, 1, 0]
        if best_G[i][j] == 3:
            hsi_pic[i, j, :] = [0, 1, 1]
        if best_G[i][j] == 4:
            hsi_pic[i, j, :] = [1, 0, 0]
        if best_G[i][j] == 5:
            hsi_pic[i, j, :] = [1, 0, 1]
        if best_G[i][j] == 6:
            hsi_pic[i, j, :] = [1, 1, 0]
        if best_G[i][j] == 7:
            hsi_pic[i, j, :] = [0.5, 0.5, 1]
        if best_G[i][j] == 8:
            hsi_pic[i, j, :] = [0.65, 0.35, 1]
        if best_G[i][j] == 9:
            hsi_pic[i, j, :] = [0.75, 0.5, 0.75]
        if best_G[i][j] == 10:
            hsi_pic[i, j, :] = [0.75, 1, 0.5]
        if best_G[i][j] == 11:
            hsi_pic[i, j, :] = [0.5, 1, 0.65]
        if best_G[i][j] == 12:
            hsi_pic[i, j, :] = [0.65, 0.65, 0]
        if best_G[i][j] == 13:
            hsi_pic[i, j, :] = [0.75, 1, 0.65]
        if best_G[i][j] == 14:
            hsi_pic[i, j, :] = [0, 0, 0.5]
        if best_G[i][j] == 15:
            hsi_pic[i, j, :] = [0, 1, 0.75]
        if best_G[i][j] == 16:
            hsi_pic[i, j, :] = [0.5, 0.75, 1]

utils.classification_map(hsi_pic[4:-4, 4:-4, :], best_G[4:-4, 4:-4], 24,  "/code/DMCM-main/classificationMap/IP_new_mmd{}shot.svg".format(TEST_LSAMPLE_NUM_PER_CLASS))