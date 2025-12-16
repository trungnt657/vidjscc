from turtle import forward
import torch.nn as nn
import torch
from torch.nn.modules.linear import Identity
from network.architecture import *
import math
import torch.nn.functional as F
from network.ESA import ESALayer

class ESAFusion3(nn.Module):
    def __init__(self, opts):
        super().__init__()
        self.opts = opts
        self.conv1 = get_conv2d_layer(in_c=3, out_c=32, k=3, s=1, p=1)
        self.conv2 = get_conv2d_layer(in_c=3, out_c=32, k=3, s=1, p=1)
        self.conv3 = get_conv2d_layer(in_c=3, out_c=32, k=3, s=1, p=1)
        self.esa_layer = ESALayer(n_feats=32*3)
        self.re_map_layer = get_conv2d_layer(in_c=32*3, out_c=32, k=1, s=1, p=0)
        self.weight_layer = get_conv2d_layer(in_c=32, out_c=3*3, k=1, s=1, p=0)
        self.leaky_relu = nn.LeakyReLU(0.2, inplace=True)
        self.softmax = nn.Softmax(dim=1)
    
    def make_weights(self, weights):
        w1 = weights[:, 0:3, :, :]
        w2 = weights[:, 3:6, :, :]
        w3 = weights[:, 6:9, :, :]
        R = torch.cat((w1[:, 0:1, :, :], w2[:, 0:1, :, :], w3[:, 0:1, :, :]), dim=1)
        G = torch.cat((w1[:, 1:2, :, :], w2[:, 1:2, :, :], w3[:, 1:2, :, :]), dim=1)
        B = torch.cat((w1[:, 2:3, :, :], w2[:, 2:3, :, :], w3[:, 2:3, :, :]), dim=1)
        R_softmax = self.softmax(R)
        G_softmax = self.softmax(G)
        B_softmax = self.softmax(B)
        re_w1 = torch.cat((R_softmax[:, 0:1, :, :], G_softmax[:, 0:1, :, :], B_softmax[:, 0:1, :, :]), dim=1)
        re_w2 = torch.cat((R_softmax[:, 1:2, :, :], G_softmax[:, 1:2, :, :], B_softmax[:, 1:2, :, :]), dim=1)
        re_w3 = torch.cat((R_softmax[:, 2:3, :, :], G_softmax[:, 2:3, :, :], B_softmax[:, 2:3, :, :]), dim=1)
        #print((re_w1[:, 0:1, :, :]+re_w2[:, 0:1, :, :]+re_w3[:, 0:1, :, :]).mean())
        #print((re_w1[:, 1:2, :, :]+re_w2[:, 1:2, :, :]+re_w3[:, 1:2, :, :]).mean())
        #print((re_w1[:, 2:3, :, :]+re_w2[:, 2:3, :, :]+re_w3[:, 2:3, :, :]).mean())
        re_weights = torch.cat((re_w1, re_w2, re_w3), dim=1)
        return re_weights
    
    def forward(self, results_list, High_L, return_weights=False):
        enhance_1 = results_list[0]
        enhance_2 = results_list[1]
        enhance_3 = results_list[2]
        feat_1 = self.leaky_relu(self.conv1(enhance_1))
        feat_2 = self.leaky_relu(self.conv2(enhance_2))
        feat_3 = self.leaky_relu(self.conv3(enhance_3))
        feat_cat = torch.cat((feat_1, feat_2, feat_3), dim=1)
        feat_fusion = self.esa_layer(feat_cat, feat_cat)
        feat = self.leaky_relu(self.re_map_layer(feat_fusion))
        weights = self.weight_layer(feat)
        weights = self.make_weights(weights)
        R_enhance =  enhance_1*weights[:, 0:3, :, :] + \
                     enhance_2*weights[:, 3:6, :, :] + \
                     enhance_3*weights[:, 6:9, :, :]
        fusion_img = R_enhance * High_L
        if return_weights:
            return fusion_img, R_enhance, weights
        else:
            return fusion_img, R_enhance