# -*- coding: utf-8 -*-
# Author: Xiaoyu Liu
"""Construct region adjacency graphs and compare instance features."""

import numpy as np
import torch
import torch.nn.functional as F


def adjacent_edge(segments):
    '''
    segments: zxhxw
    '''
    segments = segments.cpu().squeeze().numpy()
    edge = []

    vs_right = np.vstack([segments[:,:-1].ravel(), segments[:,1:].ravel()])
    vs_below = np.vstack([segments[:-1,:].ravel(), segments[1:,:].ravel()])
    vs_in = np.vstack([segments[:-1,:,:].ravel(), segments[1:,:,:].ravel()])
    bneighbors = np.unique(np.hstack([vs_right, vs_below,vs_in]), axis=1)

    # Adjacency loops
    for i in range(bneighbors.shape[1]):
        # if bneighbors[0, i]<bneighbors[1, i] and bneighbors[0, i]>0:
        if bneighbors[0, i]<bneighbors[1, i]:
            edge.append((int(bneighbors[0, i].item()), int(bneighbors[1, i].item())))
    return edge


def construct_graph(target_ins,emb_list,if_adjacent=False):
    "target_ins: Bx1xZxHxW"
    "embedding: list[BxCxZxHxW]"
    h_list = [] #[[HxC,Hxc....layers],[HxC,Hxc....layers],[HxC,Hxc....layers]...batches]
    edge_list = [] #[[edge_list,edge_list....layers],[edge_list,edge_list....layers],[edge_list,edge_list....layers]...batches]
    for batch in range(target_ins.shape[0]):
        h_list_b = []
        edge_list_b = []
        for emb in emb_list:
            target_ins_b = target_ins[batch]
            emb_b = emb[batch]
            if target_ins_b.shape[-3:] != emb_b.shape[-3:]: #C,Z,H,W
                target_ins_b = F.interpolate(target_ins_b.unsqueeze(0).float(), emb_b.unsqueeze(0).shape[-3:], mode='nearest').squeeze(0)
            if if_adjacent:
                edge = adjacent_edge(target_ins_b) #including background
                edge_list_b.append(edge)
            else:
                edge_list_b.append([(0,0)])

            ins_list = list(torch.unique(target_ins_b))
            # ins_list.remove(0)
            ins_list.sort()
            h = torch.cat([torch.mean(emb_b[:,torch.tensor(target_ins_b[0])==id],dim=1).unsqueeze(0) for id in ins_list])
            h_list_b.append(h)
        h_list.append(h_list_b)
        edge_list.append(edge_list_b)

    return h_list,edge_list

def calculate_self_node_similarity(X,Adj,max_id_list_list,if_remove_back=True,delta=1.5):
    "List: X: NxF"
    "List: Adj: NxN"
    loss_all = 0

    for x,adj,max_id_list in zip(X,Adj,max_id_list_list):
        if if_remove_back:
            adj[0, :] = 0
            adj[:, 0] = 0
            for origin in max_id_list[:-1]:
                adj[origin, :] = 0
                adj[:, origin] = 0

        #L2 norm
        x_i = x.unsqueeze(1)  # Nx1xf
        x_j = torch.transpose(x_i, 0, 1)  # 1xNxf
        x_ij = x_i - x_j  # NxNxf
        x_ij = x_ij.float()

        ori_shape = x_ij.shape
        x_ij = torch.reshape(x_ij,(-1,ori_shape[-1])) #(NxN)xf
        x_ij = torch.norm(x_ij,dim=1)

        x_ij = x_ij.reshape(ori_shape[:-1]) # NxN
        x_ij = x_ij * adj.float()  # NxN   #x_ij.max()=1.2
        x_ij = F.relu((2*delta - x_ij)* adj.float()) ** 2 #x_ij.max()=9
        loss = torch.sum(x_ij)/torch.sum(adj==1)
        loss = loss/len(max_id_list)
        loss_all +=loss

    print('node_sim_loss: ',loss_all)
    return loss_all

def calculate_node_similarity(x,adj,if_neighbor=False):
    x_i = x.unsqueeze(1)  # Nx1xf
    x_j = torch.transpose(x_i, 0, 1)  # 1xNxf
    x_ij = x_i - x_j  # NxNxf
    x_ij = x_ij.float()

    ori_shape = x_ij.shape
    x_ij = torch.reshape(x_ij, (-1, ori_shape[-1]))  # (NxN)xf
    x_ij = torch.norm(x_ij, dim=1)

    x_ij = x_ij.reshape(ori_shape[:-1])  # NxN


    if if_neighbor:
        x_ij = x_ij * adj.float()  # NxN   #x_ij.max()=1.2
    else:
        x_ij = x_ij # NxN   #x_ij.max()=1.2
    return x_ij


def calculate_node_similarity_delta(x,adj,if_neighbor=False,delta=1.5):
    x_i = x.unsqueeze(1)  # Nx1xf
    x_j = torch.transpose(x_i, 0, 1)  # 1xNxf
    x_ij = x_i - x_j  # NxNxf
    x_ij = x_ij.float()

    ori_shape = x_ij.shape
    x_ij = torch.reshape(x_ij, (-1, ori_shape[-1]))  # (NxN)xf
    x_ij = torch.norm(x_ij, dim=1)

    x_ij = x_ij.reshape(ori_shape[:-1])  # NxN

    x_ij = (2 * delta - x_ij) / (2 * delta)
    x_ij = torch.clamp(x_ij, min=0) ** 2
    if if_neighbor:
        x_ij = x_ij * adj.float()  # NxN   #x_ij.max()=1.2
    else:
        x_ij = x_ij # NxN   #x_ij.max()=1.2


    return x_ij

def calculate_node_discrepancy(x,adj,if_neighbor=False):
    x_i = x.unsqueeze(1)  # Nx1xf
    x_j = torch.transpose(x_i, 0, 1)  # 1xNxf
    x_ij = x_i - x_j  # NxNxf
    x_ij = x_ij.float()

    if if_neighbor:
        x_ij = x_ij * adj.unsqueeze(2).float() # NxNxf
    else:
        x_ij = x_ij # NxNxf
    return x_ij


def calculate_mutual_node_similarity(h_list_T,h_list,edge_list,if_node=False,if_edge_discrepancy=False,if_edge_relation=False,if_neighbor=False,node_weight=1,edge_weight=1):
    "List: h_list_T: #[[NxC,Nxc....layers],[NxC,Nxc....layers],[NxC,Hxc....layers]...batches]"
    "List: edge_list: #[[edge_list,edge_list....layers],[edge_list,edge_list....layers],[edge_list,edge_list....layers]...batches]"
    loss_all = 0
    loss_node_all = 0
    loss_edge_all = 0

    for h_list_T_b,h_list_b,edge_list_b in zip(h_list_T,h_list,edge_list):
        for x_T,x_S,edge in zip(h_list_T_b,h_list_b,edge_list_b):

            "tensor: X: NxF"
            "List: edge: [(1,2),(2,3)....]]"
            N = x_T.shape[0]
            adj = torch.zeros((N,N)).cuda()

            if if_neighbor:
                for (i,j) in edge:
                    if i>0:
                        adj[i-1,j-1] = 1
                        adj[i-1,j-1] = 1

            if if_node:
                dis_T_S = torch.norm(x_T-x_S, dim=1)
                loss_node = torch.mean(dis_T_S) * node_weight
                loss_all += loss_node
                loss_node_all += loss_node
            if if_edge_relation:
                #L2 norm
                edge_T = calculate_node_similarity_cos(x_T,adj,if_neighbor)# NxN
                edge_S = calculate_node_similarity_cos(x_S,adj,if_neighbor)# NxN
                
                if if_neighbor:
                    loss_edge = torch.sum(torch.abs(edge_T-edge_S)**2)/torch.sum(adj == 1)*edge_weight
                else:
                    loss_edge = torch.sum(torch.abs(edge_T - edge_S)**2) / (x_T.shape[0])/ (x_T.shape[0])*edge_weight
                # loss_edge = torch.sum(torch.abs(edge_T - edge_S)) / torch.sum(adj == 1)
                loss_all += loss_edge
                loss_edge_all += loss_edge

            if if_edge_discrepancy:  #False
                #L2 norm
                edge_T = calculate_node_discrepancy(x_T,adj,if_neighbor)# NxNxF
                edge_S = calculate_node_discrepancy(x_S,adj,if_neighbor)# NxNxF
                edge_discrepancy = edge_T-edge_S # NxNxF
                ori_shape = edge_discrepancy.shape
                edge_discrepancy = torch.reshape(edge_discrepancy, (-1, ori_shape[-1]))  # (NxN)xF
                edge_discrepancy = torch.norm(edge_discrepancy, dim=1)
                edge_discrepancy = edge_discrepancy.reshape(ori_shape[:-1])  # NxN
                # loss_edge = torch.sum(edge_discrepancy) / torch.sum(adj == 1)
                if if_neighbor:
                    loss_edge = torch.sum(edge_discrepancy)/torch.sum(adj == 1)
                else:
                    loss_edge = torch.sum(edge_discrepancy) / (x_T.shape[0])/ (x_T.shape[0])

                loss_all += loss_edge
                loss_edge_all += loss_edge

    return loss_all/len(h_list_T), loss_node_all/len(h_list_T), loss_edge_all/len(h_list_T)

def L2(f_):
    return (((f_**2).sum(dim=1))**0.5).reshape(f_.shape[0],1) + 1e-8
def similarity(feat):
    feat = feat.float() #NxF
    tmp = L2(feat).detach() #Nx1
    feat = feat/tmp #(N,F) normalize
    return torch.einsum('ic,jc->ij', [feat, feat]) #N,N

def sim_dis_compute(f_S, f_T):#NxF
    sim_err = ((similarity(f_T) - similarity(f_S))**2)/((f_T.shape[0]*f_T.shape[0])**2)
    sim_dis = sim_err.sum()
    return sim_dis


def calculate_node_similarity_cos(x,adj,if_neighbor=False):
    '''
    x:NXF

    '''
    x_ij = similarity(x)# NxN

    if if_neighbor:
        x_ij = x_ij * adj.float()  # NxN   #x_ij.max()=1.2
    else:
        x_ij = x_ij # NxN   #x_ij.max()=1.2
    return x_ij

def calculate_node_discrepancy_cos(x,adj,if_neighbor=False):
    x_i = x.unsqueeze(1)  # Nx1xf
    x_j = torch.transpose(x_i, 0, 1)  # 1xNxf
    x_ij = x_i - x_j  # NxNxf
    x_ij = x_ij.float()

    if if_neighbor:
        x_ij = x_ij * adj.unsqueeze(2).float() # NxNxf
    else:
        x_ij = x_ij # NxNxf
    return x_ij

def calculate_mutual_node_similarity_cos(h_list_T,h_list,edge_list,if_node=False,if_edge_discrepancy=False,if_edge_relation=False,if_neighbor=True):
    "List: h_list_T: #[[NxC,Nxc....layers],[NxC,Nxc....layers],[NxC,Hxc....layers]...batches]"
    "List: edge_list: #[[edge_list,edge_list....layers],[edge_list,edge_list....layers],[edge_list,edge_list....layers]...batches]"
    loss_all = 0

    for h_list_T_b,h_list_b,edge_list_b in zip(h_list_T,h_list,edge_list):
        for x_T,x_S,edge in zip(h_list_T_b,h_list_b,edge_list_b):

            "tensor: X: NxF"
            "List: edge: [(1,2),(2,3)....]]"
            N = x_T.shape[0]
            adj = torch.zeros((N,N)).cuda()

            if if_neighbor:
                for (i,j) in edge:
                    adj[i,j] = 1
                    adj[i,j] = 1

            if if_node:
                x_T = x_T.float()  # NxF
                x_S = x_S.float()  # NxF

                tmp_x_T = L2(x_T)  # Nx1
                x_T = x_T / tmp_x_T  # (N,F) normalize
                tmp_x_S = L2(x_S)  # Nx1
                x_S = x_S / tmp_x_S  # (N,F) normalize

                loss_node = torch.einsum('ic,ic->i', [x_T, x_S])  # N
                loss_node = (loss_node+1)/2
                loss_node = torch.mean(loss_node)
                loss_all += loss_node
            if if_edge_relation:
                #L2 norm
                edge_T = calculate_node_similarity_cos(x_T,adj,if_neighbor)# NxN
                edge_S = calculate_node_similarity_cos(x_S,adj,if_neighbor)# NxN
                if if_neighbor:
                    loss_edge = torch.sum((edge_T-edge_S)**2)/torch.sum(adj == 1)+1e-6
                    # loss_edge = torch.sum(torch.abs(edge_T - edge_S))/torch.sum(adj == 1)
                else:
                    # loss_edge = torch.sum(torch.abs(edge_T - edge_S)) / (x_T.shape[0]) / (x_T.shape[0])
                    loss_edge = torch.sum((edge_T - edge_S)**2) / (x_T.shape[0])/ (x_T.shape[0])+1e-6
                # loss_edge = torch.sum(torch.abs(edge_T - edge_S)) / torch.sum(adj == 1)
                loss_all += loss_edge

            if if_edge_discrepancy:
                #L2 norm
                edge_T = calculate_node_discrepancy_cos(x_T,adj,if_neighbor)# NxNxF
                edge_S = calculate_node_discrepancy_cos(x_S,adj,if_neighbor)# NxNxF
                edge_discrepancy = edge_T-edge_S # NxNxF
                ori_shape = edge_discrepancy.shape
                edge_discrepancy = torch.reshape(edge_discrepancy, (-1, ori_shape[-1]))  # (NxN)xF
                edge_discrepancy = torch.norm(edge_discrepancy, dim=1)
                edge_discrepancy = edge_discrepancy.reshape(ori_shape[:-1])  # NxN
                # loss_edge = torch.sum(edge_discrepancy) / torch.sum(adj == 1)
                if if_neighbor:
                    loss_edge = torch.sum(edge_discrepancy)/torch.sum(adj == 1)
                else:
                    loss_edge = torch.sum(edge_discrepancy) / (x_T.shape[0])/ (x_T.shape[0])

                loss_all += loss_edge
    return loss_all/len(h_list_T)


def calculate_mutual_node_similarity_cos2(h_list_T,h_list,edge_list,if_node=False,if_edge_discrepancy=False,if_edge_relation=False,if_neighbor=True):
    "List: h_list_T: #[[NxC,Nxc....layers],[NxC,Nxc....layers],[NxC,Hxc....layers]...batches]"
    "List: edge_list: #[[edge_list,edge_list....layers],[edge_list,edge_list....layers],[edge_list,edge_list....layers]...batches]"
    loss_all = 0

    for h_list_T_b,h_list_b,edge_list_b in zip(h_list_T,h_list,edge_list):
        for x_T,x_S,edge in zip(h_list_T_b,h_list_b,edge_list_b):

            "tensor: X: NxF"
            "List: edge: [(1,2),(2,3)....]]"
            N = x_T.shape[0]
            adj = torch.zeros((N,N)).cuda()

            if if_neighbor:
                for (i,j) in edge:
                    adj[i,j] = 1
                    adj[i,j] = 1

            if if_node:
                x_T = x_T.float()  # NxF
                x_S = x_S.float()  # NxF

                dis_T_S = torch.norm(x_T-x_S, dim=1)
                loss_node = torch.mean(dis_T_S)
                loss_all += loss_node
            
            if if_edge_relation:
                #L2 norm
                edge_T = calculate_node_similarity_cos(x_T,adj,if_neighbor)# NxN
                edge_S = calculate_node_similarity_cos(x_S,adj,if_neighbor)# NxN
                if if_neighbor:
                    # loss_edge = torch.sum((edge_T-edge_S)**2)/torch.sum(adj == 1)
                    loss_edge = torch.sum(torch.abs(edge_T - edge_S))/torch.sum(adj == 1)
                else:
                    loss_edge = torch.sum(torch.abs(edge_T - edge_S)) / (x_T.shape[0]) / (x_T.shape[0])
                    # loss_edge = torch.sum((edge_T - edge_S)**2) / (x_T.shape[0])/ (x_T.shape[0])
                # loss_edge = torch.sum(torch.abs(edge_T - edge_S)) / torch.sum(adj == 1)
                loss_all += loss_edge

            if if_edge_discrepancy:
                #L2 norm
                edge_T = calculate_node_discrepancy_cos(x_T,adj,if_neighbor)# NxNxF
                edge_S = calculate_node_discrepancy_cos(x_S,adj,if_neighbor)# NxNxF
                edge_discrepancy = edge_T-edge_S # NxNxF
                ori_shape = edge_discrepancy.shape
                edge_discrepancy = torch.reshape(edge_discrepancy, (-1, ori_shape[-1]))  # (NxN)xF
                edge_discrepancy = torch.norm(edge_discrepancy, dim=1)
                edge_discrepancy = edge_discrepancy.reshape(ori_shape[:-1])  # NxN
                # loss_edge = torch.sum(edge_discrepancy) / torch.sum(adj == 1)
                if if_neighbor:
                    loss_edge = torch.sum(edge_discrepancy)/torch.sum(adj == 1)
                else:
                    loss_edge = torch.sum(edge_discrepancy) / (x_T.shape[0])/ (x_T.shape[0])

                loss_all += loss_edge
    return loss_all/len(h_list_T)
