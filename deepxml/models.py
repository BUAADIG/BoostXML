#!/usr/bin/env python3
# -*- coding: utf-8
"""
Created on 2018/12/9
@author yrh

"""
import sys
import time
import os
import numpy as np
import torch
import torch.nn as nn
from collections import deque
from torch.utils.data import DataLoader
from tqdm import tqdm
from logzero import logger, logfile
from typing import Optional, Mapping, Tuple

from deepxml.evaluation import get_p_5, get_n_5
from deepxml.modules import *
from deepxml.optimizers import *

__all__ = ['Model', 'XMLModel']


class Model(object):
    """

    """
    def __init__(self, network, model_path, pretrain_model_path=None, gradient_clip_value=5.0, device_id=0, **kwargs):
        self.device_id = device_id
        self.model = nn.DataParallel(network(**kwargs).cuda(), device_ids=[device_id])
        self.loss_f1 = nn.MSELoss(reduction='none')
        self.loss_f2 = nn.BCEWithLogitsLoss()
        self.model_path, self.state = model_path, {}
        self.pretrain_model_path = pretrain_model_path
        os.makedirs(os.path.split(self.model_path)[0], exist_ok=True)
        self.gradient_clip_value, self.gradient_norm_queue_base, self.gradient_norm_queue_cs = gradient_clip_value, deque([np.inf], maxlen=5), deque([np.inf], maxlen=5)
        self.optimizer_base = None
        self.optimizer_cs = None

    def train_base_step(self, base_mlp, train_x: torch.Tensor, train_y: torch.Tensor, stage):
        self.optimizer_base.zero_grad()
        base_mlp.train()
        train_y = train_y * 2.0 - 1.0
        train_y = train_y.view(-1, 1)
        
        attn_out, middle_feat, out = self.model(train_x, with_grad=False)

        # if not isinstance(out, float):
        #     out = torch.clamp(out, max=10.0, min=-10.0)

        h = 1/((1 + torch.exp(train_y * out)) * (1 + torch.exp(-train_y * out)))
        grad_direction = train_y * (1.0 + torch.exp(-train_y * out))
        _, out = base_mlp(attn_out, middle_feat)
        loss = self.loss_f1(self.model.module.mlp_ensemble.boost_rate[stage] * out, grad_direction)  # T
        loss = loss * h
        loss = loss.mean()
        loss.backward()
        # self.clip_gradient_base(base_mlp)
        self.optimizer_base.step(closure=None)

        return loss.item()

    def train_cs_step(self, train_x: torch.Tensor, train_y: torch.Tensor):
        self.optimizer_cs.zero_grad()
        self.model.train()
        train_y = train_y.view(-1, 1)

        out = self.model(train_x, with_grad=True)
        loss = self.loss_f2(out, train_y)  # T
        loss.backward()
        self.clip_gradient_cs()
        self.optimizer_cs.step(closure=None)

        return loss.item()

    def predict_step(self, data_x: torch.Tensor, k: int):
        self.model.eval()
        with torch.no_grad():
            prediction = self.model(data_x)
            prediction = prediction.view(data_x.shape[0], -1)
            scores, labels = torch.topk(prediction, k)
            return torch.sigmoid(scores).cpu(), labels.cpu()

    def get_optimizer_base(self, base_model, lr, **kwargs):
        self.optimizer_base = DenseSparseAdam(base_model.parameters(), lr=lr, **kwargs)

    def get_optimizer_cs(self, lr, **kwargs):
        self.optimizer_cs = DenseSparseAdam(self.model.parameters(), lr=lr, **kwargs)

    def train(self, train_loader: DataLoader, valid_loader: DataLoader, opt_params: Optional[Mapping] = None,
              nb_epoch=100, step=100, k=5, lr=1e-3, early=5000, verbose=True, swa_warmup=None, **kwargs):
        global_step, best_n5, e = 0, 0.0, 0
        self.load_model_fromXML()

        for epoch_idx in range(0, nb_epoch):
            if epoch_idx == swa_warmup:
                self.swa_init()

            base_mlp = self.model.module.base_mlp_func.get_model(epoch_idx, self.model.module.dim_in, self.model.module.linear_size)
            base_mlp.cuda()
            self.get_optimizer_base(base_mlp, lr, **({} if opt_params is None else opt_params))

            for i, (train_x, train_y) in enumerate(train_loader, 1):
                global_step += 1
                loss = self.train_base_step(base_mlp, train_x, train_y.cuda(), epoch_idx)
                if global_step % step == 0:
                    if verbose:
                        logger.info(F'{epoch_idx} {i * train_loader.batch_size} train loss: {round(loss, 5)}')

            self.model.module.mlp_ensemble.add(base_mlp)

            self.get_optimizer_cs(lr)

            for i, (train_x, train_y) in enumerate(train_loader, 1):
                global_step += 1
                loss = self.train_cs_step(train_x, train_y.cuda())
                if global_step % step == 0:
                    self.swa_step()
                    self.swap_swa_params()
                    labels = np.concatenate([self.predict_step(valid_x, k)[1] for valid_x in valid_loader])
                    targets = valid_loader.dataset.data_y
                    p5, n5 = get_p_5(labels, targets), get_n_5(labels, targets)
                    if n5 > best_n5:
                        self.save_model()
                        best_n5, e = n5, 0
                    else:
                        e += 1
                        if early is not None and e > early:
                            return
                    self.swap_swa_params()
                    if verbose:
                        logger.info(F'{epoch_idx} {i * train_loader.batch_size} train loss: {round(loss, 5)} '
                                    F'P@5: {round(p5, 5)} nDCG@5: {round(n5, 5)} early stop: {e}')

    def predict(self, data_loader: DataLoader, k=100, desc='Predict', **kwargs):
        self.load_model()
        scores_list, labels_list = zip(*(self.predict_step(data_x, k)
                                         for data_x in tqdm(data_loader, desc=desc, leave=False)))
        return np.concatenate(scores_list), np.concatenate(labels_list)

    def save_model(self):
        paras = self.model.module.state_dict()
        paras["c0"] = self.model.module.mlp_ensemble.c0
        paras["model_num"] = len(self.model.module.mlp_ensemble.models)
        torch.save(paras, self.model_path)

    def load_model_fromXML(self):
        paras = torch.load(self.pretrain_model_path, map_location=torch.device(self.device_id))
        emb_paras = {}
        lstm_paras = {}
        attention_paras = {}
        linear_paras = {}
        for key in paras:
            layer_class, new_key = key.split('.', 1)
            if layer_class == "emb":
                emb_paras[new_key] = paras[key]
            elif layer_class == "lstm":
                lstm_paras[new_key] = paras[key]
            elif layer_class == "attention":
                attention_paras[new_key] = paras[key]
        linear_paras["boost_rate"] = self.model.module.mlp_ensemble.boost_rate
        self.model.module.emb.load_state_dict(emb_paras)
        self.model.module.lstm.load_state_dict(lstm_paras)
        self.model.module.attention.load_state_dict(attention_paras)
        self.model.module.mlp_ensemble.load_state_dict(linear_paras)

    def load_model(self):
        paras = torch.load(self.model_path)
        c0 = paras.pop("c0")
        model_num = paras.pop("model_num")
        self.model.module.mlp_ensemble.models = nn.ModuleList([]).cuda()
        for stage in range(model_num):
            self.model.module.mlp_ensemble.add(self.model.module.base_mlp_func.get_model(stage, self.model.module.dim_in, self.model.module.linear_size).cuda())
        self.model.module.load_state_dict(paras)
        self.model.module.mlp_ensemble.c0 = c0

    def clip_gradient_cs(self):
        if self.gradient_clip_value is not None:
            max_norm = max(self.gradient_norm_queue_cs)
            total_norm = torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm * self.gradient_clip_value).item()
            self.gradient_norm_queue_cs.append(min(total_norm, max_norm * 2.0, 1.0))
            if total_norm > max_norm * self.gradient_clip_value:
                logger.warn(F'Clipping cs gradients with total norm {round(total_norm, 5)} '
                            F'and max norm {round(max_norm, 5)}')

    def clip_gradient_base(self, base_model):
        if self.gradient_clip_value is not None:
            max_norm = max(self.gradient_norm_queue_base)
            total_norm = torch.nn.utils.clip_grad_norm_(base_model.parameters(), max_norm * self.gradient_clip_value).item()
            self.gradient_norm_queue_base.append(min(total_norm, max_norm * 2.0, 1.0))
            if total_norm > max_norm * self.gradient_clip_value:
                logger.warn(F'Clipping base gradients with total norm {round(total_norm, 5)} '
                            F'and max norm {round(max_norm, 5)}')

    def swa_init(self):
        if 'swa' not in self.state:
            logger.info('SWA Initializing')
            swa_state = self.state['swa'] = {'models_num': 1}
            for n, p in self.model.named_parameters():
                swa_state[n] = p.data.clone().detach()

    def swa_step(self):
        if 'swa' in self.state:
            swa_state = self.state['swa']
            swa_state['models_num'] += 1
            beta = 1.0 / swa_state['models_num']
            with torch.no_grad():
                for n, p in self.model.named_parameters():
                    if n in swa_state:
                        swa_state[n].mul_(1.0 - beta).add_(beta, p.data)
                    else:
                        swa_state[n] = p.data.clone().detach()

    def swap_swa_params(self):
        if 'swa' in self.state:
            swa_state = self.state['swa']
            for n, p in self.model.named_parameters():
                p.data, swa_state[n] = swa_state[n], p.data

    def disable_swa(self):
        if 'swa' in self.state:
            del self.state['swa']


class XMLModel(Model):
    """

    """
    def __init__(self, labels_num, hidden_size, device_id=0, 
                 most_labels_parallel_attn=80000, **kwargs):
        parallel_attn = labels_num <= most_labels_parallel_attn
        super(XMLModel, self).__init__(hidden_size=hidden_size, device_ids=[device_id], labels_num=labels_num,
                                       parallel_attn=parallel_attn, **kwargs)
        self.network, self.attn_weights = self.model, nn.Sequential()
        if not parallel_attn:
            attn_device_ids = [device_id]
            self.attn_weights = AttentionWeights(labels_num, hidden_size*2, attn_device_ids)
        self.model = nn.ModuleDict({'Network': self.network.module, 'AttentionWeights': self.attn_weights})
        self.state['best'] = {}

    def train_step(self, train_x: Tuple[torch.Tensor, torch.Tensor], train_y: torch.Tensor):
        self.optimizer.zero_grad()
        train_x, candidates = train_x
        self.model.train()
        scores = self.network(train_x, candidates=candidates, attn_weights=self.attn_weights)
        loss = self.loss_fn(scores, train_y)
        loss.backward()
        self.clip_gradient()
        self.optimizer.step(closure=None)
        return loss.item()

    def predict_step(self, data_x: Tuple[torch.Tensor, torch.Tensor, torch.Tensor], k):
        data_x, candidates, group_scores = data_x
        self.model.eval()
        with torch.no_grad():
            scores = torch.sigmoid(self.network(data_x, candidates=candidates, attn_weights=self.attn_weights))
            scores, labels = torch.topk(scores * group_scores.cuda(), k)
            return scores.cpu(), candidates[np.arange(len(data_x)).reshape(-1, 1), labels.cpu()]

    def train(self, *args, **kwargs):
        super(XMLModel, self).train(*args, **kwargs)
        self.save_model_to_disk()

    def save_model(self):
        model_dict = self.model.state_dict()
        for key in model_dict:
            self.state['best'][key] = model_dict[key].cpu().detach()

    def save_model_to_disk(self):
        model_dict = self.model.state_dict()
        for key in model_dict:
            model_dict[key][:] = self.state['best'][key]
        torch.save(self.model.state_dict(), self.model_path)

    def load_model(self):
        self.model.load_state_dict(torch.load(self.model_path))
