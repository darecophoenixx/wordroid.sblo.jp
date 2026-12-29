'''
Copyright (c) 2018 Norio Tamada
Released under the MIT license
https://github.com/darecophoenixx/wordroid.sblo.jp/blob/master/lib/feature_eng/LICENSE.md

PyTorch port of neg_smpl25.py (v5: vectorized Dic4seq / Seq / Seq2 + np.random.shuffle)
'''

import inspect
import time
from collections.abc import Mapping
import logging

import numpy as np
import scipy
from tqdm import tqdm

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

try:
    from feature_eng.similarity import MySparseMatrixSimilarity
except ImportError:
    MySparseMatrixSimilarity = None

__all__ = [
    'WordAndDoc2vec',
    'WordAndDocSimilarity',
    'WordAndDoc2vecNet',
    'Callback',
    'LearningRateScheduler',
    'ReduceLROnPlateau',
    'EarlyStopping',
    'make_model',
    'calc_gsim',
]

SIGMA2 = 0.2 ** 2


class _LRProxy(object):
    '''Keras-compatible learning_rate proxy on torch.optim.Optimizer.'''

    def __init__(self, optimizer):
        self._optimizer = optimizer

    def _get(self):
        return float(self._optimizer.param_groups[0]['lr'])

    def assign(self, value):
        lr = float(value)
        for param_group in self._optimizer.param_groups:
            param_group['lr'] = lr

    def numpy(self):
        return np.float32(self._get())

    def __float__(self):
        return self._get()

    def __repr__(self):
        return f'_LRProxy({self._get()})'


class _LayerWeightProxy(object):
    '''Keras-compatible layer proxy providing get_weights() for nn.Embedding.'''

    def __init__(self, module):
        self._module = module

    def get_weights(self):
        return [self._module.weight.detach().cpu().numpy()]


class Callback(object):
    '''Base class for Keras-compatible callbacks.'''

    def __init__(self):
        self.model = None
        self.params = {}

    def set_params(self, params):
        self.params = params

    def set_model(self, model):
        self.model = model

    def on_train_begin(self, logs=None):
        pass

    def on_train_end(self, logs=None):
        pass

    def on_epoch_begin(self, epoch, logs=None):
        pass

    def on_epoch_end(self, epoch, logs=None):
        pass


class LearningRateScheduler(Callback):
    '''Keras-compatible LearningRateScheduler.'''

    def __init__(self, schedule, verbose=0):
        super().__init__()
        self.schedule = schedule
        self.verbose = verbose
        try:
            sig = inspect.signature(schedule)
            positional = [
                p for p in sig.parameters.values()
                if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
            ]
            has_varargs = any(p.kind == inspect.Parameter.VAR_POSITIONAL for p in sig.parameters.values())
            self._num_args = 2 if (has_varargs or len(positional) >= 2) else 1
        except (TypeError, ValueError):
            self._num_args = 2

    def on_epoch_begin(self, epoch, logs=None):
        if self.model is None or not hasattr(self.model, 'optimizer'):
            return
        lr = float(self.model.optimizer.learning_rate)
        if self._num_args >= 2:
            new_lr = self.schedule(epoch, lr)
        else:
            new_lr = self.schedule(epoch)
        self.model.optimizer.learning_rate.assign(float(new_lr))
        if self.verbose > 0:
            print(f'Epoch {epoch + 1}: LearningRateScheduler setting learning rate to {float(new_lr):.6f}.')


class ReduceLROnPlateau(Callback):
    '''Keras-compatible ReduceLROnPlateau.'''

    def __init__(self, monitor='val_loss', factor=0.1, patience=10,
                 verbose=0, mode='auto', min_delta=1e-4, cooldown=0, min_lr=0, **kwargs):
        super().__init__()
        self.monitor = monitor
        if factor >= 1.0:
            raise ValueError(f'ReduceLROnPlateau does not support a factor >= 1.0. Got {factor}')
        self.factor = factor
        self.min_lr = min_lr
        self.min_delta = abs(min_delta)
        self.patience = patience
        self.verbose = verbose
        self.cooldown = cooldown
        self.mode = mode
        self._init_monitor_op()
        self._reset()

    def _init_monitor_op(self):
        if self.mode not in ('auto', 'min', 'max'):
            self.mode = 'auto'
        if self.mode == 'min' or (self.mode == 'auto' and 'acc' not in self.monitor):
            self.monitor_op = lambda a, b: np.less(a, b - self.min_delta)
            self.best = np.inf
        else:
            self.monitor_op = lambda a, b: np.greater(a, b + self.min_delta)
            self.best = -np.inf

    def _reset(self):
        self._init_monitor_op()
        self.cooldown_counter = 0
        self.wait = 0

    def in_cooldown(self):
        return self.cooldown_counter > 0

    def on_train_begin(self, logs=None):
        self._reset()

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        if self.model is not None and hasattr(self.model, 'optimizer'):
            logs['learning_rate'] = float(self.model.optimizer.learning_rate)
        current = logs.get(self.monitor)
        if current is None:
            return

        if self.in_cooldown():
            self.cooldown_counter -= 1
            self.wait = 0

        if self.monitor_op(current, self.best):
            self.best = current
            self.wait = 0
        elif not self.in_cooldown():
            self.wait += 1
            if self.wait >= self.patience:
                old_lr = float(self.model.optimizer.learning_rate)
                if old_lr > self.min_lr:
                    new_lr = max(old_lr * self.factor, self.min_lr)
                    self.model.optimizer.learning_rate.assign(new_lr)
                    if self.verbose > 0:
                        print(f'\nEpoch {epoch + 1}: ReduceLROnPlateau reducing learning rate to {new_lr}.')
                    self.cooldown_counter = self.cooldown
                    self.wait = 0


class EarlyStopping(Callback):
    '''Keras-compatible EarlyStopping.'''

    def __init__(self, monitor='val_loss', min_delta=0, patience=0,
                 verbose=0, mode='auto', baseline=None, restore_best_weights=False,
                 start_from_epoch=0):
        super().__init__()
        self.monitor = monitor
        self.patience = patience
        self.verbose = verbose
        self.baseline = baseline
        self.min_delta = abs(min_delta)
        self.restore_best_weights = restore_best_weights
        self.start_from_epoch = start_from_epoch
        self.wait = 0
        self.stopped_epoch = 0
        self.best_weights = None

        if mode not in ('auto', 'min', 'max'):
            mode = 'auto'
        if mode == 'min' or (mode == 'auto' and 'acc' not in self.monitor):
            self.monitor_op = np.less
            self._min_delta = -self.min_delta
            self.best = np.inf
        else:
            self.monitor_op = np.greater
            self._min_delta = self.min_delta
            self.best = -np.inf

    def on_train_begin(self, logs=None):
        self.wait = 0
        self.stopped_epoch = 0
        self.best = np.inf if self.monitor_op == np.less else -np.inf
        self.best_weights = None
        if self.baseline is not None:
            self.best = self.baseline

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        current = logs.get(self.monitor)
        if current is None:
            return
        if epoch < self.start_from_epoch:
            return

        if self.restore_best_weights and self.best_weights is None:
            self.best_weights = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}

        if self.monitor_op(current - self._min_delta, self.best):
            self.best = current
            self.wait = 0
            if self.restore_best_weights:
                self.best_weights = {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}
        else:
            self.wait += 1
            if self.wait >= self.patience:
                self.stopped_epoch = epoch
                self.model.stop_training = True
                if self.restore_best_weights and self.best_weights is not None:
                    if self.verbose > 0:
                        print('Restoring model weights from the end of the best epoch.')
                    self.model.load_state_dict(self.best_weights)

    def on_train_end(self, logs=None):
        if self.stopped_epoch > 0 and self.verbose > 0:
            print(f'Epoch {self.stopped_epoch + 1}: early stopping')


class WordAndDocSimilarity(object):

    def __init__(self, wgt_row, row_dic, wgt_col, col_dic):
        self.wgt_row = wgt_row
        self.wgt_col = wgt_col
        self.row_dic = row_dic
        self.col_dic = col_dic
        self.num_features = wgt_row.shape[1]
        self.gamma = 1 / (self.num_features * SIGMA2)

    def _get_sim(self, mx, d, query):
        res = calc_gsim(query, mx, self.gamma)
        res2 = [(d[ii], ee) for ii, ee in enumerate(res)]
        return res2

    def get_sim_bycol(self, query):
        return self._get_sim(self.wgt_col, self.col_dic, query)

    def get_sim_byrow(self, query):
        return self._get_sim(self.wgt_row, self.row_dic, query)

    def get_fet_bycol(self, token):
        idx = self.col_dic.token2id[token]
        return self.wgt_col[idx]

    def get_fet_byrow(self, token):
        idx = self.row_dic.token2id[token]
        return self.wgt_row[idx]


class Dic4seq(Mapping):
    '''
    REQUIRE:
      __getitem__() : (row_idx, col_idx, vals) numpy arrays
    '''

    def __init__(self, wtsmart_csr_prob, idfs=None, nn=10):
        self.csr = wtsmart_csr_prob
        self.len = wtsmart_csr_prob.count_nonzero()
        # idx_mmは拡張しない
        idx_mm = np.zeros(dtype="uint32", shape=(self.len, 2))
        idx_mm[:, 0], idx_mm[:, 1] = wtsmart_csr_prob.nonzero()
        self.idx_mm = idx_mm

        # Precompute normalized target probabilities once to avoid repeated CSR indexing
        target_val = np.asarray(wtsmart_csr_prob[idx_mm[:, 0], idx_mm[:, 1]]).ravel()
        self.vals3 = ((target_val + 1.0) / 2.0).astype(np.float32)

        # self.indexを拡張する
        self.index = np.arange(self.len)
        if idfs is not None:
            icols = self.idx_mm[:, 1]
            idf_vals = np.asarray(idfs[0, icols]).ravel()
            repeats = np.maximum(1, (nn / idf_vals).astype(np.int64))
            self.index = np.repeat(self.index, repeats)
            self.len = len(self.index)

    def __getitem__(self, idx_seq2):
        '''
        idx_seq2 は Seq2.index
        '''
        idx = self.index[idx_seq2]
        return self.idx_mm[idx, 0], self.idx_mm[idx, 1], self.vals3[idx]

    def __len__(self):
        return self.len

    def __iter__(self):
        return iter(self.idx_mm)


class Seq(object):

    def __init__(self, dic4seq,
                 num_neg=2, stack_size=5,
                 batch_size=32, shuffle=False, state=None):
        self.dic4seq = dic4seq
        self.shuffle = shuffle
        self.batch_size = batch_size
        self.stack_size = stack_size
        self.state = state
        self.num_neg = num_neg
        self.num_user = self.dic4seq.csr.shape[0]
        self.num_product = self.dic4seq.csr.shape[1]

        # Preallocated zero buffer for fast vectorized negative labels
        self.neg_y = np.zeros((self.batch_size, self.stack_size, 2 * self.num_neg), dtype=np.float32)

        '''estimate self length'''
        self.initialize_it()
        self.len = 1
        for _ in self.it:
            self.len += 1

        self.initialize_it()

    def initialize_it(self):
        self.it = iter(range(0, len(self.dic4seq), self.batch_size * self.stack_size))
        self.idx_next = self.it.__next__()

    def __len__(self):
        return self.len

    def __iter__(self):
        return self

    def __next__(self):
        idx = self.idx_next
        self.part = self.stacked_comb[
            idx:((idx + self.batch_size) if idx + self.batch_size < len(self.stacked_comb) else len(self.stacked_comb))
        ]
        try:
            self.idx_next = self.it.__next__()
        except StopIteration:
            self.initialize_it()
        return None

    def get_combs(self, idx_seq2):
        row_idx, col_idx, vals = self.dic4seq[idx_seq2]
        return row_idx, col_idx, vals

    def get_stacked_combs(self, idx_seq2):
        '''
        Seq2から呼ばれる (vectorized batch construction)
        '''
        row_idx, col_idx, vals = self.get_combs(idx_seq2)
        n = len(row_idx)
        rem = n % self.stack_size
        if rem != 0:
            pad_len = self.stack_size - rem
            pad_pos = np.random.randint(0, n, size=pad_len)
            row_idx = np.concatenate([row_idx, row_idx[pad_pos]])
            col_idx = np.concatenate([col_idx, col_idx[pad_pos]])
            vals = np.concatenate([vals, vals[pad_pos]])

        n_stacks = len(row_idx) // self.stack_size
        x_user = row_idx.astype(np.int64, copy=False).reshape(n_stacks, self.stack_size)
        x_prod = col_idx.astype(np.int64, copy=False).reshape(n_stacks, self.stack_size)
        y = vals.astype(np.float32, copy=False).reshape(n_stacks, self.stack_size, 1)

        x_neg_user = np.random.randint(
            0, self.num_user, size=(n_stacks, self.stack_size, self.num_neg), dtype=np.int64
        )
        x_neg_prod = np.random.randint(
            0, self.num_product, size=(n_stacks, self.stack_size, self.num_neg), dtype=np.int64
        )

        if n_stacks <= self.batch_size:
            neg_y = self.neg_y[:n_stacks]
        else:
            neg_y = np.zeros((n_stacks, self.stack_size, 2 * self.num_neg), dtype=np.float32)

        return (
            (x_user, x_neg_user, x_prod, x_neg_prod),
            (y, neg_y),
        )

    def __getitem__(self, idx_seq2):
        x, y = self.get_stacked_combs(idx_seq2)
        x_user, x_neg_user, x_prod, x_neg_prod = x
        y_pos, neg_y = y
        return (
            {
                'input_user': x_user,
                'input_neg_user': x_neg_user,
                'input_prod': x_prod,
                'input_neg_prod': x_neg_prod,
            },
            {'y': y_pos, 'neg_y': neg_y},
        )


class Seq2(Dataset):
    '''PyTorch Dataset wrapper replacing keras.utils.PyDataset.'''

    def __init__(self, seq):
        super().__init__()
        self.seq = seq
        self.cnt = 0
        self.index = np.arange(len(self.seq.dic4seq))

        bs = self.seq.batch_size * self.seq.stack_size
        self.index_l = []
        for ii in range(len(self.seq)):
            start = self.index[ii * bs]
            end_pos = (ii * bs + bs) if (ii * bs + bs) < len(self.seq.dic4seq) else len(self.seq.dic4seq)
            end = self.index[end_pos - 1]
            self.index_l.append((start, end))

    def __len__(self):
        return len(self.seq)

    def __getitem__(self, idx):
        l, u = self.index_l[idx]
        idx_seq2 = self.index[l:(u + 1)]
        (x_user, x_neg_user, x_prod, x_neg_prod), (y, neg_y) = self.seq.get_stacked_combs(idx_seq2)
        return (
            (
                torch.from_numpy(x_user),
                torch.from_numpy(x_neg_user),
                torch.from_numpy(x_prod),
                torch.from_numpy(x_neg_prod),
            ),
            (
                torch.from_numpy(y),
                torch.from_numpy(neg_y),
            ),
        )


class WordAndDoc2vecNet(nn.Module):

    def __init__(self, num_user=20, num_product=10,
                 num_neg=2, stack_size=5, num_features=8, gamma=0.0, uninorm=None,
                 embeddings_val=0.1, sigma2=SIGMA2,
                 wgt_user=None, wgt_prod=None):
        super().__init__()
        self.num_user = num_user
        self.num_product = num_product
        self.num_neg = num_neg
        self.stack_size = stack_size
        self.num_features = num_features
        self.gamma = gamma
        self.uninorm = uninorm
        self.sigma2 = sigma2
        self.stop_training = False

        use_sparse = (gamma <= 0.0)
        self.sparse = use_sparse
        self.user_embedding = nn.Embedding(num_user, num_features, sparse=use_sparse)
        self.prod_embedding = nn.Embedding(num_product, num_features, sparse=use_sparse)

        nn.init.uniform_(self.user_embedding.weight, -embeddings_val, embeddings_val)
        nn.init.uniform_(self.prod_embedding.weight, -embeddings_val, embeddings_val)

        if wgt_user is not None:
            with torch.no_grad():
                self.user_embedding.weight.copy_(torch.as_tensor(wgt_user, dtype=torch.float32))
        if wgt_prod is not None:
            with torch.no_grad():
                self.prod_embedding.weight.copy_(torch.as_tensor(wgt_prod, dtype=torch.float32))

        if self.uninorm is not None:
            self.apply_unit_norm()

    def get_layer(self, name):
        if name == 'user_embedding':
            return _LayerWeightProxy(self.user_embedding)
        elif name == 'prod_embedding':
            return _LayerWeightProxy(self.prod_embedding)
        raise ValueError(f'No such layer: {name}')

    @torch.no_grad()
    def apply_unit_norm(self):
        self.user_embedding.weight.copy_(F.normalize(self.user_embedding.weight, p=2, dim=1))
        self.prod_embedding.weight.copy_(F.normalize(self.prod_embedding.weight, p=2, dim=1))

    def l2_regularization(self):
        if self.gamma <= 0.0:
            return torch.tensor(0.0, device=self.user_embedding.weight.device)
        return self.gamma * (
            torch.sum(self.user_embedding.weight ** 2)
            + torch.sum(self.prod_embedding.weight ** 2)
        )

    def calc_prob2(self, embed_a, embed_b):
        # embed_a: (batch, stack_size, num_features)
        # embed_b: (batch, stack_size, nn2, num_features)
        embed_a_sq = torch.sum(embed_a ** 2, dim=-1, keepdim=True)   # (batch, stack_size, 1)
        embed_b_sq = torch.sum(embed_b ** 2, dim=-1)                 # (batch, stack_size, nn2)
        dot_ab = torch.einsum('bsf,bsnf->bsn', embed_a, embed_b)     # (batch, stack_size, nn2)
        d2 = torch.clamp(embed_a_sq + embed_b_sq - 2.0 * dot_ab, min=0.0)
        prob = torch.exp(-1.0 / (self.num_features * self.sigma2) * d2)
        return prob

    def forward(self, input_user, input_neg_user, input_prod, input_neg_prod):
        embed_user = self.user_embedding(input_user)
        embed_neg_user = self.user_embedding(input_neg_user)
        embed_prod = self.prod_embedding(input_prod)
        embed_neg_prod = self.prod_embedding(input_neg_prod)

        # user x prod -> (batch, stack_size, 1)
        prob1 = self.calc_prob2(embed_user, embed_prod.unsqueeze(2))
        # prod x neg_prod -> (batch, stack_size, num_neg)
        prob2 = self.calc_prob2(embed_prod, embed_neg_prod)
        # user x neg_user -> (batch, stack_size, num_neg)
        prob3 = self.calc_prob2(embed_user, embed_neg_user)

        prob_neg = torch.cat([prob3, prob2], dim=2)
        return prob1, prob_neg


def make_model(num_user=20, num_product=10,
               num_neg=2, stack_size=5, num_features=8, gamma=0.0, uninorm=None,
               embeddings_val=0.1, sigma2=SIGMA2, loss_wgt_neg=0.1,
               wgt_user=None, wgt_prod=None, device=None):
    if device is None:
        device = 'cuda' if torch.cuda.is_available() else 'cpu'

    model = WordAndDoc2vecNet(
        num_user=num_user,
        num_product=num_product,
        num_neg=num_neg,
        stack_size=stack_size,
        num_features=num_features,
        gamma=gamma,
        uninorm=uninorm,
        embeddings_val=embeddings_val,
        sigma2=sigma2,
        wgt_user=wgt_user,
        wgt_prod=wgt_prod,
    ).to(device)

    return {
        'model': model,
        'loss_wgt_neg': loss_wgt_neg,
        'device': device,
    }


class IlligalDocIndexException(Exception):
    pass


class WordAndDoc2vec(object):

    def __init__(self,
                 wtsmart_csr_prob, word_dic, doc_dic,
                 idfs=None,
                 logging=False,
                 load=False):
        if load:
            return
        self.logging = logging
        self.init()

        self.word_dic = word_dic
        self.doc_dic = doc_dic
        self.idfs = idfs

        print('max(doc_dic.keys()) + 1 >>>', max(doc_dic.keys()) + 1)

        num_features = max(self.word_dic.keys()) + 1
        print('num_features >>>', num_features)

        self.corpus_csc = wtsmart_csr_prob
        print('corpus_csc.shape >>>', wtsmart_csr_prob.shape)
        self.num_user = self.corpus_csc.shape[0]
        self.num_product = self.corpus_csc.shape[1]

        print('### creating Dic4seq...')
        self.dic4seq = Dic4seq(self.corpus_csc, idfs=self.idfs)
        print(self.dic4seq)

    def init(self):
        if self.logging:
            logging.basicConfig(format='%(asctime)s : %(levelname)s : %(message)s', level=logging.DEBUG)

    def make_model(self, num_neg=2, num_features=8, sigma2=SIGMA2,
                   gamma=0.0, embeddings_val=0.1, uninorm=None, stack_size=5, loss_wgt_neg=0.1,
                   wgt_user=None, wgt_prod=None, device=None):
        self.num_neg = num_neg
        self.stack_size = stack_size
        self.num_features = num_features
        self.loss_wgt_neg = loss_wgt_neg

        models = make_model(
            num_user=self.num_user,
            num_product=self.num_product,
            num_neg=num_neg,
            num_features=num_features,
            gamma=gamma,
            uninorm=uninorm,
            sigma2=sigma2,
            embeddings_val=embeddings_val,
            stack_size=stack_size,
            loss_wgt_neg=loss_wgt_neg,
            wgt_user=wgt_user,
            wgt_prod=wgt_prod,
            device=device,
        )
        self.models = models
        self.model = models['model']
        self.device = models['device']
        return models

    def get_seq(self, batch_size=32, shuffle=False, state=None):
        seq = Seq(
            self.dic4seq,
            num_neg=self.num_neg,
            batch_size=batch_size,
            stack_size=self.stack_size,
            shuffle=shuffle,
            state=state,
        )
        return seq

    @staticmethod
    def _calc_lr(epoch, epochs, lr0=0.02, base=8):
        if epochs <= 1:
            return lr0
        b = 1.0 / np.log(epochs - 1 + np.exp(1))
        a = 1.0 / np.log(epoch + np.exp(1)) / (1.0 - b) - b / (1.0 - b)
        lr = a * (1.0 - 1.0 / base) * lr0 + lr0 / base
        return float(lr)

    def train(self, epochs=50, batch_size=32, shuffle=False, state=None,
              verbose=1, lr0=0.02, base=8, num_workers=0,
              workers=None, use_multiprocessing=None, callbacks=None):
        self.seq = self.get_seq(batch_size, shuffle=shuffle, state=state)
        print('len(seq) >>>', len(self.seq))
        self.seq2 = Seq2(self.seq)

        loader = DataLoader(
            self.seq2,
            batch_size=None,
            shuffle=False,
            num_workers=num_workers,
        )

        if getattr(self.model, 'sparse', False):
            optimizer = torch.optim.SparseAdam(self.model.parameters(), lr=lr0, eps=1e-7)
        else:
            optimizer = torch.optim.Adam(self.model.parameters(), lr=lr0, eps=1e-7)
        optimizer.learning_rate = _LRProxy(optimizer)
        self.model.optimizer = optimizer
        self.model.stop_training = False

        if callbacks is None:
            def _default_schedule(epoch, lr):
                return self._calc_lr(epoch, epochs, lr0=lr0, base=base)
            active_callbacks = [LearningRateScheduler(_default_schedule)]
        else:
            active_callbacks = list(callbacks)

        total_steps = len(self.seq2)
        params = {'epochs': epochs, 'steps': total_steps, 'verbose': verbose}
        for cb in active_callbacks:
            if hasattr(cb, 'set_model'):
                cb.set_model(self.model)
            if hasattr(cb, 'set_params'):
                cb.set_params(params)

        history = {
            'loss': [],
            'y_binary_crossentropy': [],
            'neg_y_binary_crossentropy': [],
            'y_mse': [],
            'neg_y_mse': [],
            'learning_rate': [],
            # Backward-compatible aliases
            'y_loss': [],
            'neg_y_loss': [],
            'lr': [],
        }

        for cb in active_callbacks:
            if hasattr(cb, 'on_train_begin'):
                cb.on_train_begin(logs=None)

        for epoch in range(epochs):
            # Equivalent to SeqUserListShuffle callback (vectorized C-level shuffle)
            np.random.shuffle(self.seq2.index)

            epoch_logs = {}
            for cb in active_callbacks:
                if hasattr(cb, 'on_epoch_begin'):
                    cb.on_epoch_begin(epoch, logs=epoch_logs)

            current_lr = float(optimizer.learning_rate)

            if verbose in (1, 2):
                print(f'Epoch {epoch + 1}/{epochs}')

            self.model.train()
            epoch_loss = 0.0
            epoch_y_bce = 0.0
            epoch_neg_bce = 0.0
            epoch_y_mse = 0.0
            epoch_neg_mse = 0.0
            num_batches = 0
            epoch_start = time.time()

            pbar = None
            if verbose == 1:
                pbar = tqdm(
                    loader,
                    total=total_steps,
                    leave=True,
                    bar_format='{n_fmt}/{total_fmt} {bar:20} {postfix}',
                )
                iterator = pbar
            else:
                iterator = loader

            for (x_user, x_neg_user, x_prod, x_neg_prod), (y, neg_y) in iterator:
                x_user = x_user.to(self.device)
                x_neg_user = x_neg_user.to(self.device)
                x_prod = x_prod.to(self.device)
                x_neg_prod = x_neg_prod.to(self.device)
                y = y.to(self.device)
                neg_y = neg_y.to(self.device)

                optimizer.zero_grad()
                prob1, prob_neg = self.model(x_user, x_neg_user, x_prod, x_neg_prod)

                eps = 1e-7
                loss_pos = F.binary_cross_entropy(torch.clamp(prob1, eps, 1.0 - eps), y)
                loss_neg = F.binary_cross_entropy(torch.clamp(prob_neg, eps, 1.0 - eps), neg_y)
                loss = loss_pos + self.loss_wgt_neg * loss_neg + self.model.l2_regularization()

                loss.backward()
                optimizer.step()

                if self.model.uninorm is not None:
                    self.model.apply_unit_norm()

                with torch.no_grad():
                    y_mse = F.mse_loss(prob1, y)
                    neg_mse = F.mse_loss(prob_neg, neg_y)

                epoch_loss += loss.item()
                epoch_y_bce += loss_pos.item()
                epoch_neg_bce += loss_neg.item()
                epoch_y_mse += y_mse.item()
                epoch_neg_mse += neg_mse.item()
                num_batches += 1

                if pbar is not None:
                    elapsed = time.time() - epoch_start
                    ms_per_step = (elapsed / num_batches) * 1000.0
                    pbar.set_postfix_str(
                        f'{int(round(elapsed))}s - {int(round(ms_per_step))}ms/step'
                        f' - loss: {epoch_loss / num_batches:.4f}'
                        f' - neg_y_binary_crossentropy: {epoch_neg_bce / num_batches:.4f}'
                        f' - neg_y_loss: {epoch_neg_bce / num_batches:.4f}'
                        f' - y_binary_crossentropy: {epoch_y_bce / num_batches:.4f}'
                        f' - y_loss: {epoch_y_bce / num_batches:.4f}'
                        f' - learning_rate: {current_lr:.4f}',
                        refresh=False,
                    )

            elapsed = time.time() - epoch_start
            ms_per_step = (elapsed / max(num_batches, 1)) * 1000.0
            avg_loss = epoch_loss / max(num_batches, 1)
            avg_y_bce = epoch_y_bce / max(num_batches, 1)
            avg_neg_bce = epoch_neg_bce / max(num_batches, 1)
            avg_y_mse = epoch_y_mse / max(num_batches, 1)
            avg_neg_mse = epoch_neg_mse / max(num_batches, 1)

            logs = {
                'loss': avg_loss,
                'neg_y_binary_crossentropy': avg_neg_bce,
                'neg_y_loss': avg_neg_bce,
                'y_binary_crossentropy': avg_y_bce,
                'y_loss': avg_y_bce,
                'y_mse': avg_y_mse,
                'neg_y_mse': avg_neg_mse,
                'learning_rate': current_lr,
            }

            for cb in active_callbacks:
                if hasattr(cb, 'on_epoch_end'):
                    cb.on_epoch_end(epoch, logs=logs)

            logged_lr = float(logs.get('learning_rate', float(optimizer.learning_rate)))
            metrics_str = (
                f'{int(round(elapsed))}s - {int(round(ms_per_step))}ms/step'
                f' - loss: {avg_loss:.4f}'
                f' - neg_y_binary_crossentropy: {avg_neg_bce:.4f}'
                f' - neg_y_loss: {avg_neg_bce:.4f}'
                f' - y_binary_crossentropy: {avg_y_bce:.4f}'
                f' - y_loss: {avg_y_bce:.4f}'
                f' - learning_rate: {logged_lr:.4f}'
            )

            if pbar is not None:
                pbar.set_postfix_str(metrics_str, refresh=True)
                pbar.close()
            elif verbose == 2:
                print(f'{total_steps}/{total_steps} - {metrics_str}')

            history['loss'].append(avg_loss)
            history['y_binary_crossentropy'].append(avg_y_bce)
            history['neg_y_binary_crossentropy'].append(avg_neg_bce)
            history['y_mse'].append(avg_y_mse)
            history['neg_y_mse'].append(avg_neg_mse)
            history['learning_rate'].append(logged_lr)
            history['y_loss'].append(avg_y_bce)
            history['neg_y_loss'].append(avg_neg_bce)
            history['lr'].append(logged_lr)

            if self.model.stop_training:
                break

        for cb in active_callbacks:
            if hasattr(cb, 'on_train_end'):
                cb.on_train_end(logs=logs)

        self.hst = history
        return self.hst

    def get_wgt_byrow(self):
        return self.model.user_embedding.weight.detach().cpu().numpy()
    wgt_row = property(get_wgt_byrow)

    def get_wgt_bycol(self):
        return self.model.prod_embedding.weight.detach().cpu().numpy()
    wgt_col = property(get_wgt_bycol)

    def get_sim(self):
        return WordAndDocSimilarity(self.wgt_row, self.doc_dic, self.wgt_col, self.word_dic)
    sim = property(get_sim)


def calc_gsim(vec, m, gamma=1.0):
    vec2 = (vec ** 2).sum()
    m2 = (m ** 2).sum(axis=1)
    vec_m = m.dot(vec)
    d2 = vec2 + m2 - 2 * vec_m
    ret = np.exp(-gamma * d2)
    return ret
