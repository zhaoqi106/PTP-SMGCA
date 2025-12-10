# -*- coding: utf-8 -*-
import os
import json
import math
import random
import pickle
import warnings
from typing import List, Tuple, Dict, Optional

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score, matthews_corrcoef, recall_score, confusion_matrix

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim.lr_scheduler import LambdaLR
from torch.optim.swa_utils import AveragedModel, SWALR, update_bn  # SWA（默认关闭）

from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GINEConv, TransformerConv
from torch_geometric.utils import dropout_adj, softmax as pyg_softmax  # 兼容旧版API：不含 return_edge_mask

warnings.filterwarnings('ignore')

# =========================
# 路径与数据配置（请按需修改）
# =========================
# 合并训练：train + test
CSV_TRAIN = 'Data/train.csv'
TRAIN_DIR = 'Data/rdkit/radius2/train'

CSV_TEST  = 'Data/test.csv'
TEST_DIR  = 'Data/rdkit/radius2/test'

# 外部测试集：independent test（仅评估）
CSV_INDEP = 'Data/independent_test.csv'
INDEP_DIR = 'Data/rdkit/radius2/independent_test'

# （可选）ESM 缓存，存在则使用；否则自动使用在线 ESM
ESM_CACHE_TRAIN = 'outcache/esm_train_res.npz'
ESM_CACHE_TEST  = 'outcache/esm_test_res.npz'
ESM_CACHE_INDEP = 'outcache/esm_independent_res.npz'

# =========================
# 超参
# =========================
SEED = 42
BATCH_SIZE = 32
LR = 1e-3               # 若不使用常数学习率时作为基准 LR
EPOCHS = 70
WARMUP_EPOCHS = max(3, int(0.1 * EPOCHS))
PATIENCE = 12

# 重要：隐藏维 256 匹配 GraphEncoder 的 4x64 heads
MODEL_DIM = 256

SEQ_EMB_DIM = 96
SEQ_MAX_LEN = 50
BIGRAM_LEN  = SEQ_MAX_LEN - 1

# Graph with ESM2
ESM_MODEL_NAME = 'esm2_t33_650M_UR50D'  # 1280 维
ESM_DIM = 1280
ESM_TRAINABLE = False
ESM_REPR_LAYER = None   # None 表示最后一层

RBF_DIM = 32
EDGE_HIDDEN_DIM = 64

GRAPH_TOPK = 16
GT_LAYERS = 3
HEADS_GT  = 4
DROPOUT   = 0.2
WEIGHT_DECAY = 1e-4

W2V_WINDOW = 2
W2V_EPOCHS = 20
W2V_MIN_COUNT = 1
USE_FOCAL = True
FOCAL_GAMMA = 1.5

LPE_DIM = 8
EMA_DECAY = 0.999

DEVICE = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
os.makedirs('outmodel/full', exist_ok=True)
os.makedirs('outlog/full', exist_ok=True)
os.makedirs('outpred/full', exist_ok=True)
os.makedirs('outcache', exist_ok=True)

# ===== 学习率 & 训练策略 =====
USE_CONST_LR = True      # 默认使用常数学习率
CONST_LR = 6e-4
SWA_LR    = 6e-4

USE_SWA   = False        # 默认关闭 SWA
SWA_START_FRAC = 0.25
SWA_LR_FRAC    = 0.5

# ===== 泛化增强（适度） =====
DROP_EDGE_P   = 0.03
DROP_PATH_P   = 0.10
MIXUP_PROB    = 0.20
MIXUP_ALPHA   = 0.20
SMOOTH_EPS    = 0.05

# ===== 阈值与温度校准控制 =====
MIN_SP_FOR_THR = 0.50
T_MIN, T_MAX   = 0.5, 2.5

# ===== 测试期 MC Dropout 集成 =====
N_MC_TEST = 20
MC_DISABLE_DROPEDGE = True

# =========================
# 实用函数
# =========================
def set_seed(seed=SEED):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

AMINO = list('ACDEFGHIKLMNPQRSTVWY')
def to_bigrams(seq: str) -> List[str]:
    seq = ''.join([c for c in seq if c in AMINO])
    return [seq[i:i+2] for i in range(len(seq) - 1)]

def pad_or_trim(tokens: List[str], target_len: int, pad_token: str):
    if len(tokens) >= target_len:
        return tokens[:target_len]
    return tokens + [pad_token] * (target_len - len(tokens))

def load_graph_split(split_dir: str):
    with open(os.path.join(split_dir, 'compounds.pkl'), 'rb') as f:
        compounds = pickle.load(f)
    with open(os.path.join(split_dir, 'edges.pkl'), 'rb') as f:
        edges = pickle.load(f)
    labels = np.load(os.path.join(split_dir, 'labels.npy'), allow_pickle=True)
    y = np.array([float(x[0]) for x in labels], dtype=np.float32)
    return compounds, edges, y

def concat_graph_splits(comp_a, edges_a, y_a, comp_b, edges_b, y_b):
    comp = list(comp_a) + list(comp_b)
    edges = list(edges_a) + list(edges_b)
    y = np.concatenate([y_a, y_b], axis=0).astype(np.float32)
    return comp, edges, y

def maybe_load_esm_cache(path: Optional[str]):
    if path and os.path.exists(path):
        arr = np.load(path, mmap_mode='r')
        return dict(emb=arr['emb'], len=arr['len'])
    return None

def concat_esm_cache(cache_a: Optional[dict], cache_b: Optional[dict]) -> Optional[dict]:
    if (cache_a is None) or (cache_b is None):
        return None
    emb = np.concatenate([cache_a['emb'], cache_b['emb']], axis=0)
    length = np.concatenate([cache_a['len'], cache_b['len']], axis=0)
    return dict(emb=emb, len=length)

# =========================
# 训练 CBOW bigram 词向量（仅用训练折）
# =========================
def train_cbow_embeddings(train_sequences: List[str], save_path: str, vector_size: int = SEQ_EMB_DIM) -> Tuple[dict, np.ndarray]:
    from gensim.models import Word2Vec
    PAD = '<PAD>'
    UNK = '<UNK>'

    corpus = []
    for s in train_sequences:
        toks = to_bigrams(s)
        toks = pad_or_trim(toks, BIGRAM_LEN, PAD)
        corpus.append(toks)

    model = Word2Vec(
        sentences=corpus,
        vector_size=vector_size,
        window=W2V_WINDOW,
        sg=0,
        min_count=W2V_MIN_COUNT,
        workers=4,
        epochs=W2V_EPOCHS,
        negative=5,
        seed=SEED
    )
    if PAD not in model.wv.key_to_index:
        model.wv.add_vector(PAD, np.zeros(vector_size, dtype=np.float32))
    if UNK not in model.wv.key_to_index:
        model.wv.add_vector(UNK, np.random.normal(0, 0.02, size=vector_size).astype(np.float32))
    model.save(save_path)

    idx2tok = list(model.wv.key_to_index.keys())
    tok2idx = {t: i for i, t in enumerate(idx2tok)}
    emb_mat = np.stack([model.wv[t] for t in idx2tok], axis=0).astype(np.float32)
    return tok2idx, emb_mat

# =========================
# ESM 加载与编码
# =========================
def load_esm(model_name=ESM_MODEL_NAME, trainable=ESM_TRAINABLE):
    try:
        import esm
    except ImportError as e:
        raise ImportError("未找到 esm 库，请先安装：pip install fair-esm") from e
    if model_name == 'esm2_t33_650M_UR50D':
        model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    else:
        model, alphabet = esm.pretrained.esm2_t33_650M_UR50D()
    if not trainable:
        for p in model.parameters():
            p.requires_grad = False
        model.eval()
    return model, alphabet

class ESMEncoder(nn.Module):
    def __init__(self, esm_model, repr_layer: int = None, trainable: bool = False):
        super().__init__()
        self.model = esm_model
        self.trainable = trainable
        if not hasattr(self.model, 'num_layers'):
            self.repr_layer = repr_layer if repr_layer is not None else 33
        else:
            self.repr_layer = repr_layer if repr_layer is not None else self.model.num_layers
        if not trainable:
            for p in self.model.parameters():
                p.requires_grad = False
            self.model.eval()

    def forward(self, esm_ids: torch.Tensor, esm_len: torch.Tensor):
        with torch.set_grad_enabled(self.trainable):
            out = self.model(esm_ids, repr_layers=[self.repr_layer], return_contacts=False)
            reps = out["representations"][self.repr_layer]
        residues = reps[:, 1:-1, :]  # [B, Lmax, 1280]
        B, L, _ = residues.shape
        idx = torch.arange(L, device=residues.device)[None, :].expand(B, L)
        mask = idx < esm_len[:, None]
        return residues, mask

# =========================
# 数据集（支持离线缓存 res_feat/res_len）
# =========================
class GraphSeqDataset(torch.utils.data.Dataset):
    def __init__(self, df: pd.DataFrame, compounds, edges, y, tok2idx: dict,
                 esm_tok_to_idx: dict, esm_pad_idx: int, esm_bos_idx: int, esm_eos_idx: int,
                 res_emb: Optional[np.ndarray] = None, res_len: Optional[np.ndarray] = None):
        assert len(df) == len(compounds) == len(edges) == len(y), '数据条数不一致，请检查预处理顺序是否与 csv 对齐'
        self.df = df.reset_index(drop=True)
        self.compounds = compounds
        self.edges = edges
        self.y = y.astype(np.float32)
        self.tok2idx = tok2idx
        self.PAD = '<PAD>'
        self.UNK = '<UNK>'
        self.esm_tok_to_idx = esm_tok_to_idx
        self.esm_pad_idx = esm_pad_idx
        self.esm_bos_idx = esm_bos_idx
        self.esm_eos_idx = esm_eos_idx
        self.res_emb = res_emb
        self.res_len = res_len

    def __len__(self):
        return len(self.df)

    def encode_seq_tokens(self, seq: str) -> torch.Tensor:
        toks = to_bigrams(seq)
        toks = pad_or_trim(toks, BIGRAM_LEN, self.PAD)
        ids = [self.tok2idx.get(t, self.tok2idx.get(self.UNK, 0)) for t in toks]
        return torch.tensor(ids, dtype=torch.long)

    def encode_esm_tokens(self, seq: str) -> Tuple[torch.Tensor, torch.Tensor]:
        seq = ''.join([c for c in seq if c in AMINO])
        L0 = min(len(seq), SEQ_MAX_LEN)
        ids = torch.full((SEQ_MAX_LEN + 2,), fill_value=self.esm_pad_idx, dtype=torch.long)
        ids[0] = self.esm_bos_idx
        if L0 > 0:
            idx_map = self.esm_tok_to_idx
            default_x = idx_map.get('X', self.esm_pad_idx)
            ids[1:1+L0] = torch.tensor([idx_map.get(seq[i], default_x) for i in range(L0)], dtype=torch.long)
        ids[1 + L0] = self.esm_eos_idx
        return ids, torch.tensor(L0, dtype=torch.long)

    def __getitem__(self, idx):
        nodes_fp = torch.tensor(self.compounds[idx], dtype=torch.long)  # 仅用于取 num_nodes
        e_pack = self.edges[idx]
        edge_index = torch.tensor(e_pack['edge_index_bond'], dtype=torch.long).t().contiguous()
        if 'edge_attr_rbf' in e_pack:
            edge_rbf = torch.tensor(e_pack['edge_attr_rbf'], dtype=torch.float32)
            edge_attr = None
        elif 'rbf' in e_pack:
            edge_rbf = torch.tensor(e_pack['rbf'], dtype=torch.float32)
            edge_attr = None
        else:
            edge_rbf = None
            edge_attr  = torch.tensor(e_pack['edge_attr_bond'], dtype=torch.long).view(-1)

        y = torch.tensor(self.y[idx], dtype=torch.float32)
        seq = str(self.df.loc[idx, 'sequence'])
        seq_tokens = self.encode_seq_tokens(seq)

        data = Data(x=nodes_fp, edge_index=edge_index, y=y)
        if edge_attr is not None:
            data.edge_attr = edge_attr
        if edge_rbf is not None:
            data.edge_rbf = edge_rbf
        data.seq_tokens = seq_tokens

        if self.res_emb is not None and self.res_len is not None:
            res = torch.from_numpy(self.res_emb[idx]).float()   # [SEQ_MAX_LEN, 1280]
            L0  = int(self.res_len[idx])
            data.res_feat = res
            data.res_len  = torch.tensor(L0, dtype=torch.long)
        else:
            esm_ids, esm_len = self.encode_esm_tokens(seq)
            data.esm_ids = esm_ids
            data.esm_len = esm_len

        return data

# =========================
# DropPath（Stochastic Depth）
# =========================
def drop_path(x, drop_prob: float, training: bool):
    if drop_prob == 0.0 or (not training):
        return x
    keep_prob = 1.0 - drop_prob
    shape = (x.size(0),) + (1,) * (x.ndim - 1)
    random_tensor = keep_prob + torch.rand(shape, dtype=x.dtype, device=x.device)
    random_tensor.floor_()
    return x.div(keep_prob) * random_tensor

# ======== pool 函数 ========
def mean_pool(h: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
    B = int(batch.max().item()) + 1
    d = h.size(-1)
    sums = torch.zeros(B, d, device=h.device, dtype=h.dtype)
    cnts = torch.zeros(B, 1, device=h.device, dtype=h.dtype)
    sums.index_add_(0, batch, h)
    cnts.index_add_(0, batch, torch.ones(h.size(0), 1, device=h.device, dtype=h.dtype))
    return sums / cnts.clamp_min(1.0)

def max_pool(h: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
    # 修复 FP16 溢出：使用 dtype 的最小有限值
    B = int(batch.max().item().real) + 1
    d = h.size(-1)
    neg_inf = torch.finfo(h.dtype).min if h.dtype.is_floating_point else -1e9
    out = torch.full((B, d), neg_inf, device=h.device, dtype=h.dtype)
    for b in range(B):
        idx = torch.nonzero(batch == b, as_tuple=False).view(-1)
        if idx.numel() > 0:
            out[b] = torch.max(h[idx], dim=0).values
    mask_empty = torch.isneginf(out).any(dim=1) if out.dtype.is_floating_point else torch.zeros(B, dtype=torch.bool, device=h.device)
    if mask_empty.any():
        out[mask_empty] = 0
    return out

# ======== 注意力读出（AMP dtype 修复） ========
class AttnPool(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.lin = nn.Linear(d_model, 1)

    def forward(self, h: torch.Tensor, batch: torch.Tensor) -> torch.Tensor:
        B = int(batch.max().item()) + 1
        score = self.lin(h).squeeze(-1)
        attn = torch.zeros_like(score)
        for b in range(B):
            idx = torch.nonzero(batch == b, as_tuple=False).view(-1)
            if idx.numel() == 0:
                continue
            s = score[idx]
            w = torch.softmax(s.float(), dim=0)
            w = w.to(s.dtype)
            attn.index_copy_(0, idx, w)
        out = torch.zeros(B, h.size(-1), device=h.device, dtype=h.dtype)
        return out.index_add_(0, batch, h * attn.unsqueeze(-1))

# =========================
# 新增：边注意力模块（节点+边联合打分，按目标节点归一化）
# =========================
class EdgeAttention(nn.Module):
    def __init__(self, node_dim: int, edge_dim: int, hidden: int = 128, dropout: float = DROPOUT):
        super().__init__()
        self.lin_src = nn.Linear(node_dim, hidden, bias=False)
        self.lin_dst = nn.Linear(node_dim, hidden, bias=False)
        self.lin_edge = nn.Linear(edge_dim, hidden, bias=False)
        self.v = nn.Parameter(torch.empty(hidden))
        nn.init.xavier_uniform_(self.v.view(1, -1))
        self.dropout = nn.Dropout(dropout)

    def forward(self, h: torch.Tensor, edge_index: torch.Tensor, e: torch.Tensor) -> torch.Tensor:
        src, dst = edge_index[0], edge_index[1]
        hs = self.lin_src(h[src])
        hd = self.lin_dst(h[dst])
        he = self.lin_edge(e)
        s = F.leaky_relu(hs + hd + he, negative_slope=0.2)
        score = (s * self.v).sum(dim=-1)  # [E]
        alpha = pyg_softmax(score, dst)   # 对每个 dst 的入边做 softmax
        alpha = self.dropout(alpha)
        return alpha  # [E]

# =========================
# ConvNeXt 风格的序列编码器
# =========================
class ConvNeXtBlock(nn.Module):
    def __init__(self, dim: int, dropout: float):
        super().__init__()
        self.dw = nn.Conv1d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(4 * dim, dim),
            nn.Dropout(dropout)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        y = self.dw(x.transpose(1, 2)).transpose(1, 2)
        y = self.norm(y)
        y = self.mlp(y)
        return y + residual

class ConvNeXtSequenceEncoder(nn.Module):
    def __init__(self, emb_matrix: np.ndarray, d_model: int = MODEL_DIM, dropout: float = DROPOUT):
        super().__init__()
        num_vocab, emb_dim = emb_matrix.shape
        self.embedding = nn.Embedding(num_vocab, emb_dim)
        self.embedding.weight.data.copy_(torch.from_numpy(emb_matrix))
        self.embedding.weight.requires_grad = False

        self.input_proj = nn.Sequential(
            nn.Linear(emb_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
            nn.Dropout(dropout)
        )

        self.blocks = nn.ModuleList([ConvNeXtBlock(d_model, dropout) for _ in range(4)])
        self.attention_pool = nn.Linear(d_model, 1)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, seq_tokens: torch.Tensor):
        x = self.embedding(seq_tokens)  # [B, L, emb_dim]
        x = self.input_proj(x)          # [B, L, d_model]
        for blk in self.blocks:
            x = blk(x)
        x = self.norm(x)
        x = self.drop(x)
        attn_weights = torch.softmax(self.attention_pool(x), dim=1)  # [B, L, 1]
        s_vec = torch.sum(x * attn_weights, dim=1)  # [B, d_model]
        return x, s_vec

# =========================
# 双向交叉注意力
# =========================
class BiCrossAttention(nn.Module):
    def __init__(self, d_model: int = MODEL_DIM, heads: int = 4, dropout: float = DROPOUT, layers: int = 3):
        super().__init__()
        self.layers = nn.ModuleList([
            nn.ModuleDict(dict(
                g2s=nn.MultiheadAttention(d_model, heads, dropout=dropout, batch_first=False),
                s2g=nn.MultiheadAttention(d_model, heads, dropout=dropout, batch_first=False),
                ng=nn.LayerNorm(d_model),
                ns=nn.LayerNorm(d_model),
                gate_g=nn.Linear(d_model * 2, d_model),
                gate_s=nn.Linear(d_model * 2, d_model),
                ffg=nn.Sequential(nn.Linear(d_model, 2 * d_model), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(2 * d_model, d_model)),
                ffs=nn.Sequential(nn.Linear(d_model, 2 * d_model), nn.GELU(), nn.Dropout(dropout),
                                  nn.Linear(2 * d_model, d_model)),
                ng2=nn.LayerNorm(d_model),
                ns2=nn.LayerNorm(d_model),
                act=nn.ReLU(),
                drop=nn.Dropout(dropout)
            )) for _ in range(layers)
        ])

    def forward(self, g_tokens, g_mask, s_tokens):
        B, K, d = g_tokens.size()
        L = s_tokens.size(1)
        G = g_tokens.transpose(0, 1)  # [K, B, d]
        S = s_tokens.transpose(0, 1)  # [L, B, d]
        key_padding_g = g_mask
        key_padding_s = torch.zeros(B, L, dtype=torch.bool, device=s_tokens.device)

        for blk in self.layers:
            Zg, _ = blk['g2s'](G, S, S, key_padding_mask=key_padding_s)
            Zs, _ = blk['s2g'](S, G, G, key_padding_mask=key_padding_g)
            G_new = blk['ng'](G + blk['drop'](Zg))
            S_new = blk['ns'](S + blk['drop'](Zs))
            gate_g = torch.sigmoid(blk['gate_g'](torch.cat([G_new, G], dim=-1)))
            gate_s = torch.sigmoid(blk['gate_s'](torch.cat([S_new, S], dim=-1)))
            G = gate_g * G_new + (1 - gate_g) * G
            S = gate_s * S_new + (1 - gate_s) * S
            G = blk['ng2'](G + blk['drop'](blk['ffg'](G)))
            S = blk['ns2'](S + blk['drop'](blk['ffs'](S)))

        G = G.transpose(0, 1)  # [B, K, d]
        S = S.transpose(0, 1)  # [B, L, d]

        valid = (~g_mask).float().unsqueeze(-1)
        g_vec = torch.sum(G * valid, dim=1) / torch.clamp(valid.sum(dim=1), min=1e-6)
        s_vec = torch.max(S, dim=1).values
        return g_vec, s_vec

# =========================
# 新增：注意力加权融合，而非简单拼接
# =========================
class AttnFusion(nn.Module):
    def __init__(self, d_model: int = MODEL_DIM, dropout: float = DROPOUT):
        super().__init__()
        self.proj = nn.Linear(d_model, d_model)
        self.score = nn.Linear(d_model, 1)
        self.norm = nn.LayerNorm(d_model)
        self.drop = nn.Dropout(dropout)

    def forward(self, tokens: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        # tokens: [B, N, d]
        U = torch.tanh(self.proj(tokens))         # [B, N, d]
        w = torch.softmax(self.score(U), dim=1)   # [B, N, 1]
        fused = torch.sum(tokens * w, dim=1)      # [B, d]
        fused = self.drop(self.norm(fused))
        return fused, w.squeeze(-1)               # 返回权重便于可视化

# =========================
# 分类器
# =========================
class Classifier(nn.Module):
    def __init__(self, d_model: int = MODEL_DIM, dropout: float = DROPOUT):
        super().__init__()
        in_dim = d_model  # 注意：融合后只剩 d_model
        self.proj = nn.Sequential(
            nn.LayerNorm(in_dim),
            nn.Linear(in_dim, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(256, 128),
            nn.ReLU(),
            nn.Dropout(dropout)
        )
        self.out = nn.Linear(128, 1)

    def forward(self, feat):
        z = self.proj(feat)
        return self.out(z).squeeze(-1)

# =========================
# GraphEncoder with ESM2 + GINE + 边注意力 -> Graph Transformer
# =========================
class GraphEncoderESM(nn.Module):
    def __init__(self, esm_model, num_edge_types: int = 8):
        super().__init__()
        self.esm = None
        if esm_model is not None:
            self.esm = ESMEncoder(esm_model, repr_layer=ESM_REPR_LAYER, trainable=ESM_TRAINABLE)

        self.node_proj = nn.Sequential(
            nn.Linear(ESM_DIM, MODEL_DIM),
            nn.LayerNorm(MODEL_DIM),
            nn.Dropout(DROPOUT)
        )
        self.edge_proj = nn.Sequential(
            nn.Linear(RBF_DIM, EDGE_HIDDEN_DIM),
            nn.ReLU(),
            nn.Dropout(DROPOUT)
        )
        self.edge_type_embed = nn.Embedding(num_edge_types, EDGE_HIDDEN_DIM)

        # 新增：边注意力
        self.edge_attn = EdgeAttention(MODEL_DIM, EDGE_HIDDEN_DIM, hidden=128, dropout=DROPOUT)

        mlp1 = nn.Sequential(nn.Linear(MODEL_DIM, MODEL_DIM), nn.ReLU(), nn.Linear(MODEL_DIM, MODEL_DIM))
        mlp2 = nn.Sequential(nn.Linear(MODEL_DIM, MODEL_DIM), nn.ReLU(), nn.Linear(MODEL_DIM, MODEL_DIM))
        self.gine1 = GINEConv(mlp1, train_eps=True, edge_dim=EDGE_HIDDEN_DIM)
        self.gine2 = GINEConv(mlp2, train_eps=True, edge_dim=EDGE_HIDDEN_DIM)
        self.norm_g1 = nn.LayerNorm(MODEL_DIM)
        self.norm_g2 = nn.LayerNorm(MODEL_DIM)
        self.drop = nn.Dropout(DROPOUT)

        self.fuse = nn.Sequential(
            nn.Linear(MODEL_DIM * 2, MODEL_DIM),
            nn.GELU(),
            nn.Dropout(DROPOUT)
        )

        self.gt_layers = nn.ModuleList()
        self.gt_norm1 = nn.ModuleList()
        self.gt_ffn = nn.ModuleList()
        self.gt_norm2 = nn.ModuleList()
        for _ in range(GT_LAYERS):
            self.gt_layers.append(TransformerConv(MODEL_DIM, 64, heads=HEADS_GT, concat=True,
                                                  dropout=DROPOUT, edge_dim=EDGE_HIDDEN_DIM, beta=True))
            self.gt_norm1.append(nn.LayerNorm(MODEL_DIM))
            self.gt_ffn.append(nn.Sequential(
                nn.Linear(MODEL_DIM, 2 * MODEL_DIM),
                nn.GELU(),
                nn.Dropout(DROPOUT),
                nn.Linear(2 * MODEL_DIM, MODEL_DIM)
            ))
            self.gt_norm2.append(nn.LayerNorm(MODEL_DIM))

        self.attn_pool = AttnPool(MODEL_DIM)
        self.global_proj = nn.Linear(MODEL_DIM * 3, MODEL_DIM)

        self.score = nn.Linear(MODEL_DIM, 1)
        self._mc_disable_dropedge = False

    def _ensure_edge_embed_capacity(self, n_types: int):
        cur = self.edge_type_embed.num_embeddings
        if n_types > cur:
            new_emb = nn.Embedding(n_types, EDGE_HIDDEN_DIM).to(self.edge_type_embed.weight.device)
            with torch.no_grad():
                new_emb.weight[:cur].copy_(self.edge_type_embed.weight)
                nn.init.xavier_uniform_(new_emb.weight[cur:])
            self.edge_type_embed = new_emb

    def _select_topk(self, h, batch, k=GRAPH_TOPK):
        score = self.score(h).squeeze(-1)
        B = int(batch.max().item()) + 1
        tokens, masks = [], []
        for b in range(B):
            idx = torch.nonzero(batch == b, as_tuple=False).view(-1)
            if idx.numel() == 0:
                tokens.append(torch.zeros(k, h.size(-1), device=h.device, dtype=h.dtype))
                masks.append(torch.ones(k, dtype=torch.bool, device=h.device))
                continue
            kb = min(k, idx.numel())
            sb = score[idx]
            _, topi = torch.topk(sb, kb, dim=0)
            pick = idx[topi]
            t = h[pick]
            if kb < k:
                pad = torch.zeros(k - kb, h.size(-1), device=h.device, dtype=h.dtype)
                t = torch.cat([t, pad], dim=0)
                mask = torch.cat([torch.zeros(kb, dtype=torch.bool, device=h.device),
                                  torch.ones(k - kb, dtype=torch.bool, device=h.device)], dim=0)
            else:
                mask = torch.zeros(k, dtype=torch.bool, device=h.device)
            tokens.append(t)
            masks.append(mask)
        return torch.stack(tokens, dim=0), torch.stack(masks, dim=0)

    def forward(self, data: Data):
        batch = data.batch
        B = int(batch.max().item()) + 1

        # ===== 节点 ESM 表征 =====
        if hasattr(data, 'res_feat') and hasattr(data, 'res_len'):
            rf = data.res_feat.to(batch.device)
            if rf.dim() == 2:
                res_feat = rf.view(B, SEQ_MAX_LEN, ESM_DIM)
            else:
                res_feat = rf
            esm_len = data.res_len.view(B).to(batch.device)
        else:
            assert self.esm is not None, 'ESM 缓存缺失且未提供在线 ESM 模型'
            esm_ids = data.esm_ids
            esm_len = data.esm_len
            if esm_ids.dim() == 1:
                Lt = SEQ_MAX_LEN + 2
                esm_ids = esm_ids.view(B, Lt).to(batch.device)
                esm_len = esm_len.view(B).to(batch.device)
            else:
                esm_ids = esm_ids.to(batch.device)
                esm_len = esm_len.to(batch.device)
            with torch.set_grad_enabled(self.esm.trainable):
                out = self.esm.model(esm_ids, repr_layers=[self.esm.repr_layer], return_contacts=False)
                reps = out['representations'][self.esm.repr_layer]
            res_feat = reps[:, 1:-1, :]  # [B, L, 1280]

        counts = torch.bincount(batch, minlength=B).tolist()
        feats_list = []
        for b in range(B):
            n_res = counts[b]
            Lb = res_feat.size(1)
            valid = min(int(esm_len[b].item()), Lb, n_res)
            take = res_feat[b, :valid, :]
            if n_res > valid:
                pad = torch.zeros(n_res - valid, ESM_DIM, device=take.device, dtype=take.dtype)
                take = torch.cat([take, pad], dim=0)
            feats_list.append(take)
        nodes_esm = torch.cat(feats_list, dim=0)  # [N, 1280]

        h0 = self.node_proj(nodes_esm)  # [N, 256]

        # ===== 边特征（RBF 或类型嵌入） =====
        if hasattr(data, 'edge_rbf'):
            e_full = self.edge_proj(data.edge_rbf.to(h0.device))  # [E, 64]
            edge_index_full = data.edge_index
        else:
            edge_index_full = data.edge_index
            edge_attr = data.edge_attr.to(h0.device).view(-1).clamp_min(0)
            num_types = int(edge_attr.max().item()) + 1 if edge_attr.numel() > 0 else 1
            self._ensure_edge_embed_capacity(num_types)
            e_full = self.edge_type_embed(edge_attr)  # [E, 64]

        # ===== 新增：边注意力，得到加权后的边表征 =====
        alpha = self.edge_attn(h0, edge_index_full, e_full)            # [E]
        e_with_attn = e_full * alpha.unsqueeze(-1)                     # [E, 64]

        # 训练期 DropEdge
        edge_index_d, e_d = edge_index_full, e_with_attn
        if self.training and DROP_EDGE_P > 0 and (not self._mc_disable_dropedge):
            try:
                edge_index_d, edge_mask = dropout_adj(
                    edge_index_full, p=DROP_EDGE_P, force_undirected=False, training=True, return_edge_mask=True
                )
                e_d = e_with_attn[edge_mask]
            except TypeError:
                edge_index_d, e_d = dropout_adj(
                    edge_index_full, e_with_attn, p=DROP_EDGE_P, force_undirected=False, training=True
                )

        # ===== 两层 GINE =====
        h = self.gine1(h0, edge_index_d, e_d)
        h = F.relu(h)
        h = self.drop(h)
        h = self.norm_g1(h)
        h = self.gine2(h, edge_index_d, e_d)
        h = F.relu(h)
        h = self.drop(h)
        h = self.norm_g2(h)
        h_gine = h

        # ===== 融合初始与GINE输出后，再进 Graph Transformer =====
        h = self.fuse(torch.cat([h0, h_gine], dim=-1))  # [N, 256]

        for l in range(GT_LAYERS):
            z = self.gt_layers[l](h, edge_index_d, e_d)  # 边注意力后的 e_d 继续参与 TransformerConv
            h = self.gt_norm1[l](h + drop_path(z, DROP_PATH_P, self.training))
            z2 = self.gt_ffn[l](h)
            h = self.gt_norm2[l](h + drop_path(z2, DROP_PATH_P, self.training))
            h = F.relu(h)
            h = self.drop(h)

        g_mean = mean_pool(h, batch)
        g_max = max_pool(h, batch)
        g_attn = self.attn_pool(h, batch)
        g_global = self.global_proj(torch.cat([g_mean, g_max, g_attn], dim=-1))

        g_tokens, g_mask = self._select_topk(h, batch, k=GRAPH_TOPK)

        return h, g_tokens, g_mask, g_global, g_mean

# =========================
# 主模型
# =========================
class PepToxModel(nn.Module):
    def __init__(self, emb_matrix: np.ndarray, esm_model, num_edge_types: int = 8):
        super().__init__()
        self.graph = GraphEncoderESM(esm_model, num_edge_types=num_edge_types)
        self.seqenc = ConvNeXtSequenceEncoder(emb_matrix, d_model=MODEL_DIM)
        self.cross = BiCrossAttention(d_model=MODEL_DIM, heads=4, layers=3)
        self.fusion = AttnFusion(d_model=MODEL_DIM)     # 新增：注意力融合
        self.cls = Classifier(d_model=MODEL_DIM)

    def encode(self, data):
        h_nodes, g_tokens, g_mask, g_global, g_mean = self.graph(data)

        seq_tokens = data.seq_tokens
        if seq_tokens.dim() == 1:
            B = getattr(data, 'num_graphs', int(data.batch.max().item()) + 1)
            L = BIGRAM_LEN
            assert seq_tokens.numel() == B * L, f'Expect seq_tokens numel {B}*{L}, got {seq_tokens.numel()}'
            seq_tokens = seq_tokens.view(B, L)

        s_tokens, s_vec0 = self.seqenc(seq_tokens)

        g_vec_ca, s_vec_ca = self.cross(g_tokens, g_mask, s_tokens)

        tokens = torch.stack([g_global, g_vec_ca, s_vec0, s_vec_ca, g_mean], dim=1)  # [B, 5, d]
        fused, _ = self.fusion(tokens)  # [B, d]
        return fused

    def forward(self, data):
        feat = self.encode(data)
        logits = self.cls(feat)
        return logits

# =========================
# 损失与指标
# =========================
def smooth_labels(y: torch.Tensor, eps: float = SMOOTH_EPS):
    if eps <= 0.0:
        return y
    return y * (1 - eps) + 0.5 * eps

class BCEFocalLoss(nn.Module):
    def __init__(self, alpha=0.25, gamma=2.0, reduction='mean', smooth_eps: float = SMOOTH_EPS):
        super().__init__()
        self.alpha = alpha
        self.gamma = gamma
        self.reduction = reduction
        self.smooth_eps = smooth_eps

    def forward(self, logits, targets):
        if self.smooth_eps > 0:
            targets = smooth_labels(targets, self.smooth_eps)
        p = torch.sigmoid(logits)
        ce = F.binary_cross_entropy_with_logits(logits, targets, reduction='none')
        p_t = p * targets + (1 - p) * (1 - targets)
        loss = ce * ((1 - p_t) ** self.gamma)
        alpha_t = self.alpha * targets + (1 - self.alpha) * (1 - targets)
        loss = alpha_t * loss
        if self.reduction == 'mean':
            return loss.mean()
        elif self.reduction == 'sum':
            return loss.sum()
        return loss

def compute_metrics(y_true, y_prob, threshold=0.5):
    y_pred = (y_prob >= threshold).astype(np.int32)
    try:
        auroc = roc_auc_score(y_true, y_prob)
    except Exception:
        auroc = 0.5
    try:
        auprc = average_precision_score(y_true, y_prob)
    except Exception:
        auprc = 0.5
    f1 = f1_score(y_true, y_pred, zero_division=0)
    mcc = matthews_corrcoef(y_true, y_pred) if len(np.unique(y_true)) > 1 else 0.0
    se = recall_score(y_true, y_pred, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    sp = tn / (tn + fp + 1e-8)
    return dict(AUROC=auroc, AUPRC=auprc, F1=f1, MCC=mcc, SE=se, SP=sp)

def find_best_threshold(y_true, y_prob, mode='mcc', min_sp: float = MIN_SP_FOR_THR):
    candidates = np.linspace(0.05, 0.95, 181)
    best_t, best_v = 0.5, -1.0
    for t in candidates:
        m = compute_metrics(y_true, y_prob, threshold=t)
        if (min_sp is not None) and (m['SP'] < min_sp):
            continue
        if mode == 'mcc':
            v = m['MCC']
        elif mode in ('youden', 'j'):
            v = m['SE'] + m['SP'] - 1
        elif mode == 'f1':
            v = m['F1']
        else:
            v = 0.5 * (m['SE'] + m['SP'])
        if v > best_v:
            best_v, best_t = v, t
    if best_v < 0:
        best_t, _ = max(((t, compute_metrics(y_true, y_prob, threshold=t)['MCC'])
                         for t in candidates), key=lambda x: x[1])
    return best_t

class TempScaling(nn.Module):
    def __init__(self):
        super().__init__()
        self.log_t = nn.Parameter(torch.zeros(1))

    def forward(self, logits):
        T = self.log_t.exp()
        return logits / T

    @torch.no_grad()
    def temperature(self, clamp: Tuple[float, float] = (T_MIN, T_MAX)):
        T = self.log_t.exp()
        if clamp is not None:
            T = T.clamp(clamp[0], clamp[1])
        return float(T.item())

    def fit(self, val_logits: torch.Tensor, val_labels: torch.Tensor, max_iter: int = 50):
        nll = nn.BCEWithLogitsLoss()
        opt = torch.optim.LBFGS([self.log_t], lr=0.1, max_iter=max_iter)

        def closure():
            opt.zero_grad(set_to_none=True)
            loss = nll(self.forward(val_logits), val_labels)
            reg = 1e-4 * (self.log_t ** 2)
            (loss + reg).backward()
            return loss + reg

        opt.step(closure)
        return self.temperature()

class EMA:
    def __init__(self, model, decay=EMA_DECAY):
        self.decay = decay
        self.shadow = {}
        self.backup = {}
        for n, p in model.named_parameters():
            if p.requires_grad:
                self.shadow[n] = p.data.clone()

    def update(self, model):
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if n not in self.shadow:
                self.shadow[n] = p.data.detach().clone()
            else:
                self.shadow[n].mul_(self.decay).add_(p.data, alpha=1 - self.decay)

    def apply(self, model):
        self.backup = {}
        for n, p in model.named_parameters():
            if not p.requires_grad:
                continue
            if n not in self.shadow:
                self.shadow[n] = p.data.detach().clone()
            self.backup[n] = p.data.detach().clone()
            p.data.copy_(self.shadow[n])

    def restore(self, model):
        for n, p in model.named_parameters():
            if n in self.backup:
                p.data.copy_(self.backup[n])
        self.backup = {}

def feature_mixup(feat: torch.Tensor, y: torch.Tensor, alpha: float = MIXUP_ALPHA):
    if feat.size(0) < 2 or alpha <= 0:
        return feat, y
    lam = float(np.random.beta(alpha, alpha))
    lam = max(lam, 1.0 - lam)
    index = torch.randperm(feat.size(0), device=feat.device)
    mixed_feat = lam * feat + (1.0 - lam) * feat[index]
    y_mix = lam * y + (1.0 - lam) * y[index]
    return mixed_feat, y_mix

def predict_mc_dropout(model, loader, T: float, n_passes: int = 10, disable_dropedge: bool = True):
    model.train()
    old_flag = None
    if disable_dropedge and hasattr(model, 'graph'):
        old_flag = model.graph._mc_disable_dropedge
        model.graph._mc_disable_dropedge = True

    all_collect = []
    with torch.no_grad():
        for _ in range(n_passes):
            probs_pass = []
            for batch in loader:
                batch = batch.to(DEVICE)
                with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                    logits = model(batch)
                    prob = torch.sigmoid(logits / T)
                probs_pass.append(prob.detach().cpu().numpy())
            all_collect.append(np.concatenate(probs_pass, axis=0))

    model.eval()
    if old_flag is not None:
        model.graph._mc_disable_dropedge = old_flag
    return np.mean(np.stack(all_collect, axis=0), axis=0)

# =========================
# 10 折交叉验证（合并训练）+ 外部测试评估
# =========================
def run_cv_with_external():
    print('\n===== 10-Fold CV on MERGED(train+test) + External Independent Test =====')
    set_seed()

    # 1) 载入表与图缓存
    df_train = pd.read_csv(CSV_TRAIN)
    df_test  = pd.read_csv(CSV_TEST)
    df_merged = pd.concat([df_train, df_test], axis=0, ignore_index=True)

    comp_tr, edges_tr, y_tr = load_graph_split(TRAIN_DIR)
    comp_te, edges_te, y_te = load_graph_split(TEST_DIR)
    comp_merged, edges_merged, y_merged = concat_graph_splits(comp_tr, edges_tr, y_tr, comp_te, edges_te, y_te)

    # 外部测试
    df_ext = pd.read_csv(CSV_INDEP)
    comp_ext, edges_ext, y_ext = load_graph_split(INDEP_DIR)

    # 对齐性检查
    assert len(df_merged) == len(y_merged) == len(comp_merged) == len(edges_merged), '合并训练集样本数不一致'
    assert len(df_ext) == len(y_ext) == len(comp_ext) == len(edges_ext), '外部测试集样本数不一致'

    # 2) ESM 缓存/在线
    cache_tr = maybe_load_esm_cache(ESM_CACHE_TRAIN)
    cache_te = maybe_load_esm_cache(ESM_CACHE_TEST)
    cache_merged = concat_esm_cache(cache_tr, cache_te)

    cache_ext = maybe_load_esm_cache(ESM_CACHE_INDEP)

    needs_online_esm = (cache_merged is None) or (cache_ext is None)
    if needs_online_esm:
        print('[ESM] 部分数据无缓存，将启用在线 ESM（需 fair-esm 已安装）')
        esm_model, esm_alphabet = load_esm(ESM_MODEL_NAME, ESM_TRAINABLE)
        esm_model = esm_model.to(DEVICE)
        esm_tok_to_idx = esm_alphabet.tok_to_idx
        esm_pad_idx = esm_alphabet.padding_idx
        esm_bos_idx = getattr(esm_alphabet, 'cls_idx', esm_tok_to_idx.get('<cls>', 0))
        esm_eos_idx = getattr(esm_alphabet, 'eos_idx', esm_tok_to_idx.get('<eos>', 0))
    else:
        print('[ESM] 训练合并集与外部集均使用缓存')
        esm_model = None
        esm_tok_to_idx, esm_pad_idx, esm_bos_idx, esm_eos_idx = {}, 0, 0, 0

    # 3) 10 折划分（在合并训练集上）
    y_labels = df_merged['label'].values.astype(np.int64)
    skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=SEED)

    # OOF 收集（合并训练集）
    oof_prob = np.zeros(len(df_merged), dtype=np.float32)
    oof_thr  = np.zeros(10, dtype=np.float32)
    oof_temp = np.zeros(10, dtype=np.float32)
    fold_metrics = []

    # 外部测试：每折预测收集
    ext_probs_per_fold = []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(np.arange(len(df_merged)), y_labels), 1):
        print(f'\n--- Fold {fold}/10 ---')
        df_tr = df_merged.iloc[tr_idx].reset_index(drop=True)
        df_va = df_merged.iloc[va_idx].reset_index(drop=True)

        # 4) 训练当折的 bigram 词向量（仅训练折）
        w2v_path = os.path.join('outmodel/full', f'merged_fold{fold}_w2v_bigram_96.model')
        tok2idx, emb_mat = train_cbow_embeddings(df_tr['sequence'].tolist(), w2v_path, vector_size=SEQ_EMB_DIM)

        # 5) 构建 Dataset（合并训练：用同一 tok2idx）
        ds_full = GraphSeqDataset(
            df_merged, comp_merged, edges_merged, y_merged, tok2idx,
            esm_tok_to_idx=esm_tok_to_idx, esm_pad_idx=esm_pad_idx,
            esm_bos_idx=esm_bos_idx, esm_eos_idx=esm_eos_idx,
            res_emb=(cache_merged['emb'] if cache_merged is not None else None),
            res_len=(cache_merged['len'] if cache_merged is not None else None)
        )
        subset_train = torch.utils.data.Subset(ds_full, tr_idx.tolist())
        subset_val   = torch.utils.data.Subset(ds_full, va_idx.tolist())

        loader_train = DataLoader(subset_train, batch_size=BATCH_SIZE, shuffle=True)
        loader_val   = DataLoader(subset_val,   batch_size=BATCH_SIZE, shuffle=False)

        # 外部测试 Dataset（注意：用训练折的 tok2idx，未知 bigram → UNK）
        ds_ext = GraphSeqDataset(
            df_ext, comp_ext, edges_ext, y_ext, tok2idx,
            esm_tok_to_idx=esm_tok_to_idx, esm_pad_idx=esm_pad_idx,
            esm_bos_idx=esm_bos_idx, esm_eos_idx=esm_eos_idx,
            res_emb=(cache_ext['emb'] if cache_ext is not None else None),
            res_len=(cache_ext['len'] if cache_ext is not None else None)
        )
        loader_ext = DataLoader(ds_ext, batch_size=BATCH_SIZE, shuffle=False)

        # 6) 模型与损失
        model = PepToxModel(emb_mat, esm_model).to(DEVICE)

        n_pos = float(df_tr['label'].sum())
        n_neg = float(len(df_tr) - n_pos)
        alpha = n_neg / (n_pos + n_neg + 1e-8)
        if USE_FOCAL:
            criterion = BCEFocalLoss(alpha=alpha, gamma=FOCAL_GAMMA, reduction='mean', smooth_eps=SMOOTH_EPS)
        else:
            pos_weight = torch.tensor([n_neg / max(1.0, n_pos)], dtype=torch.float32, device=DEVICE)
            base_bce = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
            class SmoothedBCE(nn.Module):
                def __init__(self, base, eps): super().__init__(); self.base=base; self.eps=eps
                def forward(self, logits, targets):
                    targets = smooth_labels(targets, self.eps)
                    return self.base(logits, targets)
            criterion = SmoothedBCE(base_bce, SMOOTH_EPS)

        optimizer = torch.optim.AdamW(
            model.parameters(),
            lr=(CONST_LR if USE_CONST_LR else LR),
            weight_decay=WEIGHT_DECAY
        )

        if USE_CONST_LR:
            scheduler = None
        else:
            def lr_lambda(ep):
                if ep < WARMUP_EPOCHS: return float(ep + 1) / WARMUP_EPOCHS
                t = (ep - WARMUP_EPOCHS) / max(1, (EPOCHS - WARMUP_EPOCHS))
                return 0.3 + 0.7 * 0.5 * (1 + math.cos(math.pi * t))
            scheduler = LambdaLR(optimizer, lr_lambda=lr_lambda)

        scaler = torch.cuda.amp.GradScaler(enabled=torch.cuda.is_available())
        ema = EMA(model, decay=EMA_DECAY)

        # SWA（可选）
        if USE_SWA:
            swa_model = AveragedModel(model).to(DEVICE)
            swa_start_epoch = max(1, int(SWA_START_FRAC * EPOCHS))
            swa_scheduler = SWALR(optimizer, swa_lr=(SWA_LR if USE_CONST_LR else LR * SWA_LR_FRAC))
        else:
            swa_model = None
            swa_start_epoch = 10 ** 9
            swa_scheduler = None

        best_score = -1.0  # 保存依据：0.5*(AUROC + AUPRC)
        best_path = os.path.join('outmodel/full', f'cv10_merged_fold{fold}_best.pt')
        patience = PATIENCE
        best_thresh = 0.5
        best_T = 1.0

        # 7) 训练
        for epoch in range(1, EPOCHS + 1):
            if epoch == 6:
                model.seqenc.embedding.weight.requires_grad = True

            model.train()
            train_losses = []
            for batch in loader_train:
                batch = batch.to(DEVICE)
                optimizer.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                    if MIXUP_PROB > 0 and random.random() < MIXUP_PROB and getattr(batch, 'num_graphs', None) and batch.num_graphs > 1:
                        feat = model.encode(batch)
                        feat_mix, y_mix = feature_mixup(feat, batch.y, MIXUP_ALPHA)
                        logits = model.cls(feat_mix)
                        loss = criterion(logits, y_mix)
                    else:
                        logits = model(batch)
                        loss = criterion(logits, batch.y)

                scaler.scale(loss).backward()
                nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
                scaler.step(optimizer)
                scaler.update()
                train_losses.append(loss.item())
                ema.update(model)

            # 验证（EMA 权重）
            model.eval()
            ema.apply(model)

            val_true, val_logits_list = [], []
            with torch.no_grad():
                for batch in loader_val:
                    batch = batch.to(DEVICE)
                    with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                        logits = model(batch)
                    val_logits_list.append(logits.detach().float().cpu().numpy())
                    val_true.append(batch.y.detach().cpu().numpy())

            val_logits = np.concatenate(val_logits_list, axis=0)
            val_true = np.concatenate(val_true, axis=0)

            # 温度缩放 + 阈值搜索（仅用验证折）
            temp_scaler = TempScaling().to(DEVICE)
            T = temp_scaler.fit(torch.from_numpy(val_logits).to(DEVICE),
                                torch.from_numpy(val_true).to(DEVICE))
            T = max(T_MIN, min(T, T_MAX))

            val_probs_cal = torch.sigmoid(torch.from_numpy(val_logits).to(DEVICE) / T).cpu().numpy()
            best_thresh_tmp = find_best_threshold(val_true, val_probs_cal, mode='mcc', min_sp=MIN_SP_FOR_THR)
            metrics = compute_metrics(val_true, val_probs_cal, threshold=best_thresh_tmp)

            val_score = 0.5 * (metrics['AUROC'] + metrics['AUPRC'])
            train_loss = float(np.mean(train_losses))
            cur_lr = optimizer.param_groups[0]['lr']
            print(
                f'Epoch {epoch:02d} | LR {cur_lr:.2e} | TrainLoss {train_loss:.4f} | Val AUROC {metrics["AUROC"]:.4f} '
                f'AUPRC {metrics["AUPRC"]:.4f} F1 {metrics["F1"]:.4f} MCC {metrics["MCC"]:.4f} '
                f'SE {metrics["SE"]:.4f} SP {metrics["SP"]:.4f} | T {T:.3f} | thr {best_thresh_tmp:.2f}'
            )

            if val_score > best_score:
                best_score = val_score
                best_thresh = float(best_thresh_tmp)
                best_T = float(T)
                torch.save({'model': model.state_dict(),
                            'meta': dict(epoch=epoch, score=best_score, thr=best_thresh, temp=best_T,
                                         auroc=metrics["AUROC"], auprc=metrics["AUPRC"])} ,
                           best_path)
                patience = PATIENCE
                print(f'New best (EMA) model saved score {best_score:.4f}')
            else:
                patience -= 1
                if patience <= 0:
                    print('Early stopping')
                    ema.restore(model)
                    break

            ema.restore(model)

            # 学习率步进 + SWA 累积
            if USE_SWA and epoch >= swa_start_epoch:
                swa_model.update_parameters(model)
                swa_scheduler.step()
            elif (not USE_CONST_LR) and (scheduler is not None):
                scheduler.step()

        # 8) 合并训练的 OOF 与外部测试评估
        ckpt = torch.load(best_path, map_location=DEVICE)
        model.load_state_dict(ckpt['model'])
        meta = ckpt.get('meta', {})
        best_thresh = float(meta.get('thr', best_thresh))
        best_T = float(meta.get('temp', best_T))
        best_T = max(T_MIN, min(best_T, T_MAX))
        oof_thr[fold-1]  = best_thresh
        oof_temp[fold-1] = best_T

        # OOF 概率（验证折）
        model.eval()
        val_probs_list = []
        with torch.no_grad():
            if N_MC_TEST and N_MC_TEST > 1:
                val_loader_eval = DataLoader(subset_val, batch_size=BATCH_SIZE, shuffle=False)
                val_probs = predict_mc_dropout(model, val_loader_eval, best_T, n_passes=N_MC_TEST,
                                               disable_dropedge=MC_DISABLE_DROPEDGE)
                val_probs_list.append(val_probs)
            else:
                for batch in loader_val:
                    batch = batch.to(DEVICE)
                    with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                        logits = model(batch)
                        prob = torch.sigmoid(logits / best_T)
                    val_probs_list.append(prob.detach().cpu().numpy())
        val_probs_final = np.concatenate(val_probs_list, axis=0)
        oof_prob[va_idx] = val_probs_final

        # 折内指标
        m_fold = compute_metrics(df_merged['label'].values[va_idx].astype(np.int32),
                                 val_probs_final, threshold=best_thresh)
        print(f'[Fold {fold} OOF] AUROC {m_fold["AUROC"]:.4f} | AUPRC {m_fold["AUPRC"]:.4f} '
              f'| F1 {m_fold["F1"]:.4f} | MCC {m_fold["MCC"]:.4f} | SE {m_fold["SE"]:.4f} | SP {m_fold["SP"]:.4f}')
        fold_metrics.append(m_fold)

        # 外部测试预测（仅评估，不参与任何选择）
        ext_probs_list = []
        with torch.no_grad():
            if N_MC_TEST and N_MC_TEST > 1:
                ext_probs = predict_mc_dropout(model, loader_ext, best_T, n_passes=N_MC_TEST,
                                               disable_dropedge=MC_DISABLE_DROPEDGE)
                ext_probs_list.append(ext_probs)
            else:
                for batch in loader_ext:
                    batch = batch.to(DEVICE)
                    with torch.cuda.amp.autocast(enabled=torch.cuda.is_available()):
                        logits = model(batch)
                        prob = torch.sigmoid(logits / best_T)
                    ext_probs_list.append(prob.detach().cpu().numpy())
        ext_probs_final = np.concatenate(ext_probs_list, axis=0)
        ext_probs_per_fold.append(ext_probs_final)

        # 保存该折外部预测
        out_ext_fold = os.path.join('outpred/full', f'cv10_external_fold{fold}.csv')
        pd.DataFrame(dict(
            y_true=df_ext['label'].values.astype(np.int32),
            y_prob=ext_probs_final,
            y_pred=(ext_probs_final >= best_thresh).astype(np.int32)  # 使用该折在验证集上得到的阈值
        )).to_csv(out_ext_fold, index=False)
        print(f'Saved external predictions (fold {fold}) to {out_ext_fold}')

        # 保存该折 OOF
        out_fold_csv = os.path.join('outpred/full', f'cv10_merged_fold{fold}.csv')
        pd.DataFrame(dict(
            idx=va_idx,
            y_true=df_merged['label'].values[va_idx].astype(np.int32),
            y_prob=val_probs_final,
            y_pred=(val_probs_final >= best_thresh).astype(np.int32)
        )).to_csv(out_fold_csv, index=False)
        print(f'Saved OOF (fold {fold}) to {out_fold_csv}')

    # 9) 合并训练：OOF 汇总
    avg_thr = float(np.mean(oof_thr))
    avg_T   = float(np.mean(oof_temp))
    m_oof = compute_metrics(df_merged['label'].values.astype(np.int32), oof_prob, threshold=avg_thr)

    print('\n===== MERGED(train+test) | 10-Fold OOF =====')
    print(f'OOF AUROC {m_oof["AUROC"]:.4f} | AUPRC {m_oof["AUPRC"]:.4f} | F1 {m_oof["F1"]:.4f} '
          f'| MCC {m_oof["MCC"]:.4f} | SE {m_oof["SE"]:.4f} | SP {m_oof["SP"]:.4f} | thr_mean {avg_thr:.3f} | T_mean {avg_T:.3f}')

    keys = ["AUROC", "AUPRC", "F1", "MCC", "SE", "SP"]
    means = {k: float(np.mean([m[k] for m in fold_metrics])) for k in keys}
    stds  = {k: float(np.std([m[k] for m in fold_metrics], ddof=1)) for k in keys}
    print('Per-fold OOF mean ± std:')
    for k in keys:
        print(f'  {k}: {means[k]:.4f} ± {stds[k]:.4f}')

    # 保存 OOF
    out_oof_csv = os.path.join('outpred/full', f'cv10_merged_oof.csv')
    pd.DataFrame(dict(
        y_true=df_merged['label'].values.astype(np.int32),
        y_prob=oof_prob,
        y_pred=(oof_prob >= avg_thr).astype(np.int32)
    )).to_csv(out_oof_csv, index=False)
    print(f'Saved OOF predictions to {out_oof_csv}')

    # 10) 外部测试：折均集成评估（概率平均），阈值用折阈值的均值（不在外部集上再调参）
    ext_probs_per_fold = np.stack(ext_probs_per_fold, axis=0)  # [K, N_ext]
    ext_prob_ens = ext_probs_per_fold.mean(axis=0)
    thr_ens = avg_thr

    m_ext_ens = compute_metrics(df_ext['label'].values.astype(np.int32), ext_prob_ens, threshold=thr_ens)
    print('\n===== External Independent Test (fold-ensemble) =====')
    print(f'Ext AUROC {m_ext_ens["AUROC"]:.4f} | AUPRC {m_ext_ens["AUPRC"]:.4f} | F1 {m_ext_ens["F1"]:.4f} '
          f'| MCC {m_ext_ens["MCC"]:.4f} | SE {m_ext_ens["SE"]:.4f} | SP {m_ext_ens["SP"]:.4f} | thr_ens {thr_ens:.3f}')

    out_ext_ens = os.path.join('outpred/full', 'cv10_external_ensemble.csv')
    pd.DataFrame(dict(
        y_true=df_ext['label'].values.astype(np.int32),
        y_prob=ext_prob_ens,
        y_pred=(ext_prob_ens >= thr_ens).astype(np.int32)
    )).to_csv(out_ext_ens, index=False)
    print(f'Saved external ensemble predictions to {out_ext_ens}')

    # 汇总保存
    summary_path = os.path.join('outlog/full', 'cv10_merged_with_external_summary.json')
    with open(summary_path, 'w', encoding='utf-8') as f:
        json.dump({
            'merged_oof_metrics': m_oof,
            'avg_threshold': avg_thr,
            'avg_temperature': avg_T,
            'oof_per_fold_means': means,
            'oof_per_fold_stds': stds,
            'external_ensemble_metrics': m_ext_ens
        }, f, ensure_ascii=False, indent=2)
    print(f'Saved summary to {summary_path}')


if __name__ == '__main__':
    run_cv_with_external()
