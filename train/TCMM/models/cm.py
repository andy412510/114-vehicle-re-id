import collections
import numpy as np
from abc import ABC
import torch
import torch.nn.functional as F
from torch import nn, autograd


class CM_Hard(autograd.Function):

    @staticmethod
    def forward(ctx, inputs, targets, features, momentum):
        ctx.features = features  # prototype
        ctx.momentum = momentum
        ctx.save_for_backward(inputs, targets)
        outputs = inputs.mm(ctx.features.t())  # Similarity between batch feature and prototype

        return outputs

    @staticmethod
    def backward(ctx, grad_outputs):
        inputs, targets = ctx.saved_tensors
        grad_inputs = None
        if ctx.needs_input_grad[0]:  # True
            grad_inputs = grad_outputs.mm(ctx.features)

        batch_centers = collections.defaultdict(list)
        for instance_feature, index in zip(inputs, targets.tolist()):
            batch_centers[index].append(instance_feature)

        for index, features in batch_centers.items():
            distances = []
            for feature in features:
                distance = feature.unsqueeze(0).mm(ctx.features[index].unsqueeze(0).t())[0][0]
                distances.append(distance.cpu().numpy())

            median = np.argmin(np.array(distances))
            ctx.features[index] = ctx.features[index] * ctx.momentum + (1 - ctx.momentum) * features[median]
            ctx.features[index] /= ctx.features[index].norm()

        return grad_inputs, None, None, None


def cm_hard(inputs, indexes, features, momentum=0.5):
    return CM_Hard.apply(inputs, indexes, features, torch.Tensor([momentum]).to(inputs.device))


def _dedup_pick(cand_idx, labels_np, k):
    """Most-similar instance per distinct cluster (first hit in similarity order);
    -1 outliers count individually. Falls back to plain order if fewer than k
    distinct clusters are available among the candidates."""
    picked, seen = [], set()
    for j in cand_idx:
        lab = labels_np[j]
        if lab == -1 or lab not in seen:
            if lab != -1:
                seen.add(lab)
            picked.append(j)
            if len(picked) == k:
                return picked
    for j in cand_idx:  # fallback fill, keeps hardest order
        if j not in picked:
            picked.append(j)
            if len(picked) == k:
                break
    return picked


def anchor(batch_input, batch_labels, indexes, feature_memory, k, temp, momentum, neg_dedup=False,
           ignore_outliers=False, pos_select='hardest', neg_select='hard'):
    """
    The anchor contrastive loss implementation in our paper.(Andy Zhu)
    The idea is to find the hardest same cluster sample as positive sample. (the minimum cosine similarity)
    And find K hard different cluster samples as negative samples. (the maximum cosine similarity)
    Finally, update feature memory by momentum update.

    Note: this branch (wo_ban_list) has the jaccard ban list removed, so every
    out-of-cluster instance is eligible as a hard negative.

    ignore_outliers: drop DBSCAN outliers (pseudo label -1) from the negative pool.
    Positives are unaffected either way, since batch labels never contain -1.

    pos_select: which same-cluster instance becomes the positive.
      'hardest' (default) -> least similar, i.e. the rule the paper describes.
      'random'            -> uniformly drawn from the same-cluster pool.
      'easiest'           -> most similar.
    'hardest' consumes no RNG, so it stays bit-identical to the pre-flag code.

    neg_select: how the k negatives are drawn from the different-label pool.
      'hard' (default) -> the k most similar, i.e. the rule the paper describes
                          (with neg_dedup, at most one per pseudo cluster).
      'random'         -> k drawn uniformly without replacement (with replacement
                          only if the pool is smaller than k).
    'hard' consumes no RNG, so the default path is unchanged.
    """
    instance_m = feature_memory.features.clone().detach()
    mat = torch.matmul(batch_input, instance_m.transpose(0, 1))
    labels_np = feature_memory.labels.cpu().numpy().astype(np.int64) if neg_dedup else None
    cand_pool = min(2048, mat.size(1))
    positives = []
    negatives = []
    for i in range(batch_labels.size(0)):
        pos_labels = (feature_memory.labels == batch_labels[i])
        pos = mat[i, pos_labels]
        if pos_select == 'hardest':
            positives.append(pos[torch.argmin(pos)])
        elif pos_select == 'easiest':
            positives.append(pos[torch.argmax(pos)])
        elif pos_select == 'random':
            r = torch.randint(0, pos.numel(), (1,), device=pos.device)
            positives.append(pos[r].squeeze())
        else:
            raise ValueError("unknown pos_select {!r}".format(pos_select))
        if ignore_outliers:
            neg_labels = torch.logical_and(feature_memory.labels != batch_labels[i],
                                           feature_memory.labels != -1)  # ignore -1
        else:
            neg_labels = (feature_memory.labels != batch_labels[i])  # pseudo labels w/ -1
        row = mat[i]
        if neg_select == 'random':
            pool = row[neg_labels]
            n = pool.size(0)
            # indices are built on CPU: torch.randperm on a non-default CUDA
            # device trips radix_sort (cudaErrorInvalidDevice) under DataParallel
            # on torch 1.8. This mirrors trainers_baseline.py, which does the same.
            if n >= k:
                idx = pool[torch.randperm(n)[:k]]
            else:
                idx = pool[torch.randint(0, n, (k,))]
        elif neg_dedup:
            # at most one (the hardest) instance per cluster: same-identity fragments
            # occupy few clusters, so false-negative repulsion is capped near K=4 levels
            masked = row.masked_fill(~neg_labels, -2.)
            cand_idx = torch.topk(masked, cand_pool)[1].cpu().numpy()
            sel = _dedup_pick(cand_idx, labels_np, k)
            idx = masked[torch.as_tensor(sel, device=masked.device)]
        else:
            neg = torch.sort(row[neg_labels], descending=True)[0]
            idx = neg[:k]
        negatives.append(idx)
    positives = torch.stack(positives)
    positives = positives.view(-1,1)
    negatives = torch.stack(negatives)
    anchor_out = torch.cat((positives, negatives), dim=1) / temp

    with torch.no_grad():
        for data, index in zip(batch_input, indexes):
            feature_memory.features[index] = momentum * feature_memory.features[index] + (1.-momentum) * data
            feature_memory.features[index] /= feature_memory.features[index].norm()
    return anchor_out


def patch_refine(inputs_tuple, patch_rate, temp, positive_rate):
    cls = inputs_tuple[1].unsqueeze(1)
    part = inputs_tuple[2].unsqueeze(1)
    tokens = inputs_tuple[3]
    mat = (torch.einsum("bxd,byd->bxy", [cls, tokens]) + torch.einsum("bxd,byd->bxy", [part, tokens]))/2
    B = cls.size(0)
    rate = int(tokens.size(1) * patch_rate)
    positives = []
    negatives = []

    """
    Implementing the ability to customize the number of positive samples.
    Performance is lower compared to the simplest implementation. 
    Unsure of where the issue lies.
    """
    # patch_out = []
    # for i in range(B):
    #     sort_mat = torch.sort(mat[i, :])[0]
    #     positives.append(sort_mat[0, -positive_rate:])  # most similar
    #     negatives.append(sort_mat[0, :rate])  # most dissimilar
    # positives = torch.stack(positives)
    # negatives = torch.stack(negatives)
    # for i in range(positive_rate):
    #     out = torch.cat((positives[:, i].unsqueeze(1), negatives), dim=1) / temp
    #     patch_out.append(out)
    # patch_out = torch.stack(patch_out)
    # return patch_out

    """
    The simplest but not recommended way.
    Currently, no solution has been found.
    """
    positives2 = []
    positives3 = []

    for i in range(B):
        sort_mat = torch.sort(mat[i,:])[0]
        negatives.append(sort_mat[0, :rate])  # most dissimilar
        positives.append(sort_mat[0, -1])  # most similar
        positives2.append(sort_mat[0, -2])
        positives3.append(sort_mat[0, -3])

    positives = torch.stack(positives).unsqueeze(1)
    positives2 = torch.stack(positives2).unsqueeze(1)
    positives3 = torch.stack(positives3).unsqueeze(1)

    negatives = torch.stack(negatives).squeeze(1)
    patch_out = torch.cat((positives, negatives), dim=1) / temp
    patch_out2 = torch.cat((positives2, negatives), dim=1) / temp
    patch_out3 = torch.cat((positives3, negatives), dim=1) / temp

    return patch_out, patch_out2, patch_out3



class ClusterMemory(nn.Module, ABC):
    def __init__(self, num_features, num_samples, temp=0.05, momentum=0.2, use_hard=False):
        super(ClusterMemory, self).__init__()
        self.num_features = num_features
        self.num_samples = num_samples

        self.momentum = momentum
        self.temp = temp
        self.use_hard = use_hard
        self.criterion = nn.CrossEntropyLoss()
        self.register_buffer('features', torch.zeros(num_samples, num_features))

    def forward(self, inputs_tuple, targets, indexes, feature_memory, k, patch_rate, positive_rate):

        inputs = inputs_tuple[0]
        inputs = F.normalize(inputs, dim=1).to(inputs.device)  # batch data
        contrast_targets = torch.zeros([targets.size(0)]).to(inputs.device).long()

        patch_out, patch_out2, patch_out3 = patch_refine(inputs_tuple, patch_rate, self.temp, positive_rate)
        patch_loss = self.criterion(patch_out, contrast_targets)

        # patch_loss = 0
        # patch_out = path_refine(inputs_tuple, patch_rate, self.temp, positive_rate)
        # for i in range(patch_out.size(0)):
        #     patch_loss = patch_loss + self.criterion(patch_out[i,:], contrast_targets)

        # loss_terms selects which of the paper's three terms are summed:
        #   anc -> anchor_loss, tok -> patch_loss, pro -> cluster prototype loss
        # default is all three; set via --loss-terms so ablations need no code edit.
        terms = getattr(self, 'loss_terms', ('anc', 'tok', 'pro'))

        total = 0.
        if 'tok' in terms:
            total = total + patch_loss

        if 'anc' in terms:
            anchor_out = anchor(inputs, targets, indexes, feature_memory, k, self.temp, self.momentum,
                                neg_dedup=getattr(self, 'neg_dedup', False),
                                ignore_outliers=getattr(self, 'ignore_outliers', False),
                                pos_select=getattr(self, 'pos_select', 'hardest'),
                                neg_select=getattr(self, 'neg_select', 'hard'))
            total = total + self.criterion(anchor_out, contrast_targets)

        if 'pro' in terms:
            if not self.use_hard:
                # there is no soft/mean-centroid path in this file; the old code fell
                # through to `outputs /= self.temp` and raised NameError instead
                raise NotImplementedError("L_pro requires use_hard=True (cm_hard is the only path)")
            outputs = cm_hard(inputs, targets, self.features, self.momentum)
            outputs = outputs / self.temp
            total = total + F.cross_entropy(outputs, targets)

        return total


#                           佛祖保佑，Bug全修
# //                            _ooOoo_
# //                           o8888888o
# //                           88" . "88
# //                           (| -_- |)
# //                            O\ = /O
# //                        ____/`---'\____
# //                      .   ' \\| |// `.
# //                       / \\||| : |||// \
# //                     / _||||| -:- |||||- \
# //                       | | \\\ - /// | |
# //                     | \_| ''\---/'' | |
# //                      \ .-\__ `-` ___/-. /
# //                   ___`. .' /--.--\ `. . __
# //                ."" '< `.___\_<|>_/___.' >'"".
# //               | | : `- \`.;`\ _ /`;.`/ - ` : | |
# //                 \ \ `-. \_ __\ /__ _/ .-` / /
# //         ======`-.____`-.___\_____/___.-`____.-'======
# //                            `=---='
