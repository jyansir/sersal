from typing import Optional

import sys
import math
import argparse
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

from sklearn.mixture import GaussianMixture
from scipy.spatial import distance
from scipy import stats

from .utils import *
from .models import FTTransformer, T2GFormer

DATASET_LIST = list(DATASETS.keys())

parser = argparse.ArgumentParser()
parser.add_argument('--batch_size', default=64, type=int, help='train batchsize') 
# DivideMix Hyper-parameters (fixed)
parser.add_argument('--lr', '--learning_rate', default=1e-4, type=float, help='initial learning rate')
parser.add_argument('--alpha', default=4, type=float, help='parameter for Beta')
# DivideMix Hyper-parameters to be tuned using train data subset
parser.add_argument('--lambda_u', default=25, type=float, help='weight for unsupervised loss')
parser.add_argument('--p_threshold', default=0.5, type=float, help='clean probability threshold')
parser.add_argument('--T', default=1.0, type=float, help='sharpening temperature')
# set if training data is too large
parser.add_argument('--train_ratio', default=1.0, type=float, help='ratio of used training data')
# training args
parser.add_argument('--num_epochs', default=300, type=int)
parser.add_argument('--seed', default=123, type=int)
parser.add_argument('--dataset', default='LI', type=str, choices=DATASET_LIST)
# model args
parser.add_argument('--n_layers', default=3, type=int)
parser.add_argument('--model_cls', default='ftt', choices=['ftt', 't2g'], type=str)
args = parser.parse_args()


def linear_rampup(current, warm_up, rampup_length=16):
    current = np.clip((current-warm_up) / rampup_length, 0.0, 1.0)
    return args.lambda_u*float(current)

def semi_loss(outputs_x, targets_x, outputs_u, targets_u, epoch, warm_up):
    probs_x = torch.stack([1 - outputs_x.sigmoid(), outputs_x.sigmoid()], dim=1)
    probs_u = torch.stack([1 - outputs_u.sigmoid(), outputs_u.sigmoid()], dim=1)

    Lx = -torch.mean(torch.sum(torch.log(probs_x + EPS) * targets_x, dim=1))
    Lu = torch.mean((probs_u - targets_u)**2)

    return Lx, Lu, linear_rampup(epoch,warm_up)

def neg_entropy(outputs: torch.Tensor):
    if outputs.ndim == 1:
        probs = outputs.sigmoid()
        return torch.mean(torch.log(probs + EPS) * probs + torch.log(1 - probs + EPS) * (1 - probs))
    else:
        probs = outputs.softmax(-1)
        return torch.mean(torch.sum(probs.log() * probs, dim=1))

# def soft_cross_entropy(input, soft_label):
#     if input.ndim == 2:
#         return torch.mean(-torch.sum(soft_label * torch.log(input), dim=1))
#     elif input.ndim == 1:
#         return F.binary_cross_entropy(input, soft_label)

def unlabeled_loss(input, target):
    return torch.mean((input - target)**2)

# def augment(x: torch.Tensor, atype='rand_mask'):
#     # x (tabular embedding): b, f, d
#     b, f, d = x.shape
#     assert atype in ['rand_mask', 'white_noise']
#     if atype == 'rand_mask':
#         noise_ratio = 0.2
#         zero_mask = np.random.random((b,f,d)) < noise_ratio
#         # zero out features
#         return x * torch.from_numpy(1 - zero_mask).float().to(x.device)
#     elif atype == 'white_noise':
#         noise_ratio = 0.05
#         return x + torch.rand_like(x, device=x.device) * noise_ratio
#     else:
#         raise NotImplementedError

def sharpen(probs: torch.Tensor, temp=1):
    if probs.shape[1] > 1:
        probs_pow = probs.pow(1 / temp)
        probs = probs_pow / probs_pow.sum(dim=1, keepdim=True)
    else:
        probs = torch.div(probs.pow(1 / temp), probs.pow(1 / temp) + (1 - probs).pow(1 / temp))
    return probs

def one_hot(labels: torch.Tensor, n_classes: Optional[int] = None):
    assert labels.ndim == 1 and labels.dtype == torch.int64
    if n_classes is None:
        return labels.float()
    else:
        return torch.zeros(labels.shape[0], n_classes).scatter_(1, labels.view(-1,1).long(), 1)

def warmup(epoch, net, optimizer, dataloader):
    num_iter = len(dataloader)
    net.train()
    for i, (inputs, labels) in enumerate(dataloader):
        inputs, labels = inputs.cuda(), labels.cuda()
        optimizer.zero_grad()
        outputs = net(inputs)
        loss = F.binary_cross_entropy_with_logits(outputs, labels.type_as(outputs))
        penalty = neg_entropy(outputs)
        L = loss + penalty
        L.backward()
        optimizer.step()

        sys.stdout.write('\r')
        sys.stdout.write('%s: | Epoch [%3d/%3d] Iter[%3d/%3d]\t CE-loss: %.4f'
                %(args.dataset, epoch, args.num_epochs, i+1, num_iter, loss.item()))
        sys.stdout.flush()

def test(epoch, net1, net2, test_loader, verbose=True, return_prediction=False):
    net1.eval()
    net2.eval()
    preds, preds1, preds2, golds = [], [], [], []
    with torch.no_grad():
        for i, (inputs, targets) in enumerate(test_loader):
            inputs = inputs.cuda()
            outputs1 = net1(inputs)
            outputs2 = net2(inputs)
            outputs = outputs1 + outputs2
            preds.append(outputs.sigmoid().detach().cpu())
            preds1.append(outputs1.sigmoid().detach().cpu())
            preds2.append(outputs2.sigmoid().detach().cpu())
            golds.append(targets == 1)
    preds = torch.cat(preds).numpy()
    preds1 = torch.cat(preds1).numpy()
    preds2 = torch.cat(preds2).numpy()
    golds = torch.cat(golds).numpy()
    acc = accuracy_score(golds, preds > 0.5)
    acc1 = accuracy_score(golds, preds1 > 0.5)
    acc2 = accuracy_score(golds, preds2 > 0.5)
    r = recall_score(golds, preds > 0.5)
    r1 = recall_score(golds, preds1 > 0.5)
    r2 = recall_score(golds, preds2 > 0.5)
    auc = roc_auc_score(golds, preds)
    auc1 = roc_auc_score(golds, preds1)
    auc2 = roc_auc_score(golds, preds2)
    
    if verbose:
        print("\n| Test Epoch #%d Accuracy: %.2f%%\t Recall: %.2f%%\t AUC: %.2f\t Accuracy1: %.2f%%\t Accuracy2: %.2f%%\n" %(epoch,acc * 100, r * 100, auc, acc1 * 100, acc2 * 100))
    if return_prediction:
        return preds, preds1, preds2 # return prediction
    return acc, acc1, acc2, r, r1, r2, auc, auc1, auc2

def eval_train(model, all_loss, eval_loader):
    model.eval()
    losses = []
    preds = []
    with torch.no_grad():
        for i, (inputs, targets) in enumerate(eval_loader):
            inputs, targets = inputs.cuda(), targets.cuda()
            outputs = model(inputs)
            loss = F.binary_cross_entropy_with_logits(outputs, targets.type_as(outputs), reduction='none')
            losses.append(loss.cpu())
            preds.append(outputs.sigmoid().cpu())
    losses = torch.cat(losses)
    losses = (losses - losses.min()) / (losses.max() - losses.min())
    preds = torch.cat(preds).numpy()
    all_loss.append(losses)

    input_loss = losses.reshape(-1, 1).numpy()
    # fit a GMM to the loss
    gmm = GaussianMixture(n_components=2, max_iter=10, tol=1e-2, reg_covar=5e-4)
    gmm.fit(input_loss)
    prob = gmm.predict_proba(input_loss)
    prob = prob[:, gmm.means_.argmin()]
    return prob, preds, all_loss # give the probability of each sample being noisy

def train(epoch, net, net2, optimizer, labeled_loader, unlabeled_loader, augmenter, warm_up):
    net.train()
    net2.eval()
    losses_x, losses_u, losses = [], [], []
    unlabeled_iter = iter(unlabeled_loader)
    num_iter = len(labeled_loader)
    for batch_idx, (inputs_x_org, labels_x, w_x) in enumerate(labeled_loader):      
        try:
            inputs_u_org, = unlabeled_iter.next()
        except:
            unlabeled_iter = iter(unlabeled_loader)
            inputs_u_org, = unlabeled_iter.next()
        inputs_x = augmenter.augment(inputs_x_org)
        inputs_x2 = augmenter.augment(inputs_x_org)
        inputs_u = augmenter.augment(inputs_u_org)
        inputs_u2 = augmenter.augment(inputs_u_org)
        batch_size = inputs_x_org.size(0)

        labels_x = one_hot(labels_x)
        w_x = w_x.view(-1).float()
        inputs_x, inputs_x2, labels_x, w_x = inputs_x.cuda(), inputs_x2.cuda(), labels_x.cuda(), w_x.cuda()
        inputs_u, inputs_u2 = inputs_u.cuda(), inputs_u2.cuda()

        with torch.no_grad():
            # label co-guessing of unlabeled samples
            outputs_u11 = net(inputs_u)
            outputs_u12 = net(inputs_u2)
            outputs_u21 = net2(inputs_u)
            outputs_u22 = net2(inputs_u2)            
            
            pu = (outputs_u11.sigmoid() + outputs_u12.sigmoid() + outputs_u21.sigmoid() + outputs_u22.sigmoid()) / 4
            ptu = torch.stack([(1 - pu)**(1/args.T), pu**(1/args.T)], dim=1) # temparature sharpening
            
            targets_u = ptu / ptu.sum(dim=1, keepdim=True) # normalize
            targets_u = targets_u.detach()       
            
            # label refinement of labeled samples
            outputs_x = net(inputs_x)
            outputs_x2 = net(inputs_x2)            
            
            px = (outputs_x.sigmoid() + outputs_x2.sigmoid()) / 2
            px = w_x * labels_x + (1 - w_x) * px
            ptx = torch.stack([(1 - px)**(1/args.T), px**(1/args.T)], dim=1) # temparature sharpening

            targets_x = ptx / ptx.sum(dim=1, keepdim=True) # normalize
            targets_x = targets_x.detach()
        # mixmatch
        l = np.random.beta(args.alpha, args.alpha)        
        l = max(l, 1-l)
                
        all_inputs = torch.cat([inputs_x, inputs_x2, inputs_u, inputs_u2], dim=0)
        all_targets = torch.cat([targets_x, targets_x, targets_u, targets_u], dim=0)

        idx = torch.randperm(all_inputs.size(0))

        input_a, input_b = all_inputs, all_inputs[idx]
        target_a, target_b = all_targets, all_targets[idx]

        mixed_input = l * input_a + (1 - l) * input_b        
        mixed_target = l * target_a + (1 - l) * target_b

        logits = net(mixed_input)
        logits_x = logits[:batch_size*2]
        logits_u = logits[batch_size*2:]        

        Lx, Lu, lamb = semi_loss(logits_x, mixed_target[:batch_size*2], logits_u, mixed_target[batch_size*2:], epoch+batch_idx/num_iter, warm_up)

        # regularization
        prior = torch.ones(2)/2
        prior = prior.cuda()        
        pred_mean = torch.stack([1 - logits.sigmoid(), logits.sigmoid()], dim=1).mean(0)
        penalty = torch.sum(prior*torch.log(prior/pred_mean))

        loss = Lx + lamb * Lu + penalty
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        sys.stdout.write('\r')
        sys.stdout.write('%s | Epoch [%3d/%3d] Iter[%3d/%3d]\t Labeled loss: %.2f  Unlabeled loss: %.2f'
                %(args.dataset, epoch, args.num_epochs, batch_idx+1, num_iter, Lx.item(), Lu.item()))
        sys.stdout.flush()

        losses_x.append(Lx.item())
        losses_u.append(Lu.item())
        losses.append(loss.item())
    return np.array(losses_x).mean(), np.array(losses_u).mean(), np.array(losses).mean()

def init_datasets(inputs: dict, percentile=None, margin_probs=None):
    """First epoch: select most certain samples to be labeled set"""
    gpt_labels = inputs['train']['gpt_labels'] # llm soft labels (i.e. probability in 0~1)
    N = len(gpt_labels)
    # early stopping set: select probability \in [0,0.1] & [0.9, 1]
    eval_idx = np.where(((gpt_labels <= 0.1) | (gpt_labels >= 0.9)))
    # early stopping set: select top & bottom 10%
    # margin = math.ceil(N * 0.2) // 2
    # sorted_idx = gpt_labels.argsort()
    # eval_idx = np.concatenate([sorted_idx[:margin], sorted_idx[-margin:]])
    inputs.update({
        'all': { # warm up on the whole training set
            'features': inputs['train']['features'],
            'labels': (inputs['train']['gpt_labels'] > 0.5).astype(int)},
        'eval': { # for hyperparameter search if need
            'features': inputs['train']['features'][eval_idx],
            'labels': (inputs['train']['gpt_labels'][eval_idx] > 0.5).astype(int)},
        "test": {
            'features': inputs['test']['features'],
            'labels': inputs['test']['labels']}
    })
    # choose small amount of training data
    if args.train_ratio < 1:
        N = len(inputs['all']['labels'])
        N_used = math.ceil(N * args.train_ratio)
        used_sample_ids = np.random.permutation(N)[:N_used]
        inputs.update({
            'all': {
                'features': inputs['all']['features'][used_sample_ids],
                'labels': inputs['all']['labels'][used_sample_ids]
            }
        })

def divide_label_unlabel_set(inputs: dict, pred, prob):
    assert len(inputs['all']['labels']) == len(pred)
    labeled_idx = pred.nonzero()[0]
    probability = prob[labeled_idx]
    unlabeled_idx = (1-pred).nonzero()[0]
    inputs.update({
        'labeled': {
            'features': inputs['all']['features'][labeled_idx],
            'labels': inputs['all']['labels'][labeled_idx],
            'probs': probability},
        'unlabeled': {
            'features': inputs['all']['features'][unlabeled_idx]}
    })

def create_model_optimizer(
        num_features: int, 
        cardinalities: Optional[List[int]] = None, 
        model_cls: Optional[str] = None,
):
    # you can override args.model_cls for debug
    model_cls = model_cls or args.model_cls
    # models
    cfg = get_default_config()
    # for binary classification
    model_cfg = {'d_numerical': num_features, 'd_out': 1, 'categories': cardinalities, **cfg['model']}
    model_cfg.update({'n_layers': args.n_layers})
    if model_cls == 'ftt':
        model_cfg.pop('init_scale')
        model = FTTransformer(**model_cfg).cuda()
    elif model_cls == 't2g':
        model_cfg.pop('init_scale')
        model = T2GFormer(**model_cfg).cuda()
    else:
        # include your small tabular model (TabPFN, TabICL, etc ...)
        NotImplementedError(f'please inlcude `{model_cls}` code to use it')
    # optimizer
    cfg['training'].update({'lr': args.lr, 'weight_decay':5e-4})
    optimizer = get_optimizer(model, cfg['training'])
    return model, optimizer

class TabAugment:
    """Tabular Augmentation for DivideMix"""
    def __init__(self, features: np.ndarray):
        self.num_features = features.shape[1]
        self.cont_idx = []
        self.dis_idx = []
        self.cardinalities = []
        self.us = []
        for i in range(self.num_features):
            n_unique = np.unique(features[:, i])
            n = len(n_unique)
            if n < 10:
                self.dis_idx.append(i)
                self.cardinalities.append(n_unique)
            else:
                self.cont_idx.append(i)
                self.us.append((np.mean(features[:, i]), np.std(features[:, i])))

    def augment(self, x: torch.Tensor, noise_rate: float=0.2):
        x = x.clone()
        assert x.shape[1] == self.num_features
        b = x.shape[0]
        num_noise = int(b * noise_rate)
        noise_idx = np.random.permutation(b)[:num_noise]
        aug_idx = np.random.choice(np.arange(self.num_features), 3, replace=False)
        for i in aug_idx:
            if i in self.cont_idx:
                u, s = self.us[self.cont_idx.index(i)]
                # in-place operation: need a new tensor
                x[noise_idx, i] += torch.from_numpy(np.random.randn(num_noise) * s + u).float().to(x.device) * 0.1
            else:
                choices = self.cardinalities[self.dis_idx.index(i)]
                x[noise_idx, i] = torch.from_numpy(
                    np.random.choice(choices, size=(num_noise,), replace=True)
                ).to(x.device)
        return x


if __name__ == '__main__':
    # warmup epoch for each dataset
    warm_up = {
        'diabetes': 10, 'lung': 10, 'hepatitis': 10, 'stroke': 10, 
        'covid': 10, 'anemia': 10, 'chd': 10, 'diabetes2': 10, 'heart': 10,
        'stomach': 10, 'liver': 10}[args.dataset]
    
    seed_everything(args.seed)
    # prepare datasets
    # `gpt_metrics` is the llm's (gpt3.5) AUC on given dataset
    inputs, gpt_metrics, num_features, cardinalities = read_and_split_data(args.dataset)
    # divide initial labeled set
    init_datasets(inputs)
    # gpt soft label (i.e., llm's probability for binary classification dataset)
    gpt_probs = inputs['train']['gpt_labels']
    # tabular augmentation
    tab_augmenter = TabAugment(inputs['all']['features'])
    # dataloaders
    (warm_up_loader,), (eval_train_loader, test_loader, eval_loader) = prepare_dataloaders(
        inputs, train_splits=['all'], eval_splits=['all', 'test', 'eval'],
        train_batch_size=args.batch_size, keep_same_iter=False)
    # DivideMix Dual Nets
    print('| Building net')
    net1, optimizer1 = create_model_optimizer(num_features, cardinalities)
    net2, optimizer2 = create_model_optimizer(num_features, cardinalities)
    # Metric Holders
    all_loss = [[], []] # all losses of two nets during learning
    history = {
        # train loss, labeled set loss, unlabeled set loss
        'tr_loss': [], 'l_loss': [], 'u_loss': [], 
        # dividemix metrics of each epoch during learning
        # net1+net2, net1, net2
        'acc': [], 'acc1': [], 'acc2': [], 
        'recall': [], 'recall1': [], 'recall2': [], 
        'auc': [], 'auc1': [], 'auc2': [], 
        # distribution difference of two nets during learning
        'overlap': [], 'js': [], 'w': [],
        'w_diff1': [], 'w_diff1(pos)': [], 'w_diff1(neg)': [],
        'w_diff2': [], 'w_diff2(pos)': [], 'w_diff2(neg)': [],
        # dividemix args
        'temperature': args.T, 'lambda_u': args.lambda_u,
        # original llm's metrics
        'gpt_te_acc': gpt_metrics['acc']['test'], 'gpt_tr_acc': gpt_metrics['acc']['train'],
        'gpt_te_recall': gpt_metrics['recall']['test'], 'gpt_tr_recall': gpt_metrics['recall']['train'],
        'gpt_te_auc': gpt_metrics['auc']['test'], 'gpt_tr_auc': gpt_metrics['auc']['train'],
    }
    # DivideMix Learning
    for epoch in range(args.num_epochs+1):
        lr = args.lr
        if epoch >= 150:
            lr /= 10
        for param_group in optimizer1.param_groups:
            if 'lr' in param_group:
                param_group['lr'] = lr       
        for param_group in optimizer2.param_groups:
            if 'lr' in param_group:
                param_group['lr'] = lr
        if epoch < warm_up:
            # warmup epochs
            print('Warmup Net1')
            warmup(epoch,net1,optimizer1,warm_up_loader)    
            print('\nWarmup Net2')
            warmup(epoch,net2,optimizer2,warm_up_loader)
        else:
            # standard devidemix
            prob1, pred_prob1, all_loss[0] = eval_train(net1, all_loss[0], eval_train_loader)
            prob2, pred_prob2, all_loss[1] = eval_train(net2, all_loss[1], eval_train_loader)

            # inspect distribution difference between two nets prediction as you want
            history['js'].append(distance.jensenshannon(pred_prob1, pred_prob2))
            history['w'].append(stats.wasserstein_distance(pred_prob1, pred_prob2))

            # history['w_diff1'].append(stats.wasserstein_distance(pred_prob1, gpt_probs))
            # history['w_diff1(pos)'].append(stats.wasserstein_distance(pred_prob1[gpt_probs > 0.5], gpt_probs[gpt_probs > 0.5]))
            # history['w_diff1(neg)'].append(stats.wasserstein_distance(pred_prob1[gpt_probs <= 0.5], gpt_probs[gpt_probs <= 0.5]))
            # history['w_diff2'].append(stats.wasserstein_distance(pred_prob2, gpt_probs))
            # history['w_diff2(pos)'].append(stats.wasserstein_distance(pred_prob2[gpt_probs > 0.5], gpt_probs[gpt_probs > 0.5]))
            # history['w_diff2(neg)'].append(stats.wasserstein_distance(pred_prob2[gpt_probs <= 0.5], gpt_probs[gpt_probs <= 0.5]))
            
            # divide clean set and noisy set
            pred1 = (prob1 > args.p_threshold)
            pred2 = (prob2 > args.p_threshold)
            overlap = (pred1 & pred2).sum() / len(pred1)
            history['overlap'].append(overlap)

            print('Train Net1')
            divide_label_unlabel_set(inputs, pred2, prob2) # update dataset for net1 with net2
            (labeled_loader, unlabeled_loader), _ = prepare_dataloaders(
                    inputs, train_splits=['labeled', 'unlabeled'], eval_splits=[],
                    train_batch_size=args.batch_size, keep_same_iter=False)
            losses1 = train(epoch, net1, net2, optimizer1, labeled_loader, unlabeled_loader, tab_augmenter, warm_up)

            print('\nTrain Net2')
            divide_label_unlabel_set(inputs, pred1, prob1) # update dataset for net2 with net1
            (labeled_loader, unlabeled_loader), _ = prepare_dataloaders(
                    inputs, train_splits=['labeled', 'unlabeled'], eval_splits=[],
                    train_batch_size=args.batch_size, keep_same_iter=False)
            losses2 = train(epoch, net2, net1, optimizer2, labeled_loader, unlabeled_loader, tab_augmenter, warm_up)
            
            # record losses
            history['l_loss'].append((losses1[0] + losses2[0])/2)
            history['u_loss'].append((losses1[1] + losses2[1])/2)
            history['tr_loss'].append((losses1[2] + losses2[2])/2)
        
        # test metrics of each epoch during learning
        acc, acc1, acc2, r, r1, r2, auc, auc1, auc2 = test(epoch, net1, net2, test_loader)
        # also you can separately run evaluate for hyper-parameter search
        # acc, acc1, acc2, r, r1, r2, auc, auc1, auc2 = test(epoch, net1, net2, eval_loader)

        history['acc'].append(acc)
        history['acc1'].append(acc1)
        history['acc2'].append(acc2)
        history['recall'].append(r)
        history['recall1'].append(r1)
        history['recall2'].append(r2)
        history['auc'].append(auc)
        history['auc1'].append(auc1)
        history['auc2'].append(auc2)

        # save predictions as you want
        preds, preds1, preds2 = test(epoch, net1, net2, test_loader, verbose=False, return_prediction=True)

        if args.train_ratio < 1:
            data_suffix = f'({args.train_ratio})'
        else:
            data_suffix = ''
        tmp_dir = Path(f'history({args.model_cls}_L{args.n_layers})/{args.dataset}{data_suffix}/dmix(save_preds_models)({args.T},{args.lambda_u})')
        if not os.path.exists(tmp_dir):
            os.makedirs(tmp_dir)
        history = {k: str(v) for k, v in history.items()}
        with open(tmp_dir / f'history_{args.seed}.json', 'w') as f:
            json.dump(history, f, indent=4)
        
        np.save(tmp_dir / 'predictions.npy', preds)
        np.save(tmp_dir / 'predictions1.npy', preds1)
        np.save(tmp_dir / 'predictions2.npy', preds2)
        torch.save(net1.state_dict(), tmp_dir / 'net1.pth')
        torch.save(net2.state_dict(), tmp_dir / 'net2.pth')
        print(f'saved results and models at: {tmp_dir}')
