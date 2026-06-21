import os
import json
import math
import random
import argparse
from typing import List
import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, roc_auc_score, recall_score, classification_report

import torch
import torch.nn.functional as F
from torch import optim
from torch.utils.data import TensorDataset, DataLoader


# 10 datasets in main experiment
DATASETS = {
    'PID': {
        'path': 'data/pima_indians_diabetes', 'file': 'gpt-diabetes.csv',
        'features': ['Pregnancies', 'Glucose', 'BloodPressure', 'SkinThickness', 'Insulin', 'BMI', 'DiabetesPedigreeFunction', 'Age'],
        'label': 'Outcome', 'gpt': 'gpt_label',
    },
    'ECD': {
        'path': 'data/early_classification_of_diabetes', 'file': 'gpt-diabete.csv',
        'features': [
            'age', 'gender', 'polyuria', 'polydipsia', 'sudden_weight_loss',
            'weakness', 'polyphagia', 'genital_thrush', 'visual_blurring',
            'itching', 'irritability', 'delayed_healing', 'partial_paresis',
            'muscle_stiffness', 'alopecia', 'obesity'],
        'label': 'class', 'gpt': 'gpt_score'
    },
    'HE': {
        'path': 'data/hepatitis_c_prediction', 'file': 'gpt-hepatitis.csv',
        'features': ['Age','Sex','ALB','ALP','ALT','AST','BIL','CHE','CHOL','CREA','GGT','PROT'],
        'label': 'Category', 'gpt': 'gpt_label',    
    },
    'LC': {
        'path': 'data/lung_cancer_prediction', 'file': 'gpt-lung.csv',
        'features': [
            'GENDER','AGE','SMOKING','YELLOW_FINGERS','ANXIETY','PEER_PRESSURE','CHRONIC DISEASE',
            'FATIGUE ','ALLERGY ','WHEEZING','ALCOHOL CONSUMING','COUGHING','SHORTNESS OF BREATH',
            'SWALLOWING DIFFICULTY','CHEST PAIN'],
        'label': 'LUNG_CANCER', 'gpt': 'gpt_label'
    },
    'ST': {
        'path': 'data/stroke_prediction', 'file': 'gpt-stroke.csv',
        'features': [
            'gender', 'age', 'hypertension', 'heart_disease', 'ever_married', 'work_type', 
            'Residence_type', 'avg_glucose_level', 'bmi', 'smoking_status'],
        'dropped_features': ['ever_married', 'work_type', 'Residence_type'],
        'label': 'stroke', 'gpt': 'gpt_score',
    },
    'CO': {
        'path': 'data/covid_19', 'file': 'gpt-covid.csv',
        'features': ['Breathing Problem', 'Fever', 'Dry Cough', 'Sore throat',
        'Running Nose', 'Asthma', 'Chronic Lung Disease', 'Headache',
        'Heart Disease', 'Diabetes', 'Hyper Tension', 'Fatigue ',
        'Gastrointestinal ', 'Abroad travel', 'Contact with COVID Patient',
        'Attended Large Gathering', 'Visited Public Exposed Places',
        'Family working in Public Exposed Places', 'Wearing Masks',
        'Sanitization from Market'],
        'label': 'COVID-19', 'gpt': 'gpt_label',
    },
    'AN': {
        'path': 'data/anemia_disease', 'file': 'gpt-anemia.csv',
        'features': [
            'GENDER', 'WBC', 'NE#', 'LY#', 'MO#', 'EO#', 'BA#', 'RBC', 'HGB', 'HCT',
            'MCV', 'MCH', 'MCHC', 'RDW', 'PLT', 'MPV', 'PCT', 'PDW', 'SD', 'SDTSD',
            'TSD', 'FERRITTE', 'FOLATE', 'B12'],
        'label': 'target', 'gpt': 'gpt_label',
    },
    'FH': {
        'path': 'data/framingham_heart_study', 'file': 'gpt-chd.csv',
        'features': [
            'male', 'age', 'education', 'currentSmoker', 'cigsPerDay', 'BPMeds',
            'prevalentStroke', 'prevalentHyp', 'diabetes', 'totChol', 'sysBP',
            'diaBP', 'BMI', 'heartRate', 'glucose'],
        'label': 'TenYearCHD', 'gpt': 'gpt_labels'
    },
    'HF': {
        'path': 'data/heart_failure_prediction', 'file': 'gpt-heart.csv',
        'features': [
            'age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 'thalach',
            'exang', 'oldpeak', 'slope', 'ca', 'thal'],
        'label': 'target', 'gpt': 'gpt_score'
    },
    'LI': {
        'path': 'data/india_liver_patient', 'file': 'gpt-liver.csv',
        'features': [
            'Age', 'Gender', 'Total_Bilirubin', 'Direct_Bilirubin',
            'Alkaline_Phosphotase', 'Alamine_Aminotransferase',
            'Aspartate_Aminotransferase', 'Total_Protiens', 'Albumin',
            'Albumin_and_Globulin_Ratio'],
        'label': 'Dataset', 'gpt': 'gpt_score'
    },
}
SEED = 42
EPS = 1e-12
NORMALIZATION = 'quantile'
DEFAULT_CONFIG = {
    "model": {
        "activation": "reglu", 
        "initialization": "kaiming", 
        "prenormalization": True
    },
    "training": {
        "max_epoch": 500,
        "optimizer": "adamw",
    }
}
DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

# data utils
def read_and_split_data(dataset, rewrite=False):
    data_infos = DATASETS[dataset]
    if 'dropped_features' in data_infos:
        print('dropping some features: ', data_infos['dropped_features'])
        feature_ids = [f for f in data_infos['features'] if f not in data_infos['dropped_features']]
    else:
        feature_ids = data_infos['features']
    label_id = data_infos['label']
    gpt_id = data_infos['gpt']
    data_dir = Path(data_infos['path']) / 'data'
    csv_file = data_dir / data_infos['file']
    df = pd.read_csv(csv_file)
    if rewrite or not os.path.exists(data_dir / f'train.csv'):
        # if exclude_uncertain:
        #     df = df[df[gpt_id] != 0.5]
        train_df, test_df = train_test_split(df, random_state=123, test_size=0.2, shuffle=True)
        print("store new splitting")
        train_df.to_csv(data_dir / f'train.csv')
        test_df.to_csv(data_dir / f'test.csv')
    else:
        assert os.path.exists(data_dir / f'test.csv')
        train_df = pd.read_csv(data_dir / f'train.csv')
        test_df = pd.read_csv(data_dir / f'test.csv')
    
    input_dict = {}
    for split in ['train', 'test']:
        suffix = '' if split == 'all' else split + '_'
        input_dict[split] = {
            'features': eval(f'{suffix}df[feature_ids].values.astype(np.float32)'),
            'labels': eval(f'{suffix}df[label_id].values.astype(int)'),
            'gpt_labels': eval(f'{suffix}df[gpt_id].values.astype(np.float32)'),
        }
    global_metrics = {
        'acc': {split: accuracy_score(input_dict[split]['labels'] == 1, input_dict[split]['gpt_labels'] > 0.5) for split in input_dict.keys()},
        'recall': {split: recall_score(input_dict[split]['labels'] == 1, input_dict[split]['gpt_labels'] > 0.5) for split in input_dict.keys()},
        'auc': {split: roc_auc_score(input_dict[split]['labels'] == 1, input_dict[split]['gpt_labels']) for split in input_dict.keys()},
    }

    return input_dict, global_metrics, len(feature_ids), None

def prepare_dataloaders(
    inputs: dict, 
    train_splits, 
    eval_splits, 
    used_fields=None, 
    train_batch_size=64,
    keep_same_iter=False,
    eval_batch_size=128
):
    assert all(k in inputs for k in train_splits + eval_splits)
    # train loader
    train_loaders = []
    num_iter = None
    for split in train_splits:
        cur_used_fields = used_fields or inputs[split].keys()
        train_dataset = TensorDataset(
            *[torch.from_numpy(inputs[split][field])
            for field in cur_used_fields]
        )
        if num_iter is not None:
            train_batch_size = math.ceil(len(train_dataset) / num_iter)
        train_loaders.append(DataLoader(train_dataset, batch_size=train_batch_size, shuffle=True))
        if keep_same_iter and num_iter is None:
            num_iter = math.ceil(len(train_dataset) / train_batch_size)
    # eval loaders
    eval_loaders = []
    for split in eval_splits:
        cur_used_fields = used_fields or inputs[split].keys()
        eval_dataset = TensorDataset(
            *[torch.from_numpy(inputs[split][field])
            for field in cur_used_fields]
        )
        eval_loaders.append(DataLoader(eval_dataset, batch_size=eval_batch_size))

    return train_loaders, eval_loaders

# training utils
def seed_everything(seed=42):
    '''
    Sets the seed of the entire notebook so results are the same every time we run.
    This is for REPRODUCIBILITY.
    '''
    random.seed(seed)
    # Set a fixed value for the hash seed
    os.environ['PYTHONHASHSEED'] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # When running on the CuDNN backend, two further options must be set
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

# model utils
def get_default_config():
    with open('model_args_default.json', 'r') as f:
        cfg = json.load(f)
    DEFAULT_CONFIG['model'].update(cfg['model'])
    DEFAULT_CONFIG['training'].update(cfg['training'])
    return cfg

def make_optimizer(
    optimizer: str,
    parameter_groups,
    lr: float,
    weight_decay: float,
) -> optim.Optimizer:
    Optimizer = {
        'adam': optim.Adam,
        'adamw': optim.AdamW,
        'sgd': optim.SGD,
    }[optimizer]
    momentum = (0.9,) if Optimizer is optim.SGD else ()
    return Optimizer(parameter_groups, lr, *momentum, weight_decay=weight_decay)

def get_optimizer(model, training_cfg):
    def needs_wd(name):
        return all(x not in name for x in ['tokenizer', '.norm', '.bias'])
    parameters_with_wd = [v for k, v in model.named_parameters() if needs_wd(k)]
    parameters_without_wd = [v for k, v in model.named_parameters() if not needs_wd(k)]
    optimizer = make_optimizer(
        training_cfg['optimizer'],
        (
            [
                {'params': parameters_with_wd},
                {'params': parameters_without_wd, 'weight_decay': 0.0},
            ]
        ),
        training_cfg['lr'],
        training_cfg['weight_decay'],
    )
    return optimizer
