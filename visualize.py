import torchvision.transforms.functional as F
import torch.nn.functional as Func
import torchvision.transforms as T
import math
import sys
import random
import time
import datetime
import tqdm
from typing import Iterable
import numpy as np
import PIL
from PIL import Image
from skimage import transform
import nibabel as nib
import torch
import os
from medpy.metric.binary import dc
import pandas as pd
import glob
import re
import shutil
import copy
from skimage import measure
import matplotlib.pyplot as plt
from inference import data_load_zscore, resize_crop
import util.misc as utils


def makefolder(folder):
    if not os.path.exists(folder):
        os.makedirs(folder)
        return True
    return False


def load_nii(img_path):
    nimg = nib.load(img_path)
    return nimg.get_data(), nimg.affine, nimg.header


def save_nii(img_path, data, affine, header):
    nimg = nib.Nifti1Image(data, affine=affine, header=header)
    nimg.to_filename(img_path)


def save_cuda_img(folder, name, rename, outputs, index=0, log=None):
    img = outputs[name]
    img = img.detach().cpu().numpy()
    img = img[0, index, ...]
    img = img[::-1, :]
    img = (img - img.min()) / (img.max() - img.min() + 1e-10)
    if log is not None:
        img = np.log(1 + log * img)
        img = (img - img.min()) / (img.max() - img.min() + 1e-10)
    img = (img * 255).astype(np.uint8)
    save_path = os.path.join(folder, rename + '.png')
    plt.imsave(save_path, img, cmap='gray')

def save_cuda_img_o(folder, name, rename, outputs, index=0, log=None):
    img = outputs[name]
    img = img.detach().cpu().numpy()
    img = img[0, index, ...]
    img = img[::-1, :]

    img = ((img - img.min()) / (img.max() - img.min() + 1e-10)) ** 2
    img = np.log(1 + 10 * img)
    img = np.exp(img)
    img = (img - img.min()) / (img.max() - img.min() + 1e-10)

    # if log is not None:
    #     img = np.log(1 + log * img)
    #     img = (img - img.min()) / (img.max() - img.min() + 1e-10)
    img = (img * 255).astype(np.uint8)
    save_path = os.path.join(folder, rename + '.png')
    plt.imsave(save_path, img, cmap='gray')


def convert_targets(targets, device):
    masks = [t["masks"] for t in targets]
    target_masks = torch.stack(masks)
    shp_y = target_masks.shape
    target_masks = target_masks.long()
    y_onehot = torch.zeros((shp_y[0], 4, shp_y[2], shp_y[3]))
    if target_masks.device.type == "cuda":
        y_onehot = y_onehot.cuda(target_masks.device.index)
    y_onehot.scatter_(1, target_masks, 1).float()
    target_masks = y_onehot
    return target_masks


def conv_int(i):
    return int(i) if i.isdigit() else i


def natural_order(sord):
    if isinstance(sord, tuple):
        sord = sord[0]
    return [conv_int(c) for c in re.split(r'(\d+)', sord)]


def keep_largest_connected_components(mask):
    '''
    Keeps only the largest connected components of each label for a segmentation mask.
    '''
    # keep a heart connectivity
    mask_shape = mask.shape

    heart_slice = np.where((mask > 0), 1, 0)
    out_heart = np.zeros(heart_slice.shape, dtype=np.uint8)
    for struc_id in [1]:
        binary_img = heart_slice == struc_id
        blobs = measure.label(binary_img, connectivity=1)
        props = measure.regionprops(blobs)
        if not props:
            continue
        area = [ele.area for ele in props]
        largest_blob_ind = np.argmax(area)
        largest_blob_label = props[largest_blob_ind].label
        out_heart[blobs == largest_blob_label] = struc_id

    final_img = out_heart * mask
    return final_img


@torch.no_grad()
def visual(model, model_type, dataset, dataloader_dict, sequence, output_folders, device):
    model.eval()
    # criterion.eval()

    if dataset in ['MYOPS2020']:
        test_folder = "../Dataset/{}/test/{}/images_de/".format(dataset, sequence)
        label_folder = "../Dataset/{}/test/{}/labels/".format(dataset, sequence)
        test_file = 'subject2045_de.nii.gz'
    elif dataset in ['pA-CMR']:
        test_folder = "../Dataset/{}/test/{}/images_de/".format(dataset, sequence)
        label_folder = "../Dataset/{}/test/{}/labels/".format(dataset, sequence)
        test_file = 'myops_test_215_de.nii.gz'
    elif dataset in ['pB-CMR']:
        test_folder = "../Dataset/{}/test/{}/images_de/".format(dataset, sequence)
        label_folder = "../Dataset/{}/test/{}/labels/".format(dataset, sequence)
        test_file = 'subject1041_de.nii.gz'
    else:
        raise ValueError('Invalid dataset: {}'.format(dataset))
    output_folder = os.path.join(output_folders, 'vis')
    if os.path.exists(output_folder):
        shutil.rmtree(output_folder, ignore_errors=True)
    makefolder(output_folder)

    target_resolution = (1., 1.)

    slice_index = 2
    # read_image

    img_path_de = os.path.join(test_folder, test_file)
    img_path_c0 = img_path_de.replace('de', 'c0')
    img_path_t2 = img_path_de.replace('de', 't2')

    img_de = data_load_zscore(img_path_de, target_resolution)
    img_c0 = data_load_zscore(img_path_c0, target_resolution)
    img_t2 = data_load_zscore(img_path_t2, target_resolution)

    img_s = img_de[:, :, slice_index]
    nx = 196
    ny = 196
    x, y = img_s.shape
    x_s = (x - nx) // 2
    y_s = (y - ny) // 2
    x_c = (nx - x) // 2
    y_c = (ny - y) // 2
    img_slice_de = resize_crop(img_de, slice_index, device)
    img_slice_c0 = resize_crop(img_c0, slice_index, device)
    img_slice_t2 = resize_crop(img_t2, slice_index, device)
    # img_slice = np.concatenate([img_slice_de,img_slice_c0,img_slice_t2],axis=1)

    img_slice = torch.cat([img_slice_c0, img_slice_de, img_slice_t2], dim=1)

    tasks = dataloader_dict.keys()
    task = random.sample(tasks, 1)[0]

    if model_type in ['HSCMnet', 'Unet', 'Baseline']:
        outputs = model(img_slice, task)
    elif model_type == 'PUnet':
        outputs = model(img_slice, None, training=False)
    else:
        return ValueError('Invalid model: {}'.format(model_type))

    outputs = outputs['visualize_test']
    save_cuda_img(output_folder, 'y', 'C0', outputs, index=0)
    save_cuda_img(output_folder, 'y', 'LGE', outputs, index=1)
    save_cuda_img(output_folder, 'y', 'L-T2', outputs, index=2)
    save_cuda_img(output_folder, 'a_mean', 'rec_a_mean', outputs, index=0)  # a
    save_cuda_img(output_folder, 'a', 'a0', outputs, index=0)  # a
    save_cuda_img(output_folder, 'a', 'a1', outputs, index=1)  # a
    save_cuda_img(output_folder, 'a', 'a2', outputs, index=2)  # a
    save_cuda_img(output_folder, 'rho_mean', 'rho_mean', outputs, index=0)  # rho
    save_cuda_img(output_folder, 'rho', 'rho0', outputs, index=0)  # rho
    save_cuda_img(output_folder, 'rho', 'rho1', outputs, index=1)  # rho
    save_cuda_img(output_folder, 'rho', 'rho2', outputs, index=2)  # rho
    save_cuda_img(output_folder, 'm_mean', 'm_mean', outputs, index=0)  # m
    save_cuda_img(output_folder, 'm', 'm0', outputs, index=0)  # m
    save_cuda_img(output_folder, 'm', 'm1', outputs, index=1)  # m
    save_cuda_img(output_folder, 'm', 'm2', outputs, index=2)  # m
    save_cuda_img(output_folder, 's', 'rec_shape', outputs, index=0, log=1e1)
    save_cuda_img(output_folder, 'mu_s', 'mu_s', outputs, index=0, log=1e1)
    save_cuda_img_o(output_folder, 'o', 'rec_o', outputs, index=0, log=1e1)
    save_cuda_img_o(output_folder, 'mu_o', 'mu_o', outputs, index=0, log=1e1)
    save_cuda_img(output_folder, 'upsilon', 'upsilon', outputs, index=0, log=1e1)
    save_cuda_img(output_folder, 'epsilon', 'epsilon', outputs, index=0, log=1e1)
    save_cuda_img(output_folder, 'z', 'z-myo', outputs, index=2)  # Z
    save_cuda_img(output_folder, 'x', 'x-scare', outputs, index=1)  # S
    save_cuda_img(output_folder, 'omega', 'omega', outputs, index=2)
    save_cuda_img(output_folder, 'eta', 'eta', outputs, index=1)
    return outputs

