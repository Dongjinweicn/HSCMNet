# HSCMnet

## Content
- [HSCMnet](#HSCMnet)
  - [Content](#content)
  - [Dependencies](#dependencies)
  - [How to train](#how-to-train)
  - [How to test](#how-to-test)
  - [Citation](#citation)

## Dependencies
HSCMnet was implemented on *Ubuntu 20.04* with *Python 3.8*. Before training and test, please create an environment via [Anaconda](https://www.anaconda.com/) (suppose it has been installed on your computer), and install pytorch 1.10.2, as follows,
```bash
conda create -n HSCMnet python=3.8
source activate HSCMnet
conda install torch==1.10.2
```
Besides, please install other packages using ```pip install -r requirements.txt```.

## How to train
HSCMnet was trained on the public multi-sequence CMR dataset from [MYOPS2020 challenge](https://zmiclab.github.io/zxh/0/myops20/).
All models were trained using bSSFP, LGE adn T2 CMR of MYOPS2020, and the root of training data is defined in `data/mscmr.py` as follows,


```python
root = Path('your/dataset/directory' + args.dataset)
```
Please replace `your/dataset/directory` with your own directory. The folder format is as follows:

- '/Dataset/MYOPS2020/'

    -train
    - images_c0
      - ..._c0.nii.gz
    - images_de
      - ..._de.nii.gz
    - images_t2
      - ..._t2.nii.gz
    - labels
      - ..._gd.nii.gz
   
    -val
    - images_c0
      - ..._c0.nii.gz
    - images_de
      - ..._de.nii.gz
    - images_t2
      - ..._t2.nii.gz
    - labels
      - ..._gd.nii.gz

   -test
    - test_3modalities
      - images_c0
        - ..._c0.nii.gz
      - images_de
        - ..._de.nii.gz
      - images_t2
        - ..._t2.nii.gz
      - labels
        - ..._gd.nii.gz


To train HSCMnet, please uncomment the corresponding line in `demo.sh`, and run `sh demo.sh`.
```bash
# train HSCMnet
# CUDA_VISIBLE_DEVICES=0 python -u main.py --model HSCMnet --batch_size 8 --output_dir logs/HSCMnet --device cuda
```


## How to test
HSCMnet was tested on the public dataset from [MYOPS2020 challenge](https://zmiclab.github.io/zxh/0/myops20/) and two private multi-sequence CMR datasets (pA-CMR and pB-CMR datasets). The trained model weights can be downloaded in the [link1](https://pan.baidu.com/s/1gYrRyIXtBBzUIhlTaGtbIg) (password:`gt81`) or [link2](https://zenodo.org/records/18206832).

We have provided the script of testing U-Net and HSCMnet in `demo.sh`. Please start testing these models as follows.

The setting of test directory is defined in `inference.py` as follows,
```python
if dataset in ['MYOPS2020', 'pA-CMR', 'pB-CMR']:
    test_folder = "../Datasets/{}/test/{}/images_de/".format(dataset, sequence)
    label_folder = "../Datasets/{}/test/{}/labels/".format(dataset, sequence)
else:
    raise ValueError('Invalid dataset: {}'.format(dataset))
```

To test the performance of HSCMnet on the MYOPS2020 dataset, please uncomment the corresponding line in `demo.sh`, and then run `sh demo.sh`.
```bash
# test HSCMnet
# CUDA_VISIBLE_DEVICES=0 python -u main.py --model HSCMnet --eval --dataset MYOPS2020 --sequence test_3modalities --resume logs/HSCMnet/checkpoint.pth --output_dir results --device cuda
```


## Citation
Waiting

Don't hesitate to contact us via [dongjinwecn@qq.com](), if you have any questions.
