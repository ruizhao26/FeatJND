## [ICML 2026] Just Noticeable Difference Modeling for Deep Visual Features

<h4 align="center"> Rui Zhao<sup>1</sup>, Wenrui Li<sup>2</sup>, Lin Zhu<sup>3</sup>, Yajing Zheng<sup>4</sup>, Weisi Lin<sup>* 1</sup> </h4>
<h4 align="center">1. College of Computing and Data Science, Nanyang Technological University, Singapore<br>
2. Department of Computer Science and Technology, Harbin Institute of Technology, Harbin, China<br>
3. School of Artificial Intelligence, Beijing Normal University, Beijing, China<br>
4. School of Computer Science, Peking University, Beijing, China
</h4><br>


This repository contains the official source code for our paper:

Just Noticeable Difference Modeling for Deep Visual Features

ICML 2026 **[Spotlight]**



## For Image Classification

Enter folder `ImgCls`：

#### 1. Environment:

You can choose cudatoolkit version to match your server. The code is tested on PyTorch 2.8.0+cu129 and Python 3.13.5 .

```bash
conda create -n fjnd python==3.13.5
conda activate fjnd
# You can choose the PyTorch version you like, we recommand version >= 2
# For example
pip install torch==2.8.0 torchvision==0.23.0 --index-url https://download.pytorch.org/whl/cu129
pip install tensorboard
```

#### 2. Data Preparation: ImageNet

#### 3. Train

```shell
cd shells &&
bash train_template.sh  $your_gpu_id  $model_name_eg_swin_s
```

The pretrained JND models are available through `ImgCls/ckpt_jnd` in [ [Link](https://pan.baidu.com/s/1Lw9Jh-9mc19Qd87lKjN63w?pwd=N4B1) ] (password: N4B1)



---



## For Object Detection and Instance Segmentation (except PVT)

Enter folder `ObjDet`：

#### 1. Environment:

The environment preparation is somewhat tough since we use the MMCV for object detection.

```shell
# 1. Create a new environment
conda create -n fjnd_od211 python=3.8 -y
conda activate fjnd_od211

# 2. Install PyTorch 1.10.2 (as well as CUDA 11.3)
pip install torch==1.10.2 torchvision==0.11.3 -f https://download.pytorch.org/whl/cu113/torch_stable.html

# 3. Install mmcv-full ([correponding version])
pip install mmcv-full==1.3.18 -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.10.0/index.html

# 4. Install dependet packages
pip install cython==0.29.33 mmpycocotools==12.0.2 timm==0.6.13 terminaltables six tensorboardX
## [ATTENTION PLEASE] after finish installing mypycocotools，
## need to modify $your_anaconda_root/anaconda3/envs/fjnd_od211/lib/python3.8/site-packages/pycocotools/cocoeval.py as below
## replace all np.float --> np.float64

# 5. Build mmdet 2.11.0
python setup.py develop
```

#### 2. Data Preparation: MS COCO 2017

#### 3. Checkpoints of the object detection models

You can download through `ObjDet/ckpt` [ [Link](https://pan.baidu.com/s/1Lw9Jh-9mc19Qd87lKjN63w?pwd=N4B1) ] (password: N4B1) and put them into the `ckpt` folder in the `ObjDet`

#### 4. Train

```
cd shells &&
bash train_template.sh  $your_gpu_id  $model_name_eg_swin_s
```

The pretrained JND models are available through `ObjDet/ckpt_jnd` in [ [Link](https://pan.baidu.com/s/1Lw9Jh-9mc19Qd87lKjN63w?pwd=N4B1) ] (password: N4B1)



---



## For Object Detection and Instance Segmentation (for PVT)

Enter folder `ObjDet_pvt`：

#### 1. Environment:

The environment preparation is somewhat tough since we use the MMCV for object detection.

```shell
# 1. Create a new environment
conda create -n fjnd_od218 python=3.8 -y
conda activate fjnd_od218

# 2. Install PyTorch 1.10.2 (as well as CUDA 11.3)
pip install torch==1.10.2 torchvision==0.11.3 -f https://download.pytorch.org/whl/cu113/torch_stable.html

# 3. Install mmcv-full ([correponding version])
pip install mmcv-full==1.3.18 -f https://download.openmmlab.com/mmcv/dist/cu113/torch1.10.0/index.html

# 4. Install dependet packages
pip install cython==0.29.33 mmpycocotools==12.0.2 timm==0.6.13 terminaltables six tensorboardX
## [ATTENTION PLEASE] after finish installing mypycocotools，
## need to modify $your_anaconda_root/anaconda3/envs/fjnd_od218/lib/python3.8/site-packages/pycocotools/cocoeval.py as below
## replace all np.float --> np.float64

# 5. Build mmdet 2.18.0
python setup.py develop
```

#### 2. Data Preparation: MS COCO 2017

#### 3. Checkpoints of the object detection models

You can download through `ObjDet_pvt/ckpt` [ [Link](https://pan.baidu.com/s/1Lw9Jh-9mc19Qd87lKjN63w?pwd=N4B1) ] (password: N4B1) and put them into the `ckpt` folder in the `ObjDet_pvt`

#### 4. Train

```
cd shells &&
bash train_template.sh  $your_gpu_id  $model_name_eg_swin_s
```

The pretrained JND models are available through `ObjDet/ckpt_jnd` in [ [Link](https://pan.baidu.com/s/1Lw9Jh-9mc19Qd87lKjN63w?pwd=N4B1) ] (password: N4B1)



## Citations

If you find this code useful in your research, please consider citing our paper:

```
@inproceedings{zhao2026Just,
  title={Just Noticeable Difference Modeling for Deep Visual Features},
  author={Zhao, Rui and Li, Wenrui and Zhu, Lin and Zheng, Yajing and Lin, Weisi},
  booktitle={International Conference on Machine Learning (ICML)},
  year={2026}
}
```