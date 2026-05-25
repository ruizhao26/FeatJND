import os
from mmdet.datasets import build_dataset, build_dataloader

def make_coco2017_train_loader(
    root='/path/to/COCO2017',  # including train2017/ and annotations/instances_train2017.json under the path
    batch_size=2,
    num_workers=4,
):


    img_norm_cfg = dict(mean=[123.675, 116.28, 103.53], std=[58.395, 57.12, 57.375], to_rgb=True)

    train_data_cfg = dict(
        type='CocoDataset',
        ann_file=os.path.join(root, 'annotations', 'instances_train2017.json'),
        img_prefix=os.path.join(root, 'train2017/'),
        classes=None,  # 用 COCO 默认 80 类
        pipeline=[
                dict(type='LoadImageFromFile'),
                dict(type='LoadAnnotations', with_bbox=True, with_mask=True),
                dict(type='RandomFlip', flip_ratio=0.5),
                dict(type='AutoAugment',
                    policies=[

                        [dict(type='Resize',
                            img_scale=[(640, 640),],
                            multiscale_mode='value',
                            keep_ratio=True)
                        ],

                    ]),
                dict(type='Normalize', **img_norm_cfg),
                dict(type='Pad', size_divisor=32),
                dict(type='DefaultFormatBundle'),
                dict(type='Collect', keys=['img', 'gt_bboxes', 'gt_labels', 'gt_masks']),
            ]
    )

    train_dataset = build_dataset(train_data_cfg)
    # notice：build_dataloader will automatically use mmcv's DataContainer/Scatter etc.
    train_loader = build_dataloader(
        train_dataset,
        samples_per_gpu=batch_size,
        workers_per_gpu=num_workers,
        num_gpus=1,
        dist=False,
        shuffle=True,
    )
    return train_loader
