cd .. &&
CUDA_VISIBLE_DEVICES=$1 python3 -W ignore train.py \
configs/mask_rcnn_$2.py \
ckpt/mask_rcnn_$2.pth \
--model_det_name $2 \
--eval bbox segm \
--batch_size 2 \
--epochs 10 \
--lr 2e-5 \
--seed 2728 \
--lambda_det 200 \
--lambda_mag 1 \
--noise_clip 10 \
--logs_file_name logs/train