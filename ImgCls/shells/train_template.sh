cd ../ &&
CUDA_VISIBLE_DEVICES=$1 python3 main.py \
--model_cls $2 \
--dataset imagenet \
--batch_size 128 \
--epochs 30 \
--lr 1e-4 \
--seed 2728 \
--lambda_ce 50 \
--lambda_mag 1 \
--mag_spatial_norm 1 \
--noise_clip 10 \
--logs_file_name logs/train