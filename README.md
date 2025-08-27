python train_pt.py  \
--hypes_yaml  opencood/hypes_yaml/opv2v/point_semantic_mamba_align.yaml

python train_pt.py  \
--hypes_yaml  opencood/hypes_yaml/opv2v/point_semantic_mamba_align_fg.yaml \ 
--load_pretrained  {previous checkpoint dir}

python train_w_noise.py  \
--hypes_yaml  opencood/hypes_yaml/opv2v/point_semantic_mamba_align_noise.yaml \
--load_pretrained   {previous checkpoint dir}




Example of DDP training:

 python opencood/tools/train_unified.py --ddp --gpu 0,1,2,3 \
 --hypes_yam  opencood/hypes_yaml/opv2v/point_semantic_mamba_align.yaml

