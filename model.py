import torch.nn as nn
import segmentation_models_pytorch as smp


def build_model():
    # SegFormer-B3, same layers as in training (v9_segformer_b3_cp)
    # 5 output channels: background + defect_a..d, plus a 4-way head (is each defect in the image?)
    model = smp.Segformer(encoder_name="mit_b3", encoder_weights=None, decoder_segmentation_channels=768,
                          classes=5, aux_params={"classes": 4, "pooling": "max", "dropout": 0.3})

    # first layer takes 1 gray channel instead of RGB
    first = model.encoder.patch_embed1.proj
    model.encoder.patch_embed1.proj = nn.Conv2d(1, first.out_channels, first.kernel_size, first.stride, first.padding)
    return model
