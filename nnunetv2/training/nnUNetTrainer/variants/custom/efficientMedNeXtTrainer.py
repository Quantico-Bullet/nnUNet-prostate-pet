import torch

from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer

class EfficientMedNeXtTrainer(nnUNetTrainer):

    def __init__(self, plans, configuration, fold, dataset_json, device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)

        self.num_epochs = 250

    def configure_rotation_dummyDA_mirroring_and_inital_patch_size(self):
        rotation_for_DA, do_dummy_2d_data_aug, initial_patch_size, mirror_axes = \
            super().configure_rotation_dummyDA_mirroring_and_inital_patch_size()
        mirror_axes = None
        self.inference_allowed_mirroring_axes = None
        return rotation_for_DA, do_dummy_2d_data_aug, initial_patch_size, mirror_axes

    def set_deep_supervision_enabled(self, enabled: bool):
        self.network.do_ds = enabled

    def _get_deep_supervision_scales(self):
        if not self.enable_deep_supervision:
            return None
        n_outputs = 5  # MedNeXt DS heads: full res + 4 downsampled levels (incl. bottleneck)
        return [[1.0 / 2 ** i] * 3 for i in range(n_outputs)]
    