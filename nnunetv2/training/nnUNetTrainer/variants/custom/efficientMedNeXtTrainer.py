from typing import Tuple, Union, List

import torch
import numpy as np

from batchgeneratorsv2.helpers.scalar_type import RandomScalar
from batchgeneratorsv2.transforms.base.basic_transform import BasicTransform
from batchgeneratorsv2.transforms.intensity.brightness import MultiplicativeBrightnessTransform
from batchgeneratorsv2.transforms.intensity.contrast import ContrastTransform, BGContrast
from batchgeneratorsv2.transforms.intensity.gamma import GammaTransform
from batchgeneratorsv2.transforms.intensity.gaussian_noise import GaussianNoiseTransform
from batchgeneratorsv2.transforms.nnunet.random_binary_operator import ApplyRandomBinaryOperatorTransform
from batchgeneratorsv2.transforms.nnunet.remove_connected_components import \
    RemoveRandomConnectedComponentFromOneHotEncodingTransform
from batchgeneratorsv2.transforms.nnunet.seg_to_onehot import MoveSegAsOneHotToDataTransform
from batchgeneratorsv2.transforms.noise.gaussian_blur import GaussianBlurTransform
from batchgeneratorsv2.transforms.spatial.low_resolution import SimulateLowResolutionTransform
from batchgeneratorsv2.transforms.spatial.mirroring import MirrorTransform
from batchgeneratorsv2.transforms.spatial.spatial import SpatialTransform
from batchgeneratorsv2.transforms.utils.compose import ComposeTransforms
from batchgeneratorsv2.transforms.utils.deep_supervision_downsampling import DownsampleSegForDSTransform
from batchgeneratorsv2.transforms.utils.nnunet_masking import MaskImageTransform
from batchgeneratorsv2.transforms.utils.pseudo2d import Convert3DTo2DTransform, Convert2DTo3DTransform
from batchgeneratorsv2.transforms.utils.random import RandomTransform
from batchgeneratorsv2.transforms.utils.remove_label import RemoveLabelTansform
from batchgeneratorsv2.transforms.utils.seg_to_regions import ConvertSegmentationToRegionsTransform

from nnunetv2.training.lr_scheduler.polylr import PolyLRScheduler
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer
from nnunetv2.training.data_augmentation.compute_initial_patch_size import get_patch_size
from nnunetv2.training.data_augmentation.custom_transforms.selective_transforms import ChannelTransform
from nnunetv2.configuration import ANISO_THRESHOLD

import inspect

ADAMW_HAS_FUSED = 'fused' in inspect.signature(torch.optim.AdamW.__init__).parameters

class EfficientMedNeXtTrainer(nnUNetTrainer):

    def __init__(self, plans, configuration, fold, dataset_json, device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)

        self.num_epochs = 250
        self.initial_lr = 1e-3

    def configure_optimizers(self):
        # Fused SGD does the whole update in one pass over the parameters instead of several, and GradScaler hands it
        # the inf check on the GPU instead of making the host wait for it every step. It computes the same update as
        # foreach SGD (nnunetv2/tests/test_training_loop_host_overhead.py)
        fused = self.device.type == 'cuda' and ADAMW_HAS_FUSED
        optimizer = torch.optim.AdamW(self.network.parameters(), self.initial_lr, weight_decay=self.weight_decay,
                                      **({'fused': True} if fused else {}))
        lr_scheduler = PolyLRScheduler(optimizer, self.initial_lr, self.num_epochs)
        return optimizer, lr_scheduler

    def configure_rotation_dummyDA_mirroring_and_inital_patch_size(self):
        rotation_for_DA, do_dummy_2d_data_aug, initial_patch_size, mirror_axes = \
            super().configure_rotation_dummyDA_mirroring_and_inital_patch_size()
        #mirror_axes = None
        #self.inference_allowed_mirroring_axes = None
        return rotation_for_DA, do_dummy_2d_data_aug, initial_patch_size, mirror_axes

    def set_deep_supervision_enabled(self, enabled: bool):
        self.network.do_ds = enabled

    def _get_deep_supervision_scales(self):
        if not self.enable_deep_supervision:
            return None
        n_outputs = 5  # MedNeXt DS heads: full res + 4 downsampled levels (incl. bottleneck)
        return [[1.0 / 2 ** i] * 3 for i in range(n_outputs)]

class EfficientMedNeXtPretraining(EfficientMedNeXtTrainer):

    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)

        self.initial_lr = 2e-4

class EfficientMedNeXtPETFDG(EfficientMedNeXtTrainer):

    def __init__(self, plans, configuration, fold, dataset_json, device = torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)

        self.num_epochs = 250
        self.initial_lr = 5e-4

    def configure_rotation_dummyDA_mirroring_and_inital_patch_size(self):
        """
        This function is stupid and certainly one of the weakest spots of this implementation. Not entirely sure how we can fix it.
        """
        patch_size = self.configuration_manager.patch_size
        dim = len(patch_size)
        # todo rotation should be defined dynamically based on patch size (more isotropic patch sizes = more rotation)
        if dim == 2:
            do_dummy_2d_data_aug = False
            # todo revisit this parametrization
            if max(patch_size) / min(patch_size) > 1.5:
                rotation_for_DA = (-15. / 360 * 2. * np.pi, 15. / 360 * 2. * np.pi)
            else:
                rotation_for_DA = (-180. / 360 * 2. * np.pi, 180. / 360 * 2. * np.pi)
            mirror_axes = (0, 1)
        elif dim == 3:
            # todo this is not ideal. We could also have patch_size (64, 16, 128) in which case a full 180deg 2d rot would be bad
            # order of the axes is determined by spacing, not image size
            do_dummy_2d_data_aug = (max(patch_size) / patch_size[0]) > ANISO_THRESHOLD
            if do_dummy_2d_data_aug:
                # why do we rotate 180 deg here all the time? We should also restrict it
                rotation_for_DA = (-10. / 360 * 2. * np.pi, 10. / 360 * 2. * np.pi)
            else:
                rotation_for_DA = (-10. / 360 * 2. * np.pi, 10. / 360 * 2. * np.pi)
            mirror_axes = (0, 1, 2)
        else:
            raise RuntimeError()

        # todo this function is stupid. It doesn't even use the correct scale range (we keep things as they were in the
        #  old nnunet for now)
        initial_patch_size = get_patch_size(patch_size[-dim:],
                                            rotation_for_DA,
                                            rotation_for_DA,
                                            rotation_for_DA,
                                            (0.85, 1.25))
        if do_dummy_2d_data_aug:
            initial_patch_size[0] = patch_size[0]

        self.print_to_log_file(f'do_dummy_2d_data_aug: {do_dummy_2d_data_aug}')
        self.inference_allowed_mirroring_axes = mirror_axes

        return rotation_for_DA, do_dummy_2d_data_aug, initial_patch_size, mirror_axes

    @staticmethod
    def get_training_transforms(
            patch_size: Union[np.ndarray, Tuple[int]],
            rotation_for_DA: RandomScalar,
            deep_supervision_scales: Union[List, Tuple, None],
            mirror_axes: Tuple[int, ...],
            do_dummy_2d_data_aug: bool,
            use_mask_for_norm: List[bool] = None,
            is_cascaded: bool = False,
            foreground_labels: Union[Tuple[int, ...], List[int]] = None,
            regions: List[Union[List[int], Tuple[int, ...], int]] = None,
            ignore_label: int = None,
        ) -> BasicTransform:
            transforms = []
            if do_dummy_2d_data_aug:
                ignore_axes = (0,)
                transforms.append(Convert3DTo2DTransform())
                patch_size_spatial = patch_size[1:]
            else:
                patch_size_spatial = patch_size
                ignore_axes = None
            transforms.append(
                SpatialTransform(
                    patch_size_spatial, patch_center_dist_from_border=0, random_crop=False, p_elastic_deform=0,
                    p_rotation=0.2,
                    rotation=rotation_for_DA, 
                    p_scaling=0.2, 
                    scaling=(0.85, 1.15), 
                    p_synchronize_scaling_across_axes=1,
                    bg_style_seg_sampling=False,
                    border_mode_seg='constant',
                    padding_value_seg=-1,
                )
            )
    
            if do_dummy_2d_data_aug:
                transforms.append(Convert2DTo3DTransform())
    
            transforms.append(RandomTransform(
                GaussianNoiseTransform(
                    noise_variance=(0, 0.1),
                    p_per_channel=1,
                    synchronize_channels=True
                ), apply_probability=0.1
            ))
            transforms.append(RandomTransform(
                GaussianBlurTransform(
                    blur_sigma=(0.75, 1.),
                    synchronize_channels=False,
                    synchronize_axes=False,
                    p_per_channel=0.5, benchmark=True
                ), apply_probability=0.2
            ))
            transforms.append(RandomTransform(
                ChannelTransform(
                    MultiplicativeBrightnessTransform(
                        multiplier_range=BGContrast((0.75, 1.25)),
                        synchronize_channels=False,
                        p_per_channel=1
                    ), allowed_channels=(0,)
                ), apply_probability=0.15
            ))
            transforms.append(RandomTransform(
                ChannelTransform(
                    ContrastTransform(
                        contrast_range=BGContrast((0.75, 1.25)),
                        preserve_range=True,
                        synchronize_channels=False,
                        p_per_channel=1
                    ), allowed_channels=(0,)
                ), apply_probability=0.15
            ))
            transforms.append(RandomTransform(
                ChannelTransform(
                    GammaTransform(
                        gamma=BGContrast((0.7, 1.5)),
                        p_invert_image=1,
                        synchronize_channels=False,
                        p_per_channel=1,
                        p_retain_stats=1
                    ), allowed_channels=(0,)
                ), apply_probability=0.15
            ))
            transforms.append(RandomTransform(
                ChannelTransform(
                    GammaTransform(
                        gamma=BGContrast((0.7, 1.5)),
                        p_invert_image=0,
                        synchronize_channels=False,
                        p_per_channel=1,
                        p_retain_stats=1
                    ), allowed_channels=(0,)
                ), apply_probability=0.3
            ))
            if mirror_axes is not None and len(mirror_axes) > 0:
                transforms.append(
                    MirrorTransform(
                        allowed_axes=mirror_axes
                    )
                )
    
            if use_mask_for_norm is not None and any(use_mask_for_norm):
                transforms.append(MaskImageTransform(
                    apply_to_channels=[i for i in range(len(use_mask_for_norm)) if use_mask_for_norm[i]],
                    channel_idx_in_seg=0,
                    set_outside_to=0,
                ))
    
            transforms.append(
                RemoveLabelTansform(-1, 0)
            )
            if is_cascaded:
                assert foreground_labels is not None, 'We need foreground_labels for cascade augmentations'
                transforms.append(
                    MoveSegAsOneHotToDataTransform(
                        source_channel_idx=1,
                        all_labels=foreground_labels,
                        remove_channel_from_source=True
                    )
                )
                transforms.append(
                    RandomTransform(
                        ApplyRandomBinaryOperatorTransform(
                            channel_idx=list(range(-len(foreground_labels), 0)),
                            strel_size=(1, 8),
                            p_per_label=0.5
                        ), apply_probability=0.4
                    )
                )
                transforms.append(
                    RandomTransform(
                        RemoveRandomConnectedComponentFromOneHotEncodingTransform(
                            channel_idx=list(range(-len(foreground_labels), 0)),
                            fill_with_other_class_p=0,
                            dont_do_if_covers_more_than_x_percent=0.15,
                            p_per_label=0.5
                        ), apply_probability=0.2
                    )
                )
    
            if regions is not None:
                # the ignore label must also be converted
                transforms.append(
                    ConvertSegmentationToRegionsTransform(
                        regions=list(regions) + [ignore_label] if ignore_label is not None else regions,
                        channel_in_seg=0
                    )
                )
    
            if deep_supervision_scales is not None:
                transforms.append(DownsampleSegForDSTransform(ds_scales=deep_supervision_scales))
    
            return ComposeTransforms(transforms)
