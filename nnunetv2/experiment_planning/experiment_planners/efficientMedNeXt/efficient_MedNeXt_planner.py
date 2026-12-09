from copy import deepcopy
from typing import Union, List, Tuple

import numpy as np

from nnunetv2.experiment_planning.experiment_planners.default_experiment_planner import ExperimentPlanner
from nnunetv2.experiment_planning.experiment_planners.network_topology import get_pool_and_conv_props
from nnunetv2.architectures.mednext.EfficientMedNeXt import EfficientMedNeXt

class EfficientMedNeXtPlanner(ExperimentPlanner):

    def __init__(self, dataset_name_or_id: Union[str, int],
                    gpu_memory_target_in_gb: float = 8,
                    preprocessor_name: str = 'DefaultPreprocessor', 
                    plans_name: str = 'EfficientMedNeXtPlans',
                    overwrite_target_spacing: Union[List[float], Tuple[float, ...]] = None,
                    suppress_transpose: bool = False):
        super().__init__(dataset_name_or_id, gpu_memory_target_in_gb, preprocessor_name, plans_name,
                         overwrite_target_spacing, suppress_transpose)

        self.UNet_class = EfficientMedNeXt
        self.block_counts = [3,3,5,5,7,5,5,3,3]


    def get_plans_for_configuration(self,
                                    spacing: Union[np.ndarray, Tuple[float, ...], List[float]],
                                    median_shape: Union[np.ndarray, Tuple[int, ...]],
                                    data_identifier: str,
                                    approximate_n_voxels_dataset: float,
                                    _cache: dict) -> dict:
        def _features_per_stage(num_stages, max_num_features) -> Tuple[int, ...]:
            return tuple([min(max_num_features, self.UNet_base_num_features * 2 ** i) for
                            i in range(num_stages)])

        def _keygen(patch_size, strides):
            return str(patch_size) + '_' + str(strides)

        assert all([i > 0 for i in spacing]), f"Spacing must be > 0! Spacing: {spacing}"
        num_input_channels = len(self.dataset_json['channel_names'].keys()
                                    if 'channel_names' in self.dataset_json.keys()
                                    else self.dataset_json['modality'].keys())
        max_num_features = self.UNet_max_features_2d if len(spacing) == 2 else self.UNet_max_features_3d

        # print(spacing, median_shape, approximate_n_voxels_dataset)
        # find an initial patch size
        # we first use the spacing to get an aspect ratio
        tmp = 1 / np.array(spacing)

        # we then upscale it so that it initially is certainly larger than what we need (rescale to have the same
        # volume as a patch of size 256 ** 3)
        # this may need to be adapted when using absurdly large GPU memory targets. Increasing this now would not be
        # ideal because large initial patch sizes increase computation time because more iterations in the while loop
        # further down may be required.
        if len(spacing) == 3:
            initial_patch_size = [round(i) for i in tmp * (256 ** 3 / np.prod(tmp)) ** (1 / 3)]
        elif len(spacing) == 2:
            initial_patch_size = [round(i) for i in tmp * (2048 ** 2 / np.prod(tmp)) ** (1 / 2)]
        else:
            raise RuntimeError()

        # clip initial patch size to median_shape. It makes little sense to have it be larger than that. Note that
        # this is different from how nnU-Net v1 does it!
        # todo patch size can still get too large because we pad the patch size to a multiple of 2**n
        initial_patch_size = np.array([min(i, j) for i, j in zip(initial_patch_size, median_shape[:len(spacing)])])

        # use that to get the network topology. Note that this changes the patch_size depending on the number of
        # pooling operations (must be divisible by 2**num_pool in each axis)
        network_num_pool_per_axis, pool_op_kernel_sizes, conv_kernel_sizes, patch_size, \
        shape_must_be_divisible_by = get_pool_and_conv_props(spacing, initial_patch_size,
                                                                self.UNet_featuremap_min_edge_length,
                                                                999999)
        num_stages = len(pool_op_kernel_sizes)

        architecture_kwargs = {
            'network_class_name': self.UNet_class.__module__ + '.' + self.UNet_class.__name__,
            'arch_kwargs': {
                'n_channels': 16,
                'kernel_sizes': [1,3,5],
                'strides': [1,1,1],
                'uniform_dec_channels': None,
                'do_checkpointing': False,
                'do_res': True,
                'do_res_up_down': True,
                'block_counts': self.block_counts,
            },
            '_kw_requires_import': ()
        }

        batch_size = 2                  # This is fine perhaps...?
        patch_size = [96, 128, 128]     # We are going for a memory efficient model

        return self.assemble_plan(data_identifier, batch_size, patch_size, median_shape, spacing, architecture_kwargs)

class EfficientMedNeXtTPlanner(EfficientMedNeXtPlanner):

    def __init__(self, dataset_name_or_id: Union[str, int],
                    gpu_memory_target_in_gb: float = 8,
                    preprocessor_name: str = 'DefaultPreprocessor', 
                    plans_name: str = 'EfficientMedNeXtTPlans',
                    overwrite_target_spacing: Union[List[float], Tuple[float, ...]] = None,
                    suppress_transpose: bool = False):
        super().__init__(dataset_name_or_id, gpu_memory_target_in_gb, preprocessor_name, plans_name,
                         overwrite_target_spacing, suppress_transpose)

        self.block_counts = [2,2,3,3,3,3,3,2,2]

class EfficientMedNeXtMPlanner(EfficientMedNeXtPlanner):

    def __init__(self, dataset_name_or_id: Union[str, int],
                    gpu_memory_target_in_gb: float = 8,
                    preprocessor_name: str = 'DefaultPreprocessor', 
                    plans_name: str = 'EfficientMedNeXtMPlans',
                    overwrite_target_spacing: Union[List[float], Tuple[float, ...]] = None,
                    suppress_transpose: bool = False):
        super().__init__(dataset_name_or_id, gpu_memory_target_in_gb, preprocessor_name, plans_name,
                         overwrite_target_spacing, suppress_transpose)

        self.block_counts = [3,3,6,6,8,6,6,3,3]

class EfficientMedNeXtLPlanner(EfficientMedNeXtPlanner):

    def __init__(self, dataset_name_or_id: Union[str, int],
                    gpu_memory_target_in_gb: float = 8,
                    preprocessor_name: str = 'DefaultPreprocessor', 
                    plans_name: str = 'EfficientMedNeXtLPlans',
                    overwrite_target_spacing: Union[List[float], Tuple[float, ...]] = None,
                    suppress_transpose: bool = False):
        super().__init__(dataset_name_or_id, gpu_memory_target_in_gb, preprocessor_name, plans_name,
                         overwrite_target_spacing, suppress_transpose)

        self.block_counts = [4,4,6,6,8,6,6,4,4]