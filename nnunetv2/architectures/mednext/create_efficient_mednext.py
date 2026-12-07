from nnunetv2.architectures.mednext.EfficientMedNeXt import EfficientMedNeXt

def create_efficient_mednext_tiny(num_input_channels, num_classes, n_channels=32, kernel_sizes=[1,3,5], strides=[1,1,1], uniform_dec_channels=None, ds=False, mode='train'):

    return EfficientMedNeXt(
        input_channels = num_input_channels, 
        n_channels = n_channels,
        num_classes = num_classes, 
        kernel_sizes=kernel_sizes,
        strides=strides,
        uniform_dec_channels=uniform_dec_channels,         
        deep_supervision=ds,             
        do_res=True,                     
        do_res_up_down = True,
        block_counts = [2,2,2,2,2,2,2,2,2],
        do_checkpointing = 'outside_block',
        mode = mode
    )

def create_efficient_mednext_small(num_input_channels, num_classes, n_channels=32, kernel_sizes=[1,3,5], strides=[1,1,1], uniform_dec_channels=None, ds=False, mode='train'):

    return EfficientMedNeXt(
        input_channels = num_input_channels, 
        n_channels = n_channels,
        num_classes = num_classes, 
        kernel_sizes=kernel_sizes,
        strides=strides,
        uniform_dec_channels=uniform_dec_channels,                     
        deep_supervision=ds,             
        do_res=True,                     
        do_res_up_down = True,
        block_counts = [3,3,5,5,7,5,5,3,3],
        do_checkpointing = 'outside_block',
        mode = mode
    )

def create_efficient_mednext_medium(num_input_channels, num_classes, n_channels=32, kernel_sizes=[1,3,5], strides=[1,1,1], uniform_dec_channels=None, ds=False, mode='train'):

    return EfficientMedNeXt(
        input_channels = num_input_channels, 
        n_channels = n_channels,
        num_classes = num_classes, 
        kernel_sizes=kernel_sizes,
        strides=strides,
        uniform_dec_channels=uniform_dec_channels,        
        deep_supervision=ds,             
        do_res=True,                     
        do_res_up_down = True,
        block_counts = [3,4,4,4,4,4,4,4,3],
        do_checkpointing = 'outside_block',
        mode = mode
    )

def create_efficient_mednext(num_input_channels, num_classes, model_id, n_channels=32, kernel_sizes=[1,3,5], strides=[1,1,1],
                      uniform_dec_channels=None, deep_supervision=False, mode='train'):

    model_dict = {
        'T': create_efficient_mednext_tiny,
        'S': create_efficient_mednext_small,
        'M': create_efficient_mednext_medium,
        }
    
    return model_dict[model_id](
        num_input_channels, num_classes, n_channels, kernel_sizes, 
        strides, uniform_dec_channels, deep_supervision, mode=mode,
        )