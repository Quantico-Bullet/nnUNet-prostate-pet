from typing import Tuple
from batchgeneratorsv2.transforms.base.basic_transform import BasicTransform, ImageOnlyTransform

class ChannelTransform(ImageOnlyTransform):

    def __init__(self, transform: BasicTransform,  allowed_channels: Tuple[int, ...]):
        super().__init__()

        self.transform = transform
        self.allowed_channels = sorted(set(allowed_channels))

    def _apply_to_image(self, img, **params):
        valid_channels = [c for c in self.allowed_channels if 0 <= c < img.shape[0]]
        if valid_channels:
            sub_img = img[valid_channels]
            
            img[valid_channels] = self.transform(image = sub_img)['image']

        return img

    