import cv2
import numpy as np
from .augmentor import DataAugment

class Rotate(DataAugment):
    r"""
    Continuous rotation of the `xy`-plane.

    The sample size for `x`- and `y`-axes should be at least :math:`\sqrt{2}` times larger
    than the input size to make sure there is no non-valid region after center-crop.
    
    Args:
        p (float): probability of applying the augmentation. Default: 0.5
    """
    def __init__(self, p=0.5):
        super(Rotate, self).__init__(p=p) 
        self.image_interpolation = cv2.INTER_LINEAR
        self.label_interpolation = cv2.INTER_NEAREST
        self.border_mode = cv2.BORDER_CONSTANT
        self.set_params()

    def set_params(self):
        # sqrt(2)
        self.sample_params['ratio'] = [1.0, 1.42, 1.42]

    def rotate(self, imgs, M, interpolation):
        """Apply one XY transform to every section, preserving integer label IDs."""
        height, width = imgs.shape[-2:]
        if interpolation == cv2.INTER_NEAREST:
            # OpenCV cannot warp uint32 or uint64 labels. Warp indices once and
            # sample the original values without converting IDs to floating point.
            indices = np.arange(height * width, dtype=np.float64).reshape(height, width)
            source = cv2.warpAffine(indices, M, (width, height), flags=interpolation,
                                    borderMode=self.border_mode, borderValue=-1).astype(np.intp)
            result = imgs.reshape(*imgs.shape[:-2], -1)[..., source]
            result[..., source < 0] = 0
            return result
        result = np.empty_like(imgs)
        for z, section in enumerate(imgs):
            result[z] = cv2.warpAffine(section, M, (width, height), flags=interpolation,
                                       borderMode=self.border_mode)
        return result

    def __call__(self, data, random_state=np.random):

        if 'label' in data and data['label'] is not None:
            image, label = data['image'], data['label']
        else:
            image, label = data['image'], None

        height, width = image.shape[-2:]
        random_angle = random_state.rand()*360.0
        M = cv2.getRotationMatrix2D((width/2, height/2), random_angle, 1)
        M_x4 = cv2.getRotationMatrix2D((width/8, height/8), random_angle, 1)
        M_x16 = cv2.getRotationMatrix2D((width/32, height/32), random_angle, 1)

        output = {}
        output['image'] = self.rotate(image, M, self.image_interpolation)
        if label is not None:
            output['label'] = self.rotate(label, M, self.label_interpolation)
        if 'feature' in data:
            output['feature'] = np.zeros_like(data['feature'])
            for c in range(data['feature'].shape[0]):
                output['feature'][c, :] = self.rotate(data['feature'][c, :], M_x4, self.image_interpolation)
        if 'embedding' in data:
            output['embedding'] = np.zeros_like(data['embedding'])
            for c in range(data['embedding'].shape[0]):
                output['embedding'][c, :] = self.rotate(data['embedding'][c, :], M_x16, self.image_interpolation)
        if 'distance' in data:
            output['distance'] = self.rotate(data['distance'], M, self.label_interpolation)
        if 'flow' in data:
            output['flow'] = np.zeros_like(data['flow'])
            for c in range(data['flow'].shape[0]):
                output['flow'][c, :] = self.rotate(data['flow'][c, :], M_x4, self.image_interpolation)

        return output
