import random
import torchvision.transforms.functional as F
from spatx_core.augmentation.augmentation import BaseAugmentation

class _BaseD8Augmentation(BaseAugmentation):
    name  = "_BaseD8Augmentation"
    def __init__(self, image):
        super().__init__()
        self.image = image

class Identity(_BaseD8Augmentation):
    name = "Identity"
    def apply(self):
        return self.image

class Rotate90(_BaseD8Augmentation):
    name = "Rotate90"
    def apply(self):
        return F.rotate(self.image, 90)

class Rotate180(_BaseD8Augmentation):
    name = "Rotate180"
    def apply(self):
        return F.rotate(self.image, 180)

class Rotate270(_BaseD8Augmentation):
    name = "Rotate270"
    def apply(self):
        return F.rotate(self.image, 270)

class FlipHorizontal(_BaseD8Augmentation):
    name = "FlipHorizontal"
    def apply(self):
        return F.hflip(self.image)

class FlipVertical(_BaseD8Augmentation):
    name = "FlipVertical"
    def apply(self):
        return F.vflip(self.image)

class FlipDiagonal1(_BaseD8Augmentation):
    name = "FlipDiagonal1"
    def apply(self):
        return F.hflip(F.rotate(self.image, 90))

class FlipDiagonal2(_BaseD8Augmentation):
    name = "FlipDiagonal2"
    def apply(self):
        return F.hflip(F.rotate(self.image, 270))

class RandomD8(_BaseD8Augmentation):
    name = "RandomD8"
    def __init__(self):
        super().__init__()

class Identity(_BaseD8Augmentation):
    name = "Identity"
    def apply(self, image):
        return image

class Rotate90(_BaseD8Augmentation):
    name = "Rotate90"
    def apply(self, image):
        return F.rotate(image, 90)

class Rotate180(_BaseD8Augmentation):
    name = "Rotate180"
    def apply(self, image):
        return F.rotate(image, 180)

class Rotate270(_BaseD8Augmentation):
    name = "Rotate270"
    def apply(self, image):
        return F.rotate(image, 270)

class FlipHorizontal(_BaseD8Augmentation):
    name = "FlipHorizontal"
    def apply(self, image):
        return F.hflip(image)

class FlipVertical(_BaseD8Augmentation):
    name = "FlipVertical"
    def apply(self, image):
        return F.vflip(image)

class FlipDiagonal1(_BaseD8Augmentation):
    name = "FlipDiagonal1"
    def apply(self, image):
        return F.hflip(F.rotate(image, 90))

class FlipDiagonal2(_BaseD8Augmentation):
    name = "FlipDiagonal2"
    def apply(self, image):
        return F.hflip(F.rotate(image, 270))

class RandomD8(_BaseD8Augmentation):
    name = "RandomD8"
    def apply(self, image):
        ops = [
            lambda x: x,  # identity
            lambda x: F.rotate(x, 90),
            lambda x: F.rotate(x, 180),
            lambda x: F.rotate(x, 270),
            lambda x: F.hflip(x),
            lambda x: F.vflip(x),
            lambda x: F.hflip(F.rotate(x, 90)),
            lambda x: F.hflip(F.rotate(x, 270)),
        ]
        op = random.choice(ops)
        return op(self.image)
