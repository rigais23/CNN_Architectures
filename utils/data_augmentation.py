import torch
from torchvision.transforms import v2

class DataAugmentationSimple:
    def __init__(self, image_size = 224):
        '''
        Base Transform (without randomness)
        '''
        self.transforms = v2.Compose([
            # Transform to Tensor
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale = True),

            # Augmentation
            v2.Resize(size=256, antialias=True),
            v2.CenterCrop(size=(image_size, image_size)),

            # Normalization
            v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) # Values of the ImageNet1k_V1 means and standard deviations
        ])
    
    def __call__(self, image):
        return self.transforms(image)
    
def apply_pixel_avg(x):
    if isinstance(x, torch.Tensor):
        # Calculates the mean across the channel dimension and expands it back
        return x.mean(dim=0, keepdim=True).expand_as(x)
    return x

class DataAugmentationExtended:
    def __init__(self, num_classes, image_size = 224):
        '''
        EXtended Data Augmentation Class
        '''
        self.num_classes = num_classes
        # Pixel Color Avg 
        pixel_avg_transform = v2.Lambda(apply_pixel_avg)
    
        # Image Level Transformations
        self.transforms = v2.Compose([
            # Transform to Tensor
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale = True),

            v2.Resize(size=256, antialias=True),
            v2.CenterCrop(size=(image_size, image_size)),
            v2.RandomHorizontalFlip(p=0.5),
            v2.ColorJitter(brightness=0.2, contrast= 0.2, saturation= 0.2, hue=0.2),
            v2.RandomGrayscale(p=0.2),
            v2.RandomApply([pixel_avg_transform], p=0.2),

            # Normalization 
            v2.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]) # Values of the ImageNet1k_V1 means and standard deviations
        ])
    
    def __call__(self, image):
        '''
        Apply Image Level Transformations
        '''
        return self.transforms(image)