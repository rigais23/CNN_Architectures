import os
from enum import Enum

# Global Variables
ROOT = os.path.join('data')
BATCH_SIZE = 128
EPOCHS = 10
NUM_CLASSES = 20
VOC_CLASSES = {'aeroplane': 0, 'bicycle': 1, 'bird': 2, 'boat': 3, 'bottle': 4, 'bus': 5, 'car': 6, 'cat': 7, 'chair': 8, 'cow': 9, 'diningtable': 10, 'dog': 11, 'horse': 12, 'motorbike': 13, 'person': 14, 'pottedplant': 15, 'sheep': 16, 'sofa': 17, 'train': 18, 'tvmonitor': 19}
DECISION_THRESHOLD = 0.5
PER_CLASS_THRESHOLD = {0: 0.50, 1: 0.47, 2: 0.48, 3: 0.45, 4: 0.25, 5: 0.45, 6: 0.40, 7: 0.50, 8: 0.37, 9: 0.48, 10: 0.43, 
                      11: 0.48, 12: 0.44, 13: 0.48, 14: 0.50, 15: 0.32, 16: 0.49, 17: 0.33, 18: 0.50, 19: 0.44}

class ModelEnum(Enum):
    RESNET18 = "resnet18"
    RESNET50 = "resnet50"
    MOBILENET_V3_LARGE = "mobilenet_v3_large"
    EFFICIENTNET_B0 = "efficientnet_b0" 
