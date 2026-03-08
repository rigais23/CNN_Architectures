import os
import cv2
import numpy as np
import torch
import xml.etree.ElementTree as ET
import torchvision.transforms.functional as F

from config import NUM_CLASSES, VOC_CLASSES

from torch.utils.data import Dataset

class VOCDataset(Dataset):
    def __init__(self, root, split="train", img_size=224, transform=None):
        self.root = root
        self.img_size = img_size
        self.split = split
        self.transform = transform

        split_file = os.path.join(root, f"{split}.txt")
        if not os.path.exists(split_file):
            raise FileNotFoundError(f"{split_file} not found")

        with open(split_file, "r") as f:
            self.data_list = [line.strip() for line in f]

        self.annotations = {}
        self.boxes = np.ndarray([1,7], dtype=int)
        for f in self.data_list:
            xml_path = os.path.join(self.root, self.split, "annotations", f + ".xml")
            labels, boxes = self._read_content(xml_path)
            self.annotations[f] = labels
            self.boxes = np.vstack([self.boxes, np.array(boxes)])
    
    def _read_content(self, xml_file: str):
        tree = ET.parse(xml_file)
        root = tree.getroot()

        labels = []
        boxes = []
        
        size = root.find("size")
        width = int(float(size.find("width").text))
        height = int(float(size.find("height").text))
        

        for obj in root.iter("object"):
            classname = obj.find("name").text
            labels.append(VOC_CLASSES[classname])
                        
            bnd = obj.find("bndbox")
            xmin = int(float(bnd.find("xmin").text))
            ymin = int(float(bnd.find("ymin").text))
            xmax = int(float(bnd.find("xmax").text))
            ymax = int(float(bnd.find("ymax").text))

            boxes.append([VOC_CLASSES[classname], xmin, ymin, xmax, ymax, width, height])

        return labels, boxes

    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, idx):
        f = self.data_list[idx]

        img_path = os.path.join(self.root, self.split, "images", f + ".jpg")
        img = cv2.imread(img_path)
        img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        img_tensor = torch.from_numpy(img).permute(2, 0, 1)

        # Data Augmentation
        if self.transform:
            img_tensor = self.transform(img_tensor)
        else:
            img_tensor = F.resize(img_tensor, [self.img_size, self.img_size], antialias=True)
            img_tensor = img_tensor.float() / 255.0

        classes = np.zeros(NUM_CLASSES, dtype=np.float32)
        for c in self.annotations[f]:
            classes[c] = 1.0

        target_tensor = torch.from_numpy(classes)

        return img_tensor, target_tensor