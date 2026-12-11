import nibabel as nib
import os
from torch.utils.data import Dataset
import numpy as np
import matplotlib.pyplot as plt
from skimage.transform import resize 
from PIL import Image
import random


AX_SCETION = "[:, :, slice_i]"
COR_SCETION = "[:, slice_i, :]"
SAG_SCETION = "[slice_i, :, :]"
AX_INDEX = 78
COR_INDEX = 79
SAG_INDEX = 57

class AD_Standard_2DSlicesData(Dataset):
    """labeled Faces in the Wild dataset."""
    
    def __init__(self, root_dir, data_file, transform=None, slice = slice):
        """
        Args:
            root_dir (string): Directory of all the images.
            data_file (string): File name of the train/test split file.
            transform (callable, optional): Optional transform to be applied on a sample.
            data_augmentation (boolean): Optional data augmentation.
        """
        self.root_dir = root_dir
        self.data_file = data_file
        self.transform = transform
    
    def __len__(self):
        return sum(1 for line in open(self.data_file))
    
    def __getitem__(self, idx):
        df = open(self.data_file)
        lines = df.readlines()
        lst = lines[idx].split()
        img_name = lst[0]
        img_label = lst[1]
        image_path = os.path.join(self.root_dir, img_name)
        image = nib.load(image_path)
        samples = []
        if img_label == 'Normal':
            label = 0
        elif img_label == 'AD':
            label = 1
        elif img_label == 'MCI':
            label = 2

        AXimageList = axKeySlice(image)
        CORimageList = corKeySlice(image)
        SAGimageList = sagKeySlice(image)

        for img2DList in (AXimageList, CORimageList, SAGimageList):
            for image2D in img2DList:
                if self.transform:
                    image2D = self.transform(image2D)
                sample = {'image': image2D, 'label': label}
                samples.append(sample)
        random.shuffle(samples)
        return samples


def _take_slice(image_array, section, slice_i):
    if section == AX_SCETION:
        slice_i = int(np.clip(slice_i, 0, image_array.shape[2] - 1))
        return image_array[:, :, slice_i]
    if section == COR_SCETION:
        slice_i = int(np.clip(slice_i, 0, image_array.shape[1] - 1))
        return image_array[:, slice_i, :]
    if section == SAG_SCETION:
        slice_i = int(np.clip(slice_i, 0, image_array.shape[0] - 1))
        return image_array[slice_i, :, :]
    raise ValueError("unknown section " + section)


def getSlice(image_array, keyIndex, section, step = 1):
    slice_p = keyIndex
    slices = []
    for slice_i in range(slice_p - step, slice_p + step + 1, step):
        slices.append(_take_slice(image_array, section, slice_i))
    return [np.stack(slices, axis=2)]


def axKeySlice(image):
    image_array = np.array(image.get_fdata())
    return getSlice(image_array, AX_INDEX, AX_SCETION)


def corKeySlice(image):
    image_array = np.array(image.get_fdata())
    return getSlice(image_array, COR_INDEX, COR_SCETION)


def sagKeySlice(image):
    image_array = np.array(image.get_fdata())
    return getSlice(image_array, SAG_INDEX, SAG_SCETION)

