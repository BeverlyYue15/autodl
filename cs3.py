from PIL import Image, ImageFilter, ImageDraw
import cv2
import numpy as np
from tomlkit import item
from torch.utils.data import Dataset
import torchvision.transforms as T
import random
import json
import os
import pickle
import matplotlib.pyplot as plt
import numpy as np

# 替换为你的文件路径
file_path = '/home/others/bxy/loongx-main/data/imagedataset/data_final.pkl'

with open(file_path, 'rb') as f:
    data = pickle.load(f)
    
    eeg_data = np.array(data["22002_0.jpg"]['EEG'] )
    print("EEG数据形状:", eeg_data.shape) 

plt.figure(figsize=(12, 6))
for i in range(eeg_data.shape[0]):
    plt.plot(eeg_data[i], label=f'Channel {i + 1}')

 # EEG projection encoder
        self.eeg_projection = torch.nn.Sequential(#时序编码器
            torch.nn.Flatten(1, 1),  # Keep the last dimension, shape becomes [1,4,variable_length]
            # Apply spatial pyramid pooling to get fixed length
            # The SPP is implemented in the forward pass
            torch.nn.Linear(4 * self.eeg_fixed_length, 2048),  # Using fixed length after SPP
            torch.nn.ReLU(),
            torch.nn.Linear(2048, 4096),  # Project to intermediate dimension
            torch.nn.Unflatten(1, (512, 8)),  # Reshape to [1,512,8]
            # torch.nn.Linear(8, 4096)  # Final projection to target dimension
        ).to(device).to(dtype)
plt.savefig("eeg_waveform.png")
print("✅ 图像已保存为 eeg_waveform.png")
# 如果数据是字典，可以进一步操作
#print(data["19982_0.jpg"].keys())
#for i in data["19982_0.jpg"].keys():
#    print(i)
#    print(type(data["19982_0.jpg"][i]))

