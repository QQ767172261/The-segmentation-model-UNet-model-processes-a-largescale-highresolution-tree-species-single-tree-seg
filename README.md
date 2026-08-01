无人机大规模高分辨率树种单木分割数据集![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/66fc139a215a4d81a51624a4f9cf43d1.png)
大量大规模高分辨率树种单木分割数据集。从14个不同树种类中分割和标注了23,000个树冠，采集使用了DJI Phantom 4 RTK无人机。提供正射tif影像，点云、arcgis详细标注单株树木矢量数据（并标明树木类型），数据集共149GB![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/9b14a98bce9f4226b8f9273d10f2ee14.png)
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/22afa607158141aa91724bf777bb37f5.png)
处理大规模高分辨率树种单木分割数据集是一个复杂的任务，涉及到图像处理、地理信息系统（GIS）和机器学习等多个领域的知识。以下是如何准备和使用这个数据集来进行树种分类和单木分割的步骤。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/f23052bd6d654b49ac2182bd40954190.png)

### 1. 数据集准备![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/f3fcf5166e2b4a32b9ad71997335c45c.png)


假设您的数据集目录结构如下：

```
tree_species_dataset/
├── images/
│   ├── train/
│   └── val/
├── point_clouds/
│   ├── train/
│   └── val/
├── vector_data/
│   ├── train/
│   └── val/
└── tree_species_data.yaml
```

- `images/`：包含正射影像。
- `point_clouds/`：包含点云数据。
- `vector_data/`：包含ArcGIS详细标注的单株树木矢量数据，并标明树木类型。
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/5d98d9d5d54b4baeb3480dc03edb814b.png)

### 2. 创建数据集配置文件

创建一个 `tree_species_data.yaml` 文件，内容如下：

```yaml
train:
  images: ../tree_species_dataset/images/train
  point_clouds: ../tree_species_dataset/point_clouds/train
  vector_data: ../tree_species_dataset/vector_data/train

val:
  images: ../tree_species_dataset/images/val
  point_clouds: ../tree_species_dataset/point_clouds/val
  vector_data: ../tree_species_dataset/vector_data/val

nc: 14  # 总共有14个树种类
names: ['species_0', 'species_1', ..., 'species_13']  # 填充所有树种名称
```

### 3. 准备数据加载器

我们需要自定义一个数据加载器来读取图像、点云和矢量数据，并进行必要的预处理。

```python
import os
import rasterio
import numpy as np
import geopandas as gpd
from torch.utils.data import Dataset
from albumentations.pytorch import ToTensorV2
import albumentations as A

class TreeSpeciesDataset(Dataset):
    def __init__(self, image_dir, point_cloud_dir, vector_data_dir, transform=None):
        self.image_dir = image_dir
        self.point_cloud_dir = point_cloud_dir
        self.vector_data_dir = vector_data_dir
        self.transform = transform
        self.images = sorted(os.listdir(image_dir))
        self.classes = sorted(os.listdir(vector_data_dir))

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        img_name = self.images[idx]
        img_path = os.path.join(self.image_dir, img_name)
        with rasterio.open(img_path) as src:
            image = src.read().transpose((1, 2, 0))  # (H, W, C)

        # 读取矢量数据
        vector_data_path = os.path.join(self.vector_data_dir, img_name.replace('.tif', '.shp'))
        vector_data = gpd.read_file(vector_data_path)
        
        # 生成掩码
        mask = np.zeros((image.shape[0], image.shape[1]), dtype=np.uint8)
        for index, row in vector_data.iterrows():
            geom = row.geometry
            if geom.geom_type == 'Polygon':
                x, y = geom.exterior.xy
                points = np.array([x, y]).T
                cv2.fillPoly(mask, [points.astype(int)], color=int(row['species_id']))

        if self.transform is not None:
            transformed = self.transform(image=image, mask=mask)
            image = transformed['image']
            mask = transformed['mask']

        return image, mask

# 数据增强
transform = A.Compose([
    A.Resize(512, 512),  # 根据需要调整尺寸
    A.Rotate(limit=35, p=1.0),
    A.HorizontalFlip(p=0.5),
    A.VerticalFlip(p=0.5),
    A.Normalize(
        mean=[0.0, 0.0, 0.0],
        std=[1.0, 1.0, 1.0],
        max_pixel_value=255.0,
    ),
    ToTensorV2(),
])

# 创建数据加载器
train_dataset = TreeSpeciesDataset(train_image_dir, train_point_cloud_dir, train_vector_data_dir, transform=transform)
val_dataset = TreeSpeciesDataset(val_image_dir, val_point_cloud_dir, val_vector_data_dir, transform=transform)

train_loader = DataLoader(train_dataset, batch_size=4, shuffle=True, num_workers=4)
val_loader = DataLoader(val_dataset, batch_size=4, shuffle=False, num_workers=4)
```

### 4. 定义模型

我们可以使用U-Net或其他语义分割模型来进行树冠分割。这里我们继续使用U-Net模型。

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

class UNet(nn.Module):
    def __init__(self, in_channels=3, out_channels=14, init_features=32):
        super(UNet, self).__init__()
        features = init_features
        self.encoder1 = self._block(in_channels, features)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.encoder2 = self._block(features, features * 2)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.encoder3 = self._block(features * 2, features * 4)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.encoder4 = self._block(features * 4, features * 8)
        self.pool4 = nn.MaxPool2d(kernel_size=2, stride=2)

        self.bottleneck = self._block(features * 8, features * 16)

        self.upconv4 = nn.ConvTranspose2d(features * 16, features * 8, kernel_size=2, stride=2)
        self.decoder4 = self._block((features * 8) * 2, features * 8)
        self.upconv3 = nn.ConvTranspose2d(features * 8, features * 4, kernel_size=2, stride=2)
        self.decoder3 = self._block((features * 4) * 2, features * 4)
        self.upconv2 = nn.ConvTranspose2d(features * 4, features * 2, kernel_size=2, stride=2)
        self.decoder2 = self._block((features * 2) * 2, features * 2)
        self.upconv1 = nn.ConvTranspose2d(features * 2, features, kernel_size=2, stride=2)
        self.decoder1 = self._block(features * 2, features)

        self.conv = nn.Conv2d(in_channels=features, out_channels=out_channels, kernel_size=1)

    def forward(self, x):
        enc1 = self.encoder1(x)
        enc2 = self.encoder2(self.pool1(enc1))
        enc3 = self.encoder3(self.pool2(enc2))
        enc4 = self.encoder4(self.pool3(enc3))

        bottleneck = self.bottleneck(self.pool4(enc4))

        dec4 = self.upconv4(bottleneck)
        dec4 = torch.cat((dec4, enc4), dim=1)
        dec4 = self.decoder4(dec4)
        dec3 = self.upconv3(dec4)
        dec3 = torch.cat((dec3, enc3), dim=1)
        dec3 = self.decoder3(dec3)
        dec2 = self.upconv2(dec3)
        dec2 = torch.cat((dec2, enc2), dim=1)
        dec2 = self.decoder2(dec2)
        dec1 = self.upconv1(dec2)
        dec1 = torch.cat((dec1, enc1), dim=1)
        dec1 = self.decoder1(dec1)
        return torch.softmax(self.conv(dec1), dim=1)

    def _block(self, in_channels, features):
        return nn.Sequential(
            nn.Conv2d(in_channels, features, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(features),
            nn.ReLU(inplace=True),
            nn.Conv2d(features, features, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(features),
            nn.ReLU(inplace=True)
        )

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
model = UNet(in_channels=3, out_channels=14).to(device)
```

### 5. 训练模型

编写训练循环来训练模型。

```python
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from datetime import datetime

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=1e-4)
scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)

writer = SummaryWriter(f"runs/{datetime.now().strftime('%Y%m%d-%H%M%S')}")

num_epochs = 50
for epoch in range(num_epochs):
    model.train()
    running_loss = 0.0
    for i, (images, masks) in enumerate(train_loader):
        images, masks = images.to(device), masks.to(device).long()
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, masks)
        loss.backward()
        optimizer.step()
        running_loss += loss.item()

        if (i + 1) % 10 == 0:
            print(f'Epoch [{epoch+1}/{num_epochs}], Step [{i+1}/{len(train_loader)}], Loss: {loss.item():.4f}')
            writer.add_scalar('Training Loss', loss.item(), epoch * len(train_loader) + i)

    # 验证阶段
    model.eval()
    with torch.no_grad():
        total_val_loss = 0
        for images, masks in val_loader:
            images, masks = images.to(device), masks.to(device).long()
            outputs = model(images)
            loss = criterion(outputs, masks)
            total_val_loss += loss.item()
        avg_val_loss = total_val_loss / len(val_loader)
        print(f'Validation Loss: {avg_val_loss:.4f}')
        writer.add_scalar('Validation Loss', avg_val_loss, epoch)

    scheduler.step()

    # 保存模型
    torch.save(model.state_dict(), f'models/tree_segmentation_epoch_{epoch+1}.pth')

writer.close()
```

### 6. 评估模型

训练完成后，您可以使用以下代码来评估模型在验证集上的性能。

```python
def evaluate_model(model, dataloader, device):
    model.eval()
    with torch.no_grad():
        correct = 0
        total = 0
        for images, masks in dataloader:
            images, masks = images.to(device), masks.to(device).long()
            outputs = model(images)
            _, predicted_masks = torch.max(outputs, dim=1)
            total += masks.numel()
            correct += (predicted_masks == masks).sum().item()
        accuracy = 100 * correct / total
        print(f'Accuracy: {accuracy:.2f}%')

evaluate_model(model, val_loader, device)
```

### 7. 可视化结果

您可以使用以下代码来可视化分割结果。

```python
import matplotlib.pyplot as plt

def visualize_predictions(model, dataloader, device, n_images=5):
    model.eval()
    with torch.no_grad():
        for i, (images, masks) in enumerate(dataloader):
            if i >= n_images:
                break
            images, masks = images.to(device), masks.to(device).long()
            outputs = model(images)
            _, predicted_masks = torch.max(outputs, dim=1)

            for j in range(images.size(0)):
                fig, axs = plt.subplots(1, 3, figsize=(15, 5))
                axs[0].imshow(images[j].permute(1, 2, 0).cpu().numpy())
                axs[0].set_title('Image')
                axs[1].imshow(masks[j].cpu().numpy(), cmap='gray')
                axs[1].set_title('Ground Truth Mask')
                axs[2].imshow(predicted_masks[j].cpu().numpy(), cmap='gray')
                axs[2].set_title('Predicted Mask')
                plt.show()

visualize_predictions(model, val_loader, device)
```

### 8. 总结

以上步骤展示了如何使用U-Net模型对大规模高分辨率树种单木分割数据集进行处理。以根据需要调整模型架构、数据增强策略和训练参数，以获得更好的性能。
