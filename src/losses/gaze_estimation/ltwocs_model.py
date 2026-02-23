import cv2
import numpy as np
import math
import torch
import torch.nn as nn
from torch.autograd import Variable
import torch.nn.functional as F
import torchvision
from torchvision import transforms
from typing import Union

from face_detection import RetinaFace
# from src.utils.utils import tensor_to_image, tensor_to_insight_image

def tensor_to_insight_image(image_tensor:  torch.Tensor) -> np.ndarray:
    """ Converts a tensor to a numpy image.

    Args:
        image_tensor (torch.Tensor): A 3D tensor representing an image with shape (C, H, W) and float values in [0, 1].

    Returns:
        NDArray[np.uint8]: A numpy array representing the image with shape (H, W, C) and uint8 values in [0, 255].
    """
    # image = image_tensor.permute(1,2,0).cpu().numpy()*255.0
    # image = np.clip(image, 0, 255)
    # image = image.astype(np.uint8)
    image = image_tensor.detach().cpu().permute(1, 2, 0).numpy()*255.0
    image = np.clip(image, 0, 255)
    image = image.astype(np.uint8)
    image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    return image

def tensor_to_image(image_tensor:  torch.Tensor) -> np.ndarray:
    """ Converts a tensor to a numpy image.

    Args:
        image_tensor (torch.Tensor): A 3D tensor representing an image with shape (C, H, W) and float values in [0, 1].

    Returns:
        NDArray[np.uint8]: A numpy array representing the image with shape (H, W, C) and uint8 values in [0, 255].
    """
    image = image_tensor.permute(1,2,0).cpu().numpy()*255.0
    image = np.clip(image, 0, 255)
    image = image.astype(np.uint8)
    return image

def image_to_tensor(image: np.ndarray) -> torch.Tensor:
    """ Converts a numpy image to a tensor.

    Args:
        image (NDArray[np.uint8]): A numpy array representing an image with shape (H, W, C) and uint8 values in [0, 255].

    Returns:
        torch.Tensor: A 3D tensor representing the image with shape (C, H, W) and float values in [0, 1].
    """
    image = torch.from_numpy(image).permute(2,0,1).float()/255.0
    return image
    
class L2CS(nn.Module):
    def __init__(self, block, layers, num_bins):
        self.inplanes = 64
        super(L2CS, self).__init__()
        self.conv1 = nn.Conv2d(3, 64, kernel_size=7, stride=2, padding=3,bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))

        self.fc_yaw_gaze = nn.Linear(512 * block.expansion, num_bins)
        self.fc_pitch_gaze = nn.Linear(512 * block.expansion, num_bins)

       # Vestigial layer from previous experiments
        self.fc_finetune = nn.Linear(512 * block.expansion + 3, 3)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                n = m.kernel_size[0] * m.kernel_size[1] * m.out_channels
                m.weight.data.normal_(0, math.sqrt(2. / n))
            elif isinstance(m, nn.BatchNorm2d):
                m.weight.data.fill_(1)
                m.bias.data.zero_()

    def _make_layer(self, block, planes, blocks, stride=1):
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion,
                          kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes * block.expansion
        for i in range(1, blocks):
            layers.append(block(self.inplanes, planes))

        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)

        
        # gaze
        pre_yaw_gaze =  self.fc_yaw_gaze(x)
        pre_pitch_gaze = self.fc_pitch_gaze(x)
        return pre_yaw_gaze, pre_pitch_gaze


def prep_input_numpy(img: np.ndarray, device: str):
    """Preparing a Numpy Array as input to L2CS-Net."""
    transformations = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize(448),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )
    ])

    if len(img.shape) == 4:
        imgs = []
        for im in img:
            imgs.append(transformations(im))
        img = torch.stack(imgs)
    else:
        img = transformations(img)

    img = img.to(device)

    if len(img.shape) == 3:
        img = img.unsqueeze(0)

    return img

class EyeGazeEstimator:

    def __init__(
        self, 
        config: dict, 
        weights: 'str', 
        arch: str,
        include_detector: bool = True,
        confidence_threshold: float = 0.15
        ):

        # Save input parameters
        self.weights = weights
        self.include_detector = include_detector
        self.config = config
        self.confidence_threshold = confidence_threshold

        # Create L2CS model
        bins = 90
        if arch == 'ResNet18':
            self.model = L2CS(torchvision.models.resnet.BasicBlock,[2, 2,  2, 2], bins)
        elif arch == 'ResNet34':
            self.model = L2CS(torchvision.models.resnet.BasicBlock,[3, 4,  6, 3], bins)
        elif arch == 'ResNet101':
            self.model = L2CS(torchvision.models.resnet.Bottleneck,[3, 4, 23, 3], bins)
        elif arch == 'ResNet152':
            self.model = L2CS(torchvision.models.resnet.Bottleneck,[3, 8, 36, 3], bins)
        else:
            if arch != 'ResNet50':
                print('Invalid value for architecture is passed! '
                    'The default value of ResNet50 will be used instead!')
            self.model = L2CS(torchvision.models.resnet.Bottleneck, [3, 4, 6,  3], bins) 
        # self.model = getArch(arch, 90)
        self.model.load_state_dict(torch.load(self.weights, map_location=config.device))
        self.model.to(config.device)
        self.model.eval()

        # Create RetinaFace if requested
        if self.include_detector:

            if config.device == 'cpu':
                self.detector = RetinaFace()
            else:
                gpu_id = int(config.device.split(':')[-1])
                self.detector = RetinaFace(gpu_id=gpu_id)

            self.softmax = nn.Softmax(dim=1)
            self.idx_tensor = [idx for idx in range(bins)]
            self.idx_tensor = torch.FloatTensor(self.idx_tensor).to(config.device)

    # def step(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:

    #     if isinstance(frame, np.ndarray):
    #         frame = frame
    #     elif isinstance(frame, torch.Tensor):
    #         frame = tensor_to_insight_image(frame)
    #     else:
    #         raise RuntimeError("Invalid dtype for input")
        
    #     # Creating containers
    #     face_imgs = []
    #     bboxes = []
    #     landmarks = []
    #     scores = []

    #     if self.include_detector:
    #         faces = self.detector(frame)

    #         if faces is not None: 
    #             for box, landmark, score in faces:

    #                 # Apply threshold
    #                 if score < self.confidence_threshold:
    #                     continue

    #                 # Extract safe min and max of x,y
    #                 x_min = int(box[0])
    #                 if x_min < 0:
    #                     x_min = 0
    #                 y_min = int(box[1])
    #                 if y_min < 0:
    #                     y_min = 0
    #                 x_max = int(box[2])
    #                 y_max = int(box[3])
                    
    #                 # Crop image
    #                 img = frame[y_min:y_max, x_min:x_max]
    #                 img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    #                 img = cv2.resize(img, (224, 224))
    #                 face_imgs.append(img)

    #                 # Save data
    #                 bboxes.append(box)
    #                 landmarks.append(landmark)
    #                 scores.append(score)

    #             # Predict gaze
    #             pitch, yaw = self.predict_gaze(np.stack(face_imgs))

    #         else:

    #             pitch = np.empty((0,1))
    #             yaw = np.empty((0,1))

    #     else:
    #         pitch, yaw = self.predict_gaze(frame)

    #     return pitch, yaw

    def step(self, frame: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        if isinstance(frame, np.ndarray):
            frame = frame
        elif isinstance(frame, torch.Tensor):
            frame = tensor_to_insight_image(frame)
        else:
            raise RuntimeError("Invalid dtype for input")
        
        # Creating containers
        face_imgs = []
        bboxes = []
        landmarks = []
        scores = []

        if self.include_detector:
            faces = self.detector(frame)

            if faces is not None: 
                for box, landmark, score in faces:
                    # Apply threshold
                    if score < self.confidence_threshold:
                        continue

                    # Extract safe min and max of x,y
                    x_min = int(box[0])
                    if x_min < 0:
                        x_min = 0
                    y_min = int(box[1])
                    if y_min < 0:
                        y_min = 0
                    x_max = int(box[2])
                    y_max = int(box[3])
                    
                    # Crop image
                    img = frame[y_min:y_max, x_min:x_max]
                    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                    img = cv2.resize(img, (224, 224))
                    face_imgs.append(img)

                    # Save data
                    bboxes.append(box)
                    landmarks.append(landmark)
                    scores.append(score)

                # Predict gaze - CHECK IF face_imgs IS NOT EMPTY
                if face_imgs:
                    pitch, yaw = self.predict_gaze(np.stack(face_imgs))
                else:
                    pitch = np.empty((0,1))
                    yaw = np.empty((0,1))
            else:
                pitch = np.empty((0,1))
                yaw = np.empty((0,1))
        else:
            pitch, yaw = self.predict_gaze(frame)

        return pitch, yaw

    def predict_gaze(self, frame: Union[np.ndarray, torch.Tensor]):
        
        # Prepare input
        if isinstance(frame, np.ndarray):
            img = prep_input_numpy(frame, self.config.device)
        elif isinstance(frame, torch.Tensor):
            img = frame
        else:
            raise RuntimeError("Invalid dtype for input")
    
        # Predict 
        gaze_pitch, gaze_yaw = self.model(img)
        pitch_predicted = self.softmax(gaze_pitch)
        yaw_predicted = self.softmax(gaze_yaw)
        
        # Get continuous predictions in degrees.
        pitch_predicted = torch.sum(pitch_predicted.data * self.idx_tensor, dim=1) * 4 - 180
        yaw_predicted = torch.sum(yaw_predicted.data * self.idx_tensor, dim=1) * 4 - 180
        
        pitch_predicted= pitch_predicted.cpu().detach().numpy()* np.pi/180.0
        yaw_predicted= yaw_predicted.cpu().detach().numpy()* np.pi/180.0

        return pitch_predicted, yaw_predicted