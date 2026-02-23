import albumentations as A
import cv2
import numpy as np
from skimage import transform as trans
from skimage.transform import estimate_transform, warp
import torch.utils.data
# from torch.utils.data import Dataset
from typing import List, Tuple
import sys
import mediapipe as mp
import torch
import torch.nn as nn
import numpy as np
import torch.nn.functional as F


def _unique_indices_from_connections(connections):
    idx = set()
    for a, b in connections:
        idx.add(a); idx.add(b)
    return sorted(idx)

def build_region_index_sets():
    fm = mp.solutions.face_mesh
    regions = {
        # Eyebrows
        "left_eyebrow":  _unique_indices_from_connections(fm.FACEMESH_LEFT_EYEBROW),
        "right_eyebrow": _unique_indices_from_connections(fm.FACEMESH_RIGHT_EYEBROW),
        
        # Eyes (eyelids/contours)
        "left_eye":  _unique_indices_from_connections(fm.FACEMESH_LEFT_EYE),
        "right_eye": _unique_indices_from_connections(fm.FACEMESH_RIGHT_EYE),

        # Optional: iris points (if you want to include them with the eyes)
        "left_iris":  _unique_indices_from_connections(fm.FACEMESH_LEFT_IRIS),
        "right_iris": _unique_indices_from_connections(fm.FACEMESH_RIGHT_IRIS),

        # Nose bridge + tip + alae
        "nose": _unique_indices_from_connections(fm.FACEMESH_NOSE),

        # Outer + inner lips
        "mouth": _unique_indices_from_connections(fm.FACEMESH_LIPS),
    }
    return regions

def scale_landmarks(landmarks: np.ndarray, scale: float) -> np.ndarray:
    """
    Scale a set of landmarks around their centroid.

    Args:
        landmarks: (N,3) or (N,2) array of landmarks in pixel coords.
        scale: scaling factor (>1 enlarges, <1 shrinks).

    Returns:
        np.ndarray : (N,2) scaled landmarks.
    """
    xy = landmarks[:, :2]  # only x,y
    centroid = np.mean(xy, axis=0, keepdims=True)  # (1,2)
    scaled_xy = (xy - centroid) * scale + centroid
    return np.hstack([scaled_xy, landmarks[:, 2:]]) if landmarks.shape[1] == 3 else scaled_xy

# After your run_mediapipe(...) returns face_landmarks_numpy (shape [478,3]):
def split_landmarks_into_sets(face_landmarks_numpy: np.ndarray, scale: float = 1.0) -> dict:
    sets = build_region_index_sets()

    set_1_left_eye      = np.unique(np.r_[sets["left_eye"],  sets["left_iris"]])   
    set_2_right_eye     = np.unique(np.r_[sets["right_eye"], sets["right_iris"]])
    set_3_left_eybrow   = np.array(sets["left_eyebrow"])
    set_4_right_eyebrow = np.array(sets["right_eyebrow"])
    set_5_nose          = np.array(sets["nose"])
    set_6_mouth         = np.array(sets["mouth"])

    # Apply scaling
    lms_of_interest = {
        "left_eye":  scale_landmarks(face_landmarks_numpy[set_1_left_eye], scale),
        "right_eye": scale_landmarks(face_landmarks_numpy[set_2_right_eye], scale),
        "left_eyebrow":  scale_landmarks(face_landmarks_numpy[set_3_left_eybrow], scale),
        "right_eyebrow": scale_landmarks(face_landmarks_numpy[set_4_right_eyebrow], scale),
        "nose":      scale_landmarks(face_landmarks_numpy[set_5_nose], scale),
        "mouth":     scale_landmarks(face_landmarks_numpy[set_6_mouth], scale),
    }
    return lms_of_interest

def create_mask(landmarks: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    """ Create a binary mask from the convex hull of the given landmarks.

    Args:
        landmarks (np.ndarray): The landmarks (mediapipe) of the image. 
        shape (Tuple[int, int]): The shape of the output mask (height, width).

    Returns:
        np.ndarray: The binary mask where the face region is 0 and the rest is 1.
            The shape of the mask is 2D (height, width).
    """
    landmarks = landmarks.astype(np.int32)[...,:2]
    hull = cv2.convexHull(landmarks)
    mask = np.ones(shape, dtype=np.uint8)
    cv2.fillConvexPoly(mask, hull, 0)
    return mask

def create_rect_mask(landmarks: np.ndarray, shape: Tuple[int, int]) -> np.ndarray:
    """ Create a binary mask from the bounding rectangle of the given landmarks.

    Args:
        landmarks (np.ndarray): The landmarks (mediapipe) of the image. 
        shape (Tuple[int, int]): The shape of the output mask (height, width).

    Returns:
        np.ndarray: The binary mask where the bounding box region is 0 and the rest is 1.
    """
    landmarks = landmarks.astype(np.int32)[..., :2]
    
    # Calculate the straight bounding rectangle enclosing all landmarks
    x, y, w, h = cv2.boundingRect(landmarks)
    
    # Initialize the mask with 1s (background)
    mask = np.ones(shape, dtype=np.uint8)
    
    # Fill the bounding rectangle with 0s (target region)
    # thickness=-1 tells OpenCV to fill the rectangle entirely
    cv2.rectangle(mask, (x, y), (x + w, y + h), 0, thickness=-1)
    
    return mask

# def scale_mask(mask: np.ndarray, image_size: tuple, scale: float) -> np.ndarray:
#     """Dilate (scale > 1) or erode (scale < 1) a binary mask.

#     Args:
#         mask (np.ndarray): Binary mask of shape (H, W), values in {0, 1}.
#         scale (float): Hull scale factor. 1.0 = no change, >1 = expand, <1 = shrink.

#     Returns:
#         np.ndarray: Morphologically adjusted mask.
#     """
#     if scale == 1.0:
#         return mask

#     # Kernel radius is proportional to the scale deviation from 1.0
#     radius = max(1, int(abs(scale - 1.0) * image_size * 0.05))
#     kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1, 2 * radius + 1))

#     mask_u8 = (mask * 255).astype(np.uint8)
#     if scale > 1.0:
#         adjusted = cv2.dilate(mask_u8, kernel)
#     else:
#         adjusted = cv2.erode(mask_u8, kernel)

#     return (adjusted / 255.0).astype(mask.dtype)

def scale_mask(mask: np.ndarray, image_size: tuple, scale: float, scale_y: float = None) -> np.ndarray:
    """Dilate (scale > 1) or erode (scale < 1) a binary mask.
    Args:
        mask (np.ndarray): Binary mask of shape (H, W), values in {0, 1}.
        scale (float): Horizontal hull scale factor.
        scale_y (float): Vertical hull scale factor. If None, same as scale.
    Returns:
        np.ndarray: Morphologically adjusted mask.
    """
    scale_y = scale_y if scale_y is not None else scale

    if scale == 1.0 and scale_y == 1.0:
        return mask

    radius_x = max(1, int(abs(scale   - 1.0) * image_size * 0.05))
    radius_y = max(1, int(abs(scale_y - 1.0) * image_size * 0.05))

    # Asymmetric kernel: wider vertically when scale_y > scale
    kernel = cv2.getStructuringElement(
        cv2.MORPH_ELLIPSE, 
        (2 * radius_x + 1, 2 * radius_y + 1)  # (width, height)
    )

    mask_u8 = (mask * 255).astype(np.uint8)
    if scale > 1.0 or scale_y > 1.0:
        adjusted = cv2.dilate(mask_u8, kernel)
    else:
        adjusted = cv2.erode(mask_u8, kernel)

    return (adjusted / 255.0).astype(mask.dtype)

# these are the indices of the mediapipe landmarks that correspond to the 
# mediapipe landmark barycentric coordinates provided by FLAME2020
mediapipe_indices = [
    276, 282, 283, 285, 293, 295, 296, 300, 334, 336, 46, 52, 53,
    55, 63, 65, 66, 70, 105, 107, 249, 263, 362, 373, 374, 380,
    381, 382, 384, 385, 386, 387, 388, 390, 398, 466, 7, 33, 133,
    144, 145, 153, 154, 155, 157, 158, 159, 160, 161, 163, 173, 
    246, 168, 6, 197, 195, 5, 4, 129, 98, 97, 2, 326, 327, 358, 0, 
    13, 14, 17, 37, 39, 40, 61, 78, 80, 81, 82, 84, 87, 88, 91,  
    95, 146, 178, 181, 185, 191, 267, 269, 270, 291, 308, 310, 311, 
    312, 314, 317, 318, 321, 324, 375, 402, 405, 409, 415
]

#################################################################
mp_lip_indices = [61, 185, 40, 39, 37, 0, 267, 269, 270, 409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146, 
                  76, 184, 74, 73, 72, 11, 302, 303, 304, 408, 306, 307, 320, 404, 315, 16, 85, 180, 90, 77,
                  62, 183, 42, 41, 38, 12, 268, 271, 272, 407, 292, 325, 319, 403, 316, 15, 86, 179, 89, 96,
                  78, 191, 80, 81, 82, 13, 312, 311, 310, 415, 308, 324, 318, 402, 317, 14, 87, 178, 88, 95]
mp_lowerface_indices = [177, 132, 215, 58, 172, 136, 150, 149, 176, 148, 152, 377, 400, 378, 379, 365, 397, 288, 435, 361, 401,
                        147, 213, 192, 138, 135, 169, 170, 140, 171, 175, 396, 369, 395, 394, 364, 367, 433, 416, 376,
                        57, 186, 92, 165, 167, 164, 393, 391, 322, 410, 287, 273, 335, 406, 313, 18, 83, 182, 106, 43, 
                        212, 216, 206, 203, 423, 426, 436, 432, 422, 424, 418, 421, 200, 201, 194, 204, 202, 
                        214, 207, 205, 425, 427, 434, 430, 431, 262, 428, 199, 208, 32, 211, 210]     # todo: need further check indices
chain_indices = [93, 137, 123, 50, 205, 206, 165, 167, 164, 393, 391, 426, 425, 280, 352, 366, 323] 
teeth_indices = [62, 183, 42, 41, 38, 12, 268, 271, 272, 407, 292, 325, 319, 403, 316, 15, 86, 179, 89, 96]
nose_indices  = [142, 129, 98, 97, 2, 326, 327, 358, 371, 355, 437, 399, 419, 197, 196, 174, 217, 126,
                  102, 64, 240, 99, 60, 75, 59, 235, 166, 219, 48, 49, 209,
                  331, 294, 460, 328, 290, 305, 289, 392, 439, 278, 279, 360,
                  198, 131, 115, 218, 79, 20, 242, 141, 94, 370, 462, 250, 309, 438, 344, 360, 420,
                  236, 3, 195, 248, 456, 363, 440, 457, 459, 458, 461, 354, 19, 125, 241, 238, 239, 237, 220, 134,
                  51, 5, 281, 275, 274, 354, 19, 125, 44, 45, 1, 4]
kp_lowerface_indices = [x for x in range(3, 14)] + [52, 50, 3]
kp_mouth_indices = [x for x in range(48, 61)]
kp_eyes_indicis = [x for x in range(36, 48)]

def get_mass_center(points: np.ndarray, gray: np.ndarray) -> np.ndarray:
    """
    Detect pupil center using inverse intensity weighting.
    
    Args:
        points: Nx2 array of eye contour points (pixel coordinates)
        gray: HxW grayscale image (0-1 range)
    Returns:
        2D array [x, y] of pupil center
    """
    # Debug: Check inputs
    # print(f"Eye points shape: {points.shape}, range: [{points.min():.1f}, {points.max():.1f}]")
    # print(f"Gray image shape: {gray.shape}, range: [{gray.min():.3f}, {gray.max():.3f}]")
    
    # Create mask for eye region
    im = np.zeros_like(gray)
    points_int = np.clip(points.astype(np.int32), 0, [gray.shape[1]-1, gray.shape[0]-1])
    
    # Check if points are valid
    if len(points_int) < 3:
        # print("WARNING: Not enough eye points, using mean")
        return np.mean(points, axis=0)
    
    cv2.fillPoly(im, [points_int], 1)
    
    # Extract only the eye pixels from the grayscale image
    eyes_image = np.multiply(gray, im)
    
    # Debug: Check eye region
    pixel_count = np.sum(im)
    mean_intensity = np.sum(eyes_image) / (pixel_count + 1e-6)
    # print(f"Eye region pixels: {pixel_count}, mean intensity: {mean_intensity:.3f}")
    
    if pixel_count < 10:
        # print("WARNING: Eye region too small, using geometric center")
        return np.mean(points, axis=0)
    
    # Calculate INVERSE intensity (darker = higher value)
    # Add small epsilon to avoid division by zero
    inverse_intensity = np.divide(
        np.ones_like(eyes_image), 
        eyes_image + 1e-6,  # Add epsilon here
        out=np.zeros_like(eyes_image), 
        where=eyes_image > 0.01  # Only consider pixels above threshold
    )
    
    # Clip extreme values
    inverse_intensity = np.clip(inverse_intensity, 0, 100)
    
    # Normalize
    max_val = np.max(inverse_intensity)
    if max_val > 0:
        inverse_intensity = inverse_intensity / max_val
    else:
        # print("WARNING: No valid intensity values, using geometric center")
        return np.mean(points, axis=0)
    
    # Debug: Check inverse intensity
    # print(f"Inverse intensity range: [{inverse_intensity.min():.3f}, {inverse_intensity.max():.3f}]")
    
    # Compute weighted center of mass
    coordinates_grid = np.indices((gray.shape[0], gray.shape[1]))
    nom = np.sum(np.multiply(coordinates_grid, np.expand_dims(inverse_intensity, axis=0)), axis=(1, 2))
    denom = np.sum(inverse_intensity)
    
    if denom > 0:
        mass_center = np.flip(nom / denom)  # flip to get [x, y]
    else:
        print("WARNING: Zero denominator, using geometric center")
        mass_center = np.mean(points, axis=0)
    
    # Debug: Check result
    # print(f"Detected pupil at: [{mass_center[0]:.1f}, {mass_center[1]:.1f}]")
    
    # Sanity check: pupil should be within eye bounding box
    eye_bbox = [points[:, 0].min(), points[:, 1].min(), points[:, 0].max(), points[:, 1].max()]
    if not (eye_bbox[0] <= mass_center[0] <= eye_bbox[2] and 
            eye_bbox[1] <= mass_center[1] <= eye_bbox[3]):
        # print(f"WARNING: Pupil outside eye region! Using geometric center")
        # print(f"  Eye bbox: {eye_bbox}")
        # print(f"  Pupil: {mass_center}")
        mass_center = np.mean(points, axis=0)
    
    return mass_center


def add_pupil_landmarks(landmarks_fan: np.ndarray, image: np.ndarray) -> np.ndarray:
    """
    Add pupil landmarks to existing 68 facial landmarks.
    
    Args:
        landmarks_fan: (68, 2) array of facial landmarks in pixel coordinates
        image: (H, W, 3) RGB image in range [0, 1]
    Returns:
        (70, 2) array with pupil landmarks at indices 68 (left) and 69 (right)
    """
    # print("\n=== Pupil Detection Debug ===")
    # print(f"Image shape: {image.shape}, range: [{image.min():.3f}, {image.max():.3f}]")
    # print(f"Landmarks shape: {landmarks_fan.shape}")
    
    # Convert to grayscale (assuming RGB input in [0, 1] range)
    if len(image.shape) == 3:
        gray = 0.2989 * image[:, :, 0] + 0.5870 * image[:, :, 1] + 0.1140 * image[:, :, 2]
    else:
        gray = image
    
    # print(f"Grayscale range: [{gray.min():.3f}, {gray.max():.3f}]")
    
    # Extract eye landmarks (FAN/dlib convention: 36-41 left, 42-47 right)
    left_eye_points = landmarks_fan[36:42, :]
    right_eye_points = landmarks_fan[42:48, :]
    
    # print(f"\nLeft eye points: {left_eye_points}")
    # print(f"Right eye points: {right_eye_points}")
    
    # Detect pupils
    try:
        # print("\n--- Left Eye ---")
        left_pupil = get_mass_center(left_eye_points, gray).astype(np.float32)
        
        # print("\n--- Right Eye ---")
        right_pupil = get_mass_center(right_eye_points, gray).astype(np.float32)
        
    except Exception as e:
        # Fallback to geometric center if detection fails
        # print(f"Pupil detection FAILED with error: {e}")
        import traceback
        traceback.print_exc()
        
        left_pupil = np.mean(left_eye_points, axis=0).astype(np.float32)
        right_pupil = np.mean(right_eye_points, axis=0).astype(np.float32)
        # print(f"Using geometric centers: L={left_pupil}, R={right_pupil}")
    
    # Create 70-landmark array
    landmarks_70 = np.zeros((70, 2), dtype=np.float32)
    landmarks_70[:68] = landmarks_fan
    landmarks_70[68] = left_pupil
    landmarks_70[69] = right_pupil
    
    # print(f"\nFinal pupils: L=[{left_pupil[0]:.1f}, {left_pupil[1]:.1f}], R=[{right_pupil[0]:.1f}, {right_pupil[1]:.1f}]")
    # print("=== End Pupil Detection ===\n")
    
    return landmarks_70

class BaseDatasetRegions(torch.utils.data.Dataset):
    def __init__(
            self, 
            data_list: List[Tuple[str, str, str, str]], 
            config: object, 
            test: bool = False,
            dataset_dict: dict = None
        ) -> None:
        """ Creates Base Dataset class from which the other dataset-classes will be created. 

        Args:
            data_list (List[Tuple[str, str, str, str]]): 
                List of data samples where each sample is a tuple containing 
                (video_path, fan_landmarks_path, mediapipe_landmarks_path, subject_id).
            config (object): Configuration object containing dataset parameters.
            test (bool, optional): Flag indicating if the dataset is for testing. Defaults to False.
        """
        self.data_list = data_list
        self.config = config
        self.image_size = config.image_size
        self.test = test
        self.dataset_dict = dataset_dict 
        self.region_mask_scale = config.train.region_mask_scale 

        if not self.test:
            self.scale = [config.train.train_scale_min, config.train.train_scale_max] 
        else:
            self.scale = config.train.test_scale
        
        # - - - - - - -  Previous Albumentations  - - - - - - - - - #
        # # data augmentation pipeline for training (albumentations)
        # self.transform = A.Compose([
        #         # color ones
        #         A.RandomBrightnessContrast(p=0.5),
        #         A.RandomGamma(p=0.5),
        #         A.ColorJitter(brightness=0.05, contrast=0.05, saturation=0.05, hue=0.05, p=0.25),
        #         A.CLAHE(p=0.255),
        #         A.RGBShift(p=0.25),
        #         A.Blur(p=0.1),
        #         A.GaussNoise(p=0.5),
        #         # affine ones
        #         A.ShiftScaleRotate(shift_limit=0.05, scale_limit=0.1, rotate_limit=10, border_mode=0, p=0.9),
        #     ], keypoint_params=A.KeypointParams(format='xy', remove_invisible=False),  additional_targets={'mediapipe_keypoints': 'keypoints'})
        # - - - - - - - - - - - - - - - - - - - - - - - - - - - - - #
        
        self.transform = A.Compose([
            # Light color augmentations
            A.RandomBrightnessContrast(p=0.2),
            A.ColorJitter(brightness=0.03, contrast=0.03, saturation=0.03, hue=0.03, p=0.1),

            # Mild noise
            A.GaussNoise(var_limit=(5.0, 15.0), p=0.1),

            # Mild affine transforms
            A.ShiftScaleRotate(
                shift_limit=0.02,
                scale_limit=0.05,
                rotate_limit=5,
                border_mode=0,
                p=0.3
            ),
        ], keypoint_params=A.KeypointParams(format='xy', remove_invisible=False),
        additional_targets={
            'mediapipe_keypoints': 'keypoints',
            'mask_regions': 'mask',   # <-- ADD THIS
        })


        # predefined arcface landmark positions for face alignment (shape: (5,2))
        self.arcface_dst = np.array(
            [
                [38.2946, 51.6963], [73.5318, 51.5014], 
                [56.0252, 71.7366], [41.5493, 92.3655], 
                [70.7299, 92.2041]
            ],
            dtype=np.float32
        )

    def estimate_norm(
            self, 
            lmk: np.ndarray, 
            image_size: int = 112, 
            mode: str = 'arcface'
        ) -> np.ndarray:
        """ Estimate normalization transformation for given landmarks.

        Args:
            lmk (np.ndarray): Input landmarks of shape (5, 2).
            image_size (int, optional): Desired output image size. Defaults to 112.
            mode (str, optional): Normalization mode. Defaults to 'arcface'.

        Returns:
            np.ndarray: Transformation matrix of shape (2, 3).
        """
        assert lmk.shape == (5, 2)
        assert image_size%112==0 or image_size%128==0
        if image_size%112==0:
            ratio = float(image_size)/112.0
            diff_x = 0
        else:
            ratio = float(image_size)/128.0
            diff_x = 8.0*ratio
        dst = self.arcface_dst * ratio
        dst[:,0] += diff_x
        tform = trans.SimilarityTransform()
        tform.estimate(lmk, dst)
        M = tform.params[0:2, :]
        return M

    @staticmethod
    def crop_face(
            frame: np.ndarray, 
            landmarks: np.ndarray, 
            scale: float = 1.0, 
            image_size: int = 224
        ) -> np.ndarray:
        """ Crop the face from the image using the landmarks and return the transformation matrix.

        Args:
            frame (np.ndarray): The input image.
            landmarks (np.ndarray): The landmarks of the face.
            scale (float, optional): The scale of the crop. Defaults to 1.0.
            image_size (int, optional): The size of the output image. Defaults to 224.

        Returns:
            np.ndarray: The transformation matrix (2, 3), to be used with cv2.warpAffine.
                The 2x3 matrix is in the form:
                    [a, b, tx]
                    [-b, a, ty]
                where (tx, ty) is the translation vector, a is the scale*cos(theta),
                b is the scale*sin(theta), and theta is the rotation angle.
        """
        left = np.min(landmarks[:, 0])
        right = np.max(landmarks[:, 0])
        top = np.min(landmarks[:, 1])
        bottom = np.max(landmarks[:, 1])

        h, w, _ = frame.shape
        old_size = (right - left + bottom - top) / 2
        center = np.array([right - (right - left) / 2.0, bottom - (bottom - top) / 2.0])

        size = int(old_size * scale)

        # crop image
        src_pts = np.array(
            [
                [center[0] - size / 2, center[1] - size / 2],                       # top-left
                [center[0] - size / 2, center[1] + size / 2],                       # bottom-left
                [center[0] + size / 2, center[1] - size / 2]                        # top-right
            ]
        )
        DST_PTS = np.array(
            [
                [0, 0],                                                             # top-left
                [0, image_size - 1],                                                # bottom-left 
                [image_size - 1, 0]                                                 # top-right
            ]
        )

        tform = estimate_transform('similarity', src_pts, DST_PTS)

        return tform
    
    # @staticmethod
    # def crop_image_to_mouth(landmarks_fan, image):
    #     mouth_keypoints = landmarks_fan[kp_mouth_indices]  # (13, 2) in pixel coords

    #     x_min = int(np.min(mouth_keypoints[:, 0]))
    #     y_min = int(np.min(mouth_keypoints[:, 1]))
    #     x_max = int(np.max(mouth_keypoints[:, 0]))
    #     y_max = int(np.max(mouth_keypoints[:, 1]))

    #     width  = x_max - x_min
    #     height = y_max - y_min
    #     x_min = max(0, x_min - int(width  * 0.5))
    #     y_min = max(0, y_min - int(height * 0.5))
    #     x_max = min(image.shape[1], x_max + int(width  * 0.5))
    #     y_max = min(image.shape[0], y_max + int(height * 0.5))

    #     crop_h = max(y_max - y_min, 1)
    #     crop_w = max(x_max - x_min, 1)

    #     mouth_img = image[y_min:y_max, x_min:x_max]

    #     # Preserve aspect ratio with letterboxing
    #     target = 224
    #     scale  = min(target / crop_w, target / crop_h)
    #     new_w  = int(crop_w * scale)
    #     new_h  = int(crop_h * scale)
    #     resized = cv2.resize(mouth_img, (new_w, new_h))

    #     canvas = np.zeros((target, target, image.shape[2]), dtype=resized.dtype)
    #     pad_x  = (target - new_w) // 2
    #     pad_y  = (target - new_h) // 2
    #     canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized

    #     # Remap mouth landmarks into the 224x224 canvas space
    #     local_kps = mouth_keypoints.copy().astype(np.float32)
    #     local_kps[:, 0] = (local_kps[:, 0] - x_min) * scale + pad_x
    #     local_kps[:, 1] = (local_kps[:, 1] - y_min) * scale + pad_y

    #     # Build mask from actual mouth contour landmarks
    #     mouth_mask = create_mask(local_kps, (target, target))
    #     mouth_mask = mouth_mask[..., None].transpose(2, 0, 1)

    #     return canvas, mouth_mask

    # @staticmethod
    # def crop_image_to_eyes(landmarks_fan, image):
    #     eyes_keypoints = landmarks_fan[kp_eyes_indicis]  # (12, 2) in pixel coords

    #     x_min = int(np.min(eyes_keypoints[:, 0]))
    #     y_min = int(np.min(eyes_keypoints[:, 1]))
    #     x_max = int(np.max(eyes_keypoints[:, 0]))
    #     y_max = int(np.max(eyes_keypoints[:, 1]))

    #     width  = x_max - x_min
    #     height = y_max - y_min
    #     x_min = max(0, x_min - int(width  * 0.2))
    #     y_min = max(0, y_min - int(height * 1.2))  # more vertical padding helps
    #     x_max = min(image.shape[1], x_max + int(width  * 0.2))
    #     y_max = min(image.shape[0], y_max + int(height * 1.2))

    #     crop_h = max(y_max - y_min, 1)
    #     crop_w = max(x_max - x_min, 1)

    #     eyes_img = image[y_min:y_max, x_min:x_max]

    #     # --- FIX 1: preserve aspect ratio with letterboxing ---
    #     target = 224
    #     scale  = min(target / crop_w, target / crop_h)
    #     new_w  = int(crop_w * scale)
    #     new_h  = int(crop_h * scale)
    #     resized = cv2.resize(eyes_img, (new_w, new_h))

    #     canvas = np.zeros((target, target, image.shape[2]), dtype=resized.dtype)
    #     pad_x  = (target - new_w) // 2
    #     pad_y  = (target - new_h) // 2
    #     canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized

    #     # --- FIX 2: remap eye landmarks into the 224x224 canvas space ---
    #     local_kps = eyes_keypoints.copy().astype(np.float32)
    #     local_kps[:, 0] = (local_kps[:, 0] - x_min) * scale + pad_x
    #     local_kps[:, 1] = (local_kps[:, 1] - y_min) * scale + pad_y

    #     # Build the mask from actual eye contour landmarks (not bounding box corners)
    #     # eyes_mask = create_mask(local_kps, (target, target))
    #     eyes_mask = create_mask(local_kps, (target, target))

    #     # --- Build a rectangle-based mask to replace the convex hull mask ---
    #     # rect_mask = np.ones((target, target), dtype=np.uint8)   # start all background (1)
    #     # eye_region = (eyes_mask == 0).astype(np.uint8)
    #     # contours, _ = cv2.findContours(eye_region, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    #     # for cnt in contours:
    #     #     x, y, w, h = cv2.boundingRect(cnt)
    #     #     rect_mask[y:y+h, x:x+w] = 0                        # fill rectangle with 0 (eye region)

    #     # # This is now your drop-in replacement for eyes_mask
    #     # eyes_mask = rect_mask[..., None].transpose(2, 0, 1)     # (1, 224, 224)
    #     # -----------------------------------------------------------------
    #     eyes_mask = eyes_mask[..., None].transpose(2, 0, 1)

    #     return canvas, eyes_mask

    @staticmethod
    def crop_image_to_mouth(landmarks_fan, image):
        mouth_keypoints = landmarks_fan[kp_mouth_indices]
        
        x_min = int(np.min(mouth_keypoints[:, 0]))
        y_min = int(np.min(mouth_keypoints[:, 1]))
        x_max = int(np.max(mouth_keypoints[:, 0]))
        y_max = int(np.max(mouth_keypoints[:, 1]))
       
        width = x_max - x_min
        height = y_max - y_min
        x_min = max(0, x_min - int(width * 0.5))
        y_min = max(0, y_min - int(height * 0.5))
        x_max = min(image.shape[1], x_max + int(width * 0.5))
        y_max = min(image.shape[0], y_max + int(height * 0.5))
        
        mouth_img = image[y_min:y_max, x_min:x_max]
        mouth_img = cv2.resize(mouth_img, (224, 224))
        
        mouth_mask = create_mask(np.array([(x_min, y_min),(x_min, y_max),(x_max, y_min),(x_max, y_max)]),(224,224))
        mouth_mask = mouth_mask[...,None]
        mouth_mask = mouth_mask.transpose(2,0,1)
    
        return mouth_img, mouth_mask

    @staticmethod
    def crop_image_to_eyes(landmarks_fan, image):       
        eyes_keypoints = landmarks_fan[kp_eyes_indicis]

        x_min = int(np.min(eyes_keypoints[:, 0]))
        y_min = int(np.min(eyes_keypoints[:, 1]))
        x_max = int(np.max(eyes_keypoints[:, 0]))
        y_max = int(np.max(eyes_keypoints[:, 1]))
    
        width = x_max - x_min
        height = y_max - y_min
        x_min = max(0, x_min - int(width * 0.2))
        y_min = max(0, y_min - int(height * 1.6))
        x_max = min(image.shape[1], x_max + int(width * 0.2))
        y_max = min(image.shape[0], y_max + int(height * 1.6))
        
        ###      previous implementation        ###
        # eyes_img = image[y_min:y_max, x_min:x_max]
        # eyes_img = cv2.resize(eyes_img, (224, 224))
        ###########################################
        ### new approach ###
        crop_h = max(y_max - y_min, 1)
        crop_w = max(x_max - x_min, 1)

        eyes_img = image[y_min:y_max, x_min:x_max]

        # --- FIX 1: preserve aspect ratio with letterboxing ---
        target = 224
        scale  = min(target / crop_w, target / crop_h)
        new_w  = int(crop_w * scale)
        new_h  = int(crop_h * scale)
        resized = cv2.resize(eyes_img, (new_w, new_h))

        canvas = np.zeros((target, target, image.shape[2]), dtype=resized.dtype)
        pad_x  = (target - new_w) // 2
        pad_y  = (target - new_h) // 2
        canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized

        # --- FIX 2: remap eye landmarks into the 224x224 canvas space ---
        # local_kps = eyes_keypoints.copy().astype(np.float32)
        # local_kps[:, 0] = (local_kps[:, 0] - x_min) * scale + pad_x
        # local_kps[:, 1] = (local_kps[:, 1] - y_min) * scale + pad_y
        ######################################################################################
        
        eyes_mask = create_mask(np.array([(x_min, y_min),(x_min, y_max),(x_max, y_min),(x_max, y_max)]),(224,224))
        eyes_mask = eyes_mask[...,None]
        eyes_mask = eyes_mask.transpose(2,0,1)
    
        return canvas, eyes_mask

    @staticmethod
    def crop_image_to_eyes_mp(
            landmarks_mediapipe: np.ndarray,     # (468,2) or (478,3) in pixel coords
            image: np.ndarray,                   # RGB float [0,1] or uint8, shape (H,W,3)
            target: int = 224,
            pad_x_frac: float = 0.25,            # horizontal padding relative to crop width
            pad_y_frac: float = 0.60,            # vertical padding relative to crop height
            mask_scale: float = 1.0              # scales the eye contours before mask creation
        ):
        """
        Returns:
            eyes_img:  (target,target,3) letterboxed crop containing both eyes
            eyes_mask: (1,target,target) mask with 0 on eyes, 1 elsewhere
        """

        # 1) Get eye landmarks from mediapipe split (includes iris by your definition)
        parts = split_landmarks_into_sets(face_landmarks_numpy=landmarks_mediapipe, scale=1.0)
        left_eye  = parts["left_eye"][..., :2].astype(np.float32)   # (Nl,2)
        right_eye = parts["right_eye"][..., :2].astype(np.float32)  # (Nr,2)

        # 2) Compute a crop box that contains BOTH eyes (unscaled landmarks for stable box)
        all_pts = np.vstack([left_eye, right_eye])
        x_min = float(np.min(all_pts[:, 0]))
        y_min = float(np.min(all_pts[:, 1]))
        x_max = float(np.max(all_pts[:, 0]))
        y_max = float(np.max(all_pts[:, 1]))

        # padding around the eyes region
        w = max(x_max - x_min, 1.0)
        h = max(y_max - y_min, 1.0)

        x_min = int(max(0, x_min - w * pad_x_frac))
        x_max = int(min(image.shape[1], x_max + w * pad_x_frac))
        y_min = int(max(0, y_min - h * pad_y_frac))
        y_max = int(min(image.shape[0], y_max + h * pad_y_frac))

        crop_w = max(x_max - x_min, 1)
        crop_h = max(y_max - y_min, 1)

        crop = image[y_min:y_max, x_min:x_max]

        # 3) Letterbox crop to target x target
        scale = min(target / crop_w, target / crop_h)
        new_w = max(int(round(crop_w * scale)), 1)
        new_h = max(int(round(crop_h * scale)), 1)

        resized = cv2.resize(crop, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        canvas = np.zeros((target, target, image.shape[2]), dtype=resized.dtype)

        pad_x = (target - new_w) // 2
        pad_y = (target - new_h) // 2
        canvas[pad_y:pad_y + new_h, pad_x:pad_x + new_w] = resized

        # 4) Remap eye landmarks into canvas coords
        def remap_pts(pts_xy: np.ndarray) -> np.ndarray:
            pts = pts_xy.copy().astype(np.float32)
            pts[:, 0] = (pts[:, 0] - x_min) * scale + pad_x
            pts[:, 1] = (pts[:, 1] - y_min) * scale + pad_y
            return pts

        left_local  = remap_pts(left_eye)
        right_local = remap_pts(right_eye)

        # 5) Apply mask scaling around each eye’s centroid IN CANVAS SPACE
        if mask_scale != 1.0:
            left_local  = scale_landmarks(left_local,  mask_scale)
            right_local = scale_landmarks(right_local, mask_scale)

        # 6) Create a UNION mask of both eyes (avoid single convex hull over both eyes)
        # create_mask returns 0 inside hull, 1 outside
        left_mask  = create_mask(left_local,  (target, target))
        right_mask = create_mask(right_local, (target, target))
        eyes_mask  = left_mask * right_mask   # union of "holes"

        eyes_mask = eyes_mask[..., None].transpose(2, 0, 1)  # (1,H,W)
        return canvas, eyes_mask
    
    def __len__(self):
        return len(self.data_list)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        """ Get item from dataset at the specified index.

        Args:
            index (int): The index used to draw a sample of the dataset. 

        Returns:
            dict[str, torch.Tensor]: The sample of the dataset. A dictionary containing: 

        """
        landmarks_not_checked = True
        while landmarks_not_checked:
            try:
                data_dict = self.__getitem_aux__(index)
                # check if landmarks are not None
                if data_dict is not None:
                    landmarks = data_dict['landmarks_fan']
                    if landmarks is not None and (landmarks.shape[-2] == 68):
                        landmarks_not_checked = False
                        break
                #else:
                print("Error in loading data. Trying again...")
                index = np.random.randint(0, len(self.data_list))
            except Exception as e:
                # raise e
                print('Error in loading data. Trying again...', e)
                index = np.random.randint(0, len(self.data_list))

        return data_dict

    def transform_landmarks(self, landmarks: np.ndarray, tform: np.ndarray) -> np.ndarray:
        """ Transform landmarks using the given transformation matrix.

        Args:
            landmarks (np.ndarray): The landmarks to be transformed.
            tform (SimilarityTransform): The transformation matrix.

        Returns:
            np.ndarray: The transformed landmarks.
        """
        cropped_landmarks = np.dot(tform.params, np.hstack([landmarks, np.ones([landmarks.shape[0],1])]).T).T
        cropped_landmarks = cropped_landmarks[:,:2]
        return cropped_landmarks

    def prepare_data(
            self, 
            image: np.ndarray, 
            landmarks_fan: np.ndarray, 
            landmarks_mediapipe: np.ndarray
        ) -> dict[str, torch.Tensor]:
        """ Prepare the data for training or testing.

        Args:
            image (np.ndarray): An image of shape (H, W, 3) in BGR format.
            landmarks_fan (np.ndarray): The FAN landmarks of shape (68, 2).
            landmarks_mediapipe (np.ndarray): The mediapipe landmarks of shape (468, 2).

        Returns:
            dict[str, torch.Tensor]: A dictionary containing: 
                'img': Cropped image of shape (3, image_size, image_size).
                'landmarks_fan': FAN landmarks of shape (68, 2) normalized to [-1, 1].
                'flag_landmarks_fan': Flag indicating if FAN landmarks are available.
                'landmarks_mp': Mediapipe landmarks of shape (33, 2) normalized to [-1, 1].
                'mask': Face hull mask of shape (1, image_size, image_size).
                'img_mica': MICA cropped image of shape (3, 112, 112).
        """
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        if landmarks_fan is None:
            flag_landmarks_fan = False
            landmarks_fan = np.zeros((68,2))
        else:
            flag_landmarks_fan = True
            
        # crop the image using the landmarks
        if isinstance(self.scale, list):
            # select randomly a zoom scale during training for cropping
            scale = np.random.rand() * (self.scale[1] - self.scale[0]) + self.scale[0]
        else:
            scale = self.scale

        # --- Split mediapipe landmarks into face parts and create masks --- #
        if landmarks_mediapipe is not None:
            landmarks_parts = split_landmarks_into_sets(face_landmarks_numpy=landmarks_mediapipe, scale=self.config.train.region_mask_scale)            

        tform = self.crop_face(
            frame=image, 
            landmarks=landmarks_mediapipe, 
            scale=scale, 
            image_size=self.image_size
        )
        
        # landmarks_mediapipe = landmarks_mediapipe[...,:2]
        
        # crop image
        cropped_image = warp(image, tform.inverse, output_shape=(self.image_size, self.image_size), preserve_range=True).astype(np.uint8)
        
        # transform all landmarks to the cropped image
        cropped_landmarks_fan = self.transform_landmarks(landmarks=landmarks_fan, tform=tform)
        cropped_landmarks_mediapipe = self.transform_landmarks(landmarks=landmarks_mediapipe[...,:2], tform=tform)
        cropped_landmarks_parts = {}
        for key in landmarks_parts.keys():
            cropped_landmarks_parts[key] = self.transform_landmarks(landmarks=landmarks_parts[key][...,:2], tform=tform)
        
        # find convex hull for masking the face 
        ##### previous implementation #####
        hull_mask = create_mask(cropped_landmarks_mediapipe, (self.image_size, self.image_size))
        hull_mask_parts = {}
        for key in cropped_landmarks_parts.keys():
            hull_mask_parts[key] = create_mask(cropped_landmarks_parts[key], (self.image_size, self.image_size))
        hull_mask_regions = hull_mask_parts["left_eye"] * hull_mask_parts["right_eye"] * hull_mask_parts["left_eyebrow"] * hull_mask_parts["right_eyebrow"] * hull_mask_parts["nose"] * hull_mask_parts["mouth"]
        ####################################

        # hull_mask = scale_mask(
        #     mask=create_mask(cropped_landmarks_mediapipe, (self.image_size, self.image_size)),
        #     image_size=self.image_size,
        #     scale=self.region_mask_scale
        # )
        # hull_mask_parts = {}
        # for key in cropped_landmarks_parts.keys():
        #     hull_mask_parts[key] = scale_mask(
        #         mask=create_mask(cropped_landmarks_parts[key], (self.image_size, self.image_size)),
        #         image_size=self.image_size,
        #         scale=self.region_mask_scale
        #     )
        hull_mask_regions = hull_mask_parts["left_eye"] * hull_mask_parts["right_eye"] * hull_mask_parts["left_eyebrow"] * hull_mask_parts["right_eyebrow"] * hull_mask_parts["nose"] * hull_mask_parts["mouth"]
        
        cropped_landmarks_mediapipe = cropped_landmarks_mediapipe[mediapipe_indices,:2]
        cropped_landmarks_mediapipe_full = cropped_landmarks_mediapipe.copy()

        # augment
        if not self.test:
            transformed = self.transform(
                image=cropped_image,
                mask= 1 - hull_mask,
                mask_regions= 1 - hull_mask_regions, 
                keypoints=cropped_landmarks_fan, 
                mediapipe_keypoints=cropped_landmarks_mediapipe
            )
            
            # convert back to numpy arrays with float32 type
            cropped_image = (transformed['image']/255.0).astype(np.float32)
            cropped_landmarks_fan = np.array(transformed['keypoints']).astype(np.float32)
            cropped_landmarks_mediapipe = np.array(transformed['mediapipe_keypoints']).astype(np.float32)
            hull_mask = 1 - transformed['mask']
            hull_mask_regions = 1 - transformed['mask_regions']
        else: 
            # convert back to numpy arrays with float32 type
            cropped_image = (cropped_image/255.0).astype(np.float32)
            cropped_landmarks_fan = cropped_landmarks_fan.astype(np.float32)
            cropped_landmarks_mediapipe = cropped_landmarks_mediapipe.astype(np.float32)
        
        ############################################################################################
        # ADD PUPIL DETECTION HERE (before normalization, while in pixel coordinates)
        ############################################################################################
        # if flag_landmarks_fan:
        #     # Detect pupils and create 70-landmark array
        #     cropped_landmarks_fan_with_pupils = add_pupil_landmarks(
        #         cropped_landmarks_fan, 
        #         cropped_image
        #     )
        # else:
        #     # If no landmarks, create empty 70-landmark array
        #     cropped_landmarks_fan_with_pupils = np.zeros((70, 2), dtype=np.float32)
        ############################################################################################
    
        ############################################################################################
        # TEASER: crop mouth and eyes images
        mouth_img, mouth_mask = self.crop_image_to_mouth(cropped_landmarks_fan, cropped_image)
        eyes_img, eyes_mask = self.crop_image_to_eyes(cropped_landmarks_fan, cropped_image)
        # eyes_img, eyes_mask = self.crop_image_to_eyes_mp(
        #     landmarks_mediapipe=cropped_landmarks_mediapipe_full,  # <-- full 468 pts
        #     image=cropped_image,
        #     target=self.image_size,
        #     pad_x_frac=0.25,
        #     pad_y_frac=0.60,
        #     mask_scale=self.config.train.region_mask_scale
        # )
        mouth_img = mouth_img.transpose(2,0,1)
        eyes_img = eyes_img.transpose(2,0,1)
        ############################################################################################

        # normalize landmarks to [-1, 1]
        cropped_landmarks_fan[:,:2] = cropped_landmarks_fan[:,:2]/self.image_size * 2  - 1
        cropped_landmarks_mediapipe[:,:2] = cropped_landmarks_mediapipe[:,:2]/self.image_size * 2  - 1
        masked_cropped_image = cropped_image * hull_mask[...,None]
        masked_cropped_image_regions = cropped_image * hull_mask_regions[...,None]

        ############################################################################################
        # # NORMALIZE PUPIL LANDMARKS TO [-1, 1] - ADD THIS LINE
        # cropped_landmarks_fan_with_pupils[:,:2] = cropped_landmarks_fan_with_pupils[:,:2]/self.image_size * 2 - 1
        ############################################################################################

        # transpose images from (H,W,3) to (3,H,W)
        cropped_image = cropped_image.transpose(2,0,1)
        masked_cropped_image = masked_cropped_image.transpose(2,0,1)
        masked_cropped_image_regions = masked_cropped_image_regions.transpose(2,0,1)
        hull_mask = hull_mask[...,None]
        hull_mask = hull_mask.transpose(2,0,1)
        hull_mask_regions = hull_mask_regions[...,None]
        hull_mask_regions = hull_mask_regions.transpose(2,0,1)

        # ----------- mica images ---------------- #
        landmarks_arcface_crop = landmarks_fan[[36,45,32,48,54]].copy()
        landmarks_arcface_crop[0] = (landmarks_fan[36] + landmarks_fan[39])/2
        landmarks_arcface_crop[1] = (landmarks_fan[42] + landmarks_fan[45])/2

        mica_tform = self.estimate_norm(landmarks_arcface_crop, 112)

        image = image/255.
        mica_image = cv2.warpAffine(image, mica_tform, (112, 112), borderValue=0.0)
        mica_image = mica_image.transpose(2,0,1)

        image = torch.from_numpy(cropped_image).type(dtype = torch.float32) 
        masked_image = torch.from_numpy(masked_cropped_image).type(dtype = torch.float32)
        masked_cropped_image_regions = torch.from_numpy(masked_cropped_image_regions).type(dtype = torch.float32)
        landmarks_fan = torch.from_numpy(cropped_landmarks_fan).type(dtype = torch.float32) 
        landmarks_mediapipe = torch.from_numpy(cropped_landmarks_mediapipe).type(dtype = torch.float32)
        hull_mask = torch.from_numpy(hull_mask).type(dtype = torch.float32)
        hull_mask_regions = torch.from_numpy(hull_mask_regions).type(dtype = torch.float32)
        mica_image = torch.from_numpy(mica_image).type(dtype = torch.float32) 
        
        ############################################################################################
        # # Convert pupil landmarks to tensor
        # landmarks_fan_with_pupils = torch.from_numpy(cropped_landmarks_fan_with_pupils).type(dtype = torch.float32)
        ############################################################################################
    
        ############################################################################################
        # TEASER: crop mouth and eyes images
        eyes_img = torch.from_numpy(eyes_img).type(dtype = torch.float32)
        mouth_img = torch.from_numpy(mouth_img).type(dtype = torch.float32)
        eyes_mask = torch.from_numpy(eyes_mask).type(dtype = torch.float32)
        mouth_mask = torch.from_numpy(mouth_mask).type(dtype = torch.float32)
        ############################################################################################

        data_dict = {
            'img': image,
            'landmarks_fan': landmarks_fan[...,:2],
            # 'landmarks_fan_pupils': landmarks_fan_with_pupils[...,:2], 
            'flag_landmarks_fan': flag_landmarks_fan, # if landmarks are not available
            'landmarks_mp': landmarks_mediapipe[...,:2],
            'mask': hull_mask,
            'img_mica': mica_image,
            'masked_img': masked_image,
            'mask_regions': hull_mask_regions,
            'masked_img_regions': masked_cropped_image_regions,
            'img_mouth': mouth_img,
            'mask_mouth': mouth_mask,
            'img_eyes': eyes_img,
            'mask_eyes': eyes_mask
        }

        return data_dict

#################################################################
#################################################################

# def get_mass_center(points: np.ndarray, gray: np.ndarray) -> np.ndarray:
#     """
#     Detect pupil center using inverse intensity weighting.
    
#     Args:
#         points: Nx2 array of eye contour points (pixel coordinates)
#         gray: HxW grayscale image (0-1 range)
#     Returns:
#         2D array [x, y] of pupil center
#     """
#     im = np.zeros_like(gray)
#     points_int = points.astype(np.int32)
#     cv2.fillPoly(im, [points_int], 1)
    
#     # Extract only the eye pixels from the grayscale image
#     eyes_image = np.multiply(gray, im)
    
#     # Calculate INVERSE intensity (darker = higher value)
#     inverse_intensity = np.divide(
#         np.ones_like(eyes_image), 
#         eyes_image, 
#         out=np.zeros_like(eyes_image), 
#         where=eyes_image != 0
#     )
    
#     # Normalize
#     max_val = np.max(inverse_intensity)
#     if max_val > 0:
#         inverse_intensity = inverse_intensity / max_val
    
#     # Compute weighted center of mass
#     coordinates_grid = np.indices((gray.shape[0], gray.shape[1]))
#     nom = np.sum(np.multiply(coordinates_grid, np.expand_dims(inverse_intensity, axis=0)), axis=(1, 2))
#     denom = np.sum(inverse_intensity)
    
#     if denom > 0:
#         mass_center = np.flip(nom / denom)  # flip to get [x, y]
#     else:
#         # Fallback to geometric center if detection fails
#         mass_center = np.mean(points, axis=0)
    
#     return mass_center


# def add_pupil_landmarks(landmarks_fan: np.ndarray, image: np.ndarray) -> np.ndarray:
#     """
#     Add pupil landmarks to existing 68 facial landmarks.
    
#     Args:
#         landmarks_fan: (68, 2) array of facial landmarks in pixel coordinates
#         image: (H, W, 3) RGB image in range [0, 1]
#     Returns:
#         (70, 2) array with pupil landmarks at indices 68 (left) and 69 (right)
#     """
#     # Convert to grayscale (assuming RGB input in [0, 1] range)
#     if len(image.shape) == 3:
#         gray = 0.2989 * image[:, :, 0] + 0.5870 * image[:, :, 1] + 0.1140 * image[:, :, 2]
#     else:
#         gray = image
    
#     # Extract eye landmarks (FAN/dlib convention: 36-41 left, 42-47 right)
#     left_eye_points = landmarks_fan[36:42, :]
#     right_eye_points = landmarks_fan[42:48, :]
    
#     # Detect pupils
#     try:
#         left_pupil = get_mass_center(left_eye_points, gray).astype(np.float32)
#         right_pupil = get_mass_center(right_eye_points, gray).astype(np.float32)
#     except Exception as e:
#         # Fallback to geometric center if detection fails
#         print(f"Pupil detection failed, using geometric center: {e}")
#         left_pupil = np.mean(left_eye_points, axis=0).astype(np.float32)
#         right_pupil = np.mean(right_eye_points, axis=0).astype(np.float32)
    
#     # Create 70-landmark array
#     landmarks_70 = np.zeros((70, 2), dtype=np.float32)
#     landmarks_70[:68] = landmarks_fan
#     landmarks_70[68] = left_pupil
#     landmarks_70[69] = right_pupil
    
#     return landmarks_70

# @staticmethod
    # def crop_image_to_mouth(landmarks_fan, image):
    #     mouth_keypoints = landmarks_fan[kp_mouth_indices]
        
    #     x_min = int(np.min(mouth_keypoints[:, 0]))
    #     y_min = int(np.min(mouth_keypoints[:, 1]))
    #     x_max = int(np.max(mouth_keypoints[:, 0]))
    #     y_max = int(np.max(mouth_keypoints[:, 1]))
       
    #     width = x_max - x_min
    #     height = y_max - y_min
    #     x_min = max(0, x_min - int(width * 0.5))
    #     y_min = max(0, y_min - int(height * 0.5))
    #     x_max = min(image.shape[1], x_max + int(width * 0.5))
    #     y_max = min(image.shape[0], y_max + int(height * 0.5))
        
        
    #     mouth_img = image[y_min:y_max, x_min:x_max]
    #     mouth_img = cv2.resize(mouth_img, (224, 224))
        
    #     mouth_mask = create_mask(np.array([(x_min, y_min),(x_min, y_max),(x_max, y_min),(x_max, y_max)]),(224,224))
        
        
    #     mouth_mask = mouth_mask[...,None]

    #     mouth_mask = mouth_mask.transpose(2,0,1)
    
    #     return mouth_img, mouth_mask

# @staticmethod
    # def crop_image_to_eyes(landmarks_fan, image):
    
    #     eyes_keypoints = landmarks_fan[kp_eyes_indicis]
        
    #     x_min = int(np.min(eyes_keypoints[:, 0]))
    #     y_min = int(np.min(eyes_keypoints[:, 1]))
    #     x_max = int(np.max(eyes_keypoints[:, 0]))
    #     y_max = int(np.max(eyes_keypoints[:, 1]))
    
    #     width = x_max - x_min
    #     height = y_max - y_min
    #     x_min = max(0, x_min - int(width * 0.2))
    #     y_min = max(0, y_min - int(height * 0.2))
    #     x_max = min(image.shape[1], x_max + int(width * 0.2))
    #     y_max = min(image.shape[0], y_max + int(height * 0.2))
        
    #     eyes_img = image[y_min:y_max, x_min:x_max]
        
    #     eyes_img = cv2.resize(eyes_img, (224, 224))
    #     eyes_mask = create_mask(np.array([(x_min, y_min),(x_min, y_max),(x_max, y_min),(x_max, y_max)]),(224,224))
        
    #     eyes_mask = eyes_mask[...,None]
    #     eyes_mask = eyes_mask.transpose(2,0,1)
    
    #     return eyes_img, eyes_mask