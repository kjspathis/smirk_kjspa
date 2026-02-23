import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

from src.losses.gaze_estimation.ltwocs_model import EyeGazeEstimator

class EyeGazeLoss(nn.Module):
    def __init__(
        self, 
        config: dict, 
        weights: str, 
        arch: str,
        include_detector: bool = True,
        confidence_threshold: float = 0.15
    ):
        super().__init__()
        self.config = config
        self.estimator = EyeGazeEstimator(
            config=config, 
            weights=weights, 
            arch=arch, 
            include_detector=include_detector, 
            confidence_threshold=confidence_threshold
        )
        
    def _angular_distance(self, pitch1, yaw1, pitch2, yaw2):
        """
        Compute angular distance between two gaze directions using the dot product
        of unit vectors on the sphere.
        """
        # Convert spherical coordinates to unit vectors
        x1 = torch.cos(pitch1) * torch.sin(yaw1)
        y1 = torch.sin(pitch1)
        z1 = torch.cos(pitch1) * torch.cos(yaw1)
        
        x2 = torch.cos(pitch2) * torch.sin(yaw2)
        y2 = torch.sin(pitch2)
        z2 = torch.cos(pitch2) * torch.cos(yaw2)
        
        # Dot product
        cos_angle = x1 * x2 + y1 * y2 + z1 * z2
        # Clamp to avoid numerical issues with arccos
        cos_angle = torch.clamp(cos_angle, -1.0, 1.0)
        
        # Angular distance in radians
        angular_dist = torch.acos(cos_angle)
        return angular_dist
    
    def _l1_metric(self, pitch1, yaw1, pitch2, yaw2, weighted=False):
        """L1 distance between gaze angles."""
        pitch_loss = torch.abs(pitch1 - pitch2)
        yaw_loss = torch.abs(yaw1 - yaw2)
        
        if weighted:
            # Weight yaw more as it's typically more important for gaze direction
            return pitch_loss + 1.5 * yaw_loss
        else:
            return pitch_loss + yaw_loss
    
    def _l2_metric(self, pitch1, yaw1, pitch2, yaw2):
        """L2 (Euclidean) distance between gaze angles."""
        pitch_loss = (pitch1 - pitch2) ** 2
        yaw_loss = (yaw1 - yaw2) ** 2
        return torch.sqrt(pitch_loss + yaw_loss)
    
    def _cos_metric(self, pitch1, yaw1, pitch2, yaw2):
        """
        Cosine distance between gaze direction vectors.
        Returns values in [0, 2] where 0 means identical direction.
        """
        # Convert to unit vectors
        x1 = torch.cos(pitch1) * torch.sin(yaw1)
        y1 = torch.sin(pitch1)
        z1 = torch.cos(pitch1) * torch.cos(yaw1)
        
        x2 = torch.cos(pitch2) * torch.sin(yaw2)
        y2 = torch.sin(pitch2)
        z2 = torch.cos(pitch2) * torch.cos(yaw2)
        
        # Stack into vectors
        vec1 = torch.stack([x1, y1, z1], dim=-1)
        vec2 = torch.stack([x2, y2, z2], dim=-1)
        
        # Cosine distance: 1 - cosine_similarity
        return 1.0 - F.cosine_similarity(vec1, vec2, dim=-1)
    
    def _mse_metric(self, pitch1, yaw1, pitch2, yaw2):
        """Mean squared error between gaze angles."""
        pitch_loss = (pitch1 - pitch2) ** 2
        yaw_loss = (yaw1 - yaw2) ** 2
        return (pitch_loss + yaw_loss) / 2.0
    
    def forward(
            self, 
            gen, 
            tar, 
            metric='l1', 
            use_mean=True,
            weighted=False,
            return_components=False
        ):
        """
        Compute gaze consistency loss.
        
        Args:
            gen: Generated images (batch) - tensor (B, C, H, W) in [0, 1] RGB
            tar: Target images (batch) - tensor (B, C, H, W) in [0, 1] RGB
            metric: Distance metric ('l1', 'l2', 'mse', 'cos', 'angular')
            use_mean: If True, return mean loss; if False, return per-sample losses
            weighted: If True (only for l1), weight yaw more than pitch
            return_components: If True, return (total_loss, pitch_losses, yaw_losses)
        
        Returns:
            loss: Scalar tensor if use_mean=True, else tensor of shape (valid_samples,)
        """
        batch_size = tar.shape[0]
        device = tar.device
        
        losses = []
        pitch_losses = []
        yaw_losses = []
        
        for i in range(batch_size):
            # Convert tensor to numpy for estimator
            # Note: The estimator expects images in [0, 255] range
            # tar_img = (tar[i].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            # gen_img = (gen[i].permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8)
            
            # # Convert RGB to BGR for OpenCV-based estimator
            # tar_img = cv2.cvtColor(tar_img, cv2.COLOR_RGB2BGR)
            # gen_img = cv2.cvtColor(gen_img, cv2.COLOR_RGB2BGR)
            
            # Get gaze estimates
            pitch_tar, yaw_tar = self.estimator.step(tar[i])
            pitch_gen, yaw_gen = self.estimator.step(gen[i])
            
            # Check if faces were detected in both images
            if len(pitch_tar) > 0 and len(pitch_gen) > 0:
                # Convert to tensors and move to device
                pitch_tar = torch.tensor(pitch_tar[0], device=device, dtype=torch.float32)
                yaw_tar = torch.tensor(yaw_tar[0], device=device, dtype=torch.float32)
                pitch_gen = torch.tensor(pitch_gen[0], device=device, dtype=torch.float32)
                yaw_gen = torch.tensor(yaw_gen[0], device=device, dtype=torch.float32)
                
                # Compute loss based on metric
                if metric == 'l1':
                    loss = self._l1_metric(pitch_tar, yaw_tar, pitch_gen, yaw_gen, weighted)
                    if return_components:
                        pitch_losses.append(torch.abs(pitch_tar - pitch_gen))
                        yaw_losses.append(torch.abs(yaw_tar - yaw_gen))
                        
                elif metric == 'l2':
                    loss = self._l2_metric(pitch_tar, yaw_tar, pitch_gen, yaw_gen)
                    if return_components:
                        pitch_losses.append((pitch_tar - pitch_gen) ** 2)
                        yaw_losses.append((yaw_tar - yaw_gen) ** 2)
                        
                elif metric == 'mse':
                    loss = self._mse_metric(pitch_tar, yaw_tar, pitch_gen, yaw_gen)
                    if return_components:
                        pitch_losses.append((pitch_tar - pitch_gen) ** 2)
                        yaw_losses.append((yaw_tar - yaw_gen) ** 2)
                        
                elif metric == 'cos':
                    loss = self._cos_metric(pitch_tar, yaw_tar, pitch_gen, yaw_gen)
                    
                elif metric == 'angular':
                    loss = self._angular_distance(pitch_tar, yaw_tar, pitch_gen, yaw_gen)
                    
                else:
                    raise ValueError(f"Unknown metric: {metric}. Choose from 'l1', 'l2', 'mse', 'cos', 'angular'")
                
                losses.append(loss)
        
        # Handle case where no valid samples were found
        if len(losses) == 0:
            if return_components:
                return torch.tensor(0.0, device=device), torch.tensor(0.0, device=device), torch.tensor(0.0, device=device)
            return torch.tensor(0.0, device=device)
        
        # Stack losses
        losses = torch.stack(losses)
        
        if return_components:
            pitch_losses = torch.stack(pitch_losses) if pitch_losses else torch.tensor(0.0, device=device)
            yaw_losses = torch.stack(yaw_losses) if yaw_losses else torch.tensor(0.0, device=device)
            
            if use_mean:
                return losses.mean(), pitch_losses.mean(), yaw_losses.mean()
            else:
                return losses, pitch_losses, yaw_losses
        
        if use_mean:
            return losses.mean()
        else:
            return losses

# class EyeGazeLoss(nn.Module):
#     def __init__(
#             self, 
#             config: dict, 
#             weights: 'str', 
#             arch: str,
#             include_detector: bool = True,
#             confidence_threshold: float = 0.15
#         ):
#         super().__init__()
#         self.estimator = EyeGazeEstimator(
#             config=config, 
#             weights=weights, 
#             arch=arch, 
#             include_detector=include_detector, 
#             confidence_threshold=confidence_threshold
#         )
        
#     def forward(self, gen, tar):
#         """
#         Compute gaze consistency loss.
        
#         Args:
#             tar: Input images (batch)
#             gen: Output images (batch)
#         """
#         batch_size = tar.shape[0]
#         total_loss = 0
#         valid_samples = 0
        
#         for i in range(batch_size):
#             # Get gaze
#             pitch_tar, yaw_tar = self.estimator.step(tar[i])
#             pitch_gen, yaw_gen = self.estimator.step(gen[i])
            
#             if len(pitch_tar) > 0 and len(pitch_gen) > 0:
#                 pitch_loss = torch.tensor(np.abs(pitch_tar[0] - pitch_gen[0]))
#                 yaw_loss = torch.tensor(np.abs(yaw_tar[0] - yaw_gen[0]))
#                 total_loss += pitch_loss + yaw_loss
#                 valid_samples += 1
        
#         if valid_samples > 0:
#             return total_loss / valid_samples
#         else:
#             return torch.tensor(0.0)
