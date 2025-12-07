import cv2
import numpy as np
import torch
import math

class VideoWeightEncoder:
    def __init__(self, output_path, width=3840, height=2160, fps=30):
        self.output_path = output_path
        self.width = width
        self.height = height
        self.fps = fps
        self.writer = None
        
    def _initialize_writer(self):
        # Using 'FFV1' for lossless compression.
        # This requires FFmpeg to be installed and OpenCV to be built with FFmpeg support.
        fourcc = cv2.VideoWriter_fourcc(*'FFV1') 
        self.writer = cv2.VideoWriter(
            self.output_path, 
            fourcc, 
            self.fps, 
            (self.width, self.height), 
            isColor=True
        )

    def encode_layer_to_frames(self, layer_tensor: torch.Tensor, layer_id: str) -> dict:
        """
        Encodes a layer tensor into video frames and writes them to the video file.
        
        Args:
            layer_tensor (torch.Tensor): The weight tensor to encode.
            layer_id (str): Identifier for the layer.
            
        Returns:
            dict: Metadata containing layer_id, frame count, original shape, etc.
        """
        if self.writer is None:
            self._initialize_writer()
            
        # 1. Serialize Tensor
        # For this PoC, we treat the tensor data as raw bytes.
        # In a real 4-bit scenario, we would pack 2 weights per byte here.
        if layer_tensor.dtype != torch.uint8:
            # Warning: This is a destructive cast for demo purposes if not already quantized
            layer_tensor = layer_tensor.to(torch.uint8)
            
        flat_data = layer_tensor.cpu().numpy().flatten()
        total_bytes = flat_data.size
        
        # 2. Calculate Frame Layout
        # We use 3 channels (BGR)
        bytes_per_pixel = 3 
        pixels_per_frame = self.width * self.height
        bytes_per_frame = pixels_per_frame * bytes_per_pixel
        
        num_frames = math.ceil(total_bytes / bytes_per_frame)
        
        # 3. Pad Data to fill the last frame
        padding_size = (num_frames * bytes_per_frame) - total_bytes
        if padding_size > 0:
            padded_data = np.pad(flat_data, (0, padding_size), mode='constant', constant_values=0)
        else:
            padded_data = flat_data
            
        # 4. Reshape into Video Frames
        # Shape: (num_frames, height, width, 3)
        frames = padded_data.reshape((num_frames, self.height, self.width, 3))
        
        # 5. Write Frames
        for i in range(num_frames):
            self.writer.write(frames[i])
            
        return {
            "layer_id": layer_id,
            "num_frames": num_frames,
            "original_shape": tuple(layer_tensor.shape),
            "original_dtype": str(layer_tensor.dtype),
            "total_bytes": total_bytes
        }

    def close(self):
        if self.writer:
            self.writer.release()
