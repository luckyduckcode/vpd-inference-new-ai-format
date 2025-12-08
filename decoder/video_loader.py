import cv2
import numpy as np
import torch

class VideoWeightLoader:
    def __init__(self, video_path):
        self.video_path = video_path
        self.cap = cv2.VideoCapture(video_path)
        if not self.cap.isOpened():
            raise ValueError(f"Could not open video file: {video_path}")
            
    def pixels_to_bits(self, frame_data: np.ndarray) -> np.ndarray:
        """
        Converts raw frame pixels (H, W, 3) into a flat bit/byte stream.
        
        Args:
            frame_data (np.ndarray): The video frame data.
            
        Returns:
            np.ndarray: Flattened byte array.
        """
        # In this PoC, we map pixels directly to bytes.
        # In a real implementation, this might involve unpacking 10-bit values 
        # or handling specific channel mappings.
        return frame_data.flatten()

    def bits_to_tensor(self, bit_stream: np.ndarray, metadata: dict) -> torch.Tensor:
        """
        Converts a flat byte stream into a structured tensor, handling dequantization if needed.
        
        Args:
            bit_stream (np.ndarray): The flat byte array.
            metadata (dict): Metadata containing 'original_shape', 'total_bytes', etc.
            
        Returns:
            torch.Tensor: The reconstructed weight tensor.
        """
        total_bytes = metadata['total_bytes']
        original_shape = metadata['original_shape']
        
        # 1. Trim padding
        valid_data = bit_stream[:total_bytes]
        
        # 2. Convert to Tensor
        # Assuming uint8 storage. If 4-bit packed, we would unpack here.
        # e.g. unpack_4bit(valid_data) -> float16 tensor
        tensor = torch.from_numpy(valid_data)
        
        # 3. Reshape
        tensor = tensor.view(original_shape)
        
        return tensor

    def load_layer(self, metadata: dict, start_frame_index: int, device: str = 'cpu') -> torch.Tensor:
        """
        Orchestrates the loading of a single layer from video frames.
        """
        num_frames = metadata['num_frames']
        
        # Seek to start frame
        self.cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame_index)
        
        buffer = []
        
        for _ in range(num_frames):
            ret, frame = self.cap.read()
            if not ret:
                raise RuntimeError(f"Failed to read frame at index {start_frame_index + _}")
            buffer.append(frame)
            
        # Concatenate frames
        full_data = np.concatenate(buffer, axis=0) 
        
        # Decode
        bit_stream = self.pixels_to_bits(full_data)
        tensor = self.bits_to_tensor(bit_stream, metadata)
        
        return tensor.to(device)

    def close(self):
        self.cap.release()
