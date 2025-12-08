import torch
import os
import numpy as np
from encoder.video_encoder import VideoWeightEncoder
from decoder.video_loader import VideoWeightLoader

def main():
    print("--- Video Pixel Decoding (VPD) PoC ---")
    
    # 1. Setup
    # Check for GPU
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Running on device: {device}")

    # Using .avi container for FFV1 codec compatibility
    video_path = "model_weights.avi"
    # Use smaller resolution for demo speed
    width, height = 640, 480 
    
    # 2. Create Dummy Model Layers
    print("Generating dummy model layers...")
    layers = {}
    for i in range(3):
        # Create random uint8 tensors (simulating quantized weights)
        # Size: 1MB per layer approx
        layers[f"layer_{i}"] = torch.randint(0, 255, (1024, 1024), dtype=torch.uint8).to(device)
        
    # 3. Encode Layers to Video
    print(f"Encoding layers to {video_path}...")
    encoder = VideoWeightEncoder(video_path, width=width, height=height)
    
    layer_map = {} # Stores metadata and start frame
    current_frame = 0
    
    for layer_id, tensor in layers.items():
        print(f"  Encoding {layer_id}...")
        meta = encoder.encode_layer_to_frames(tensor, layer_id)
        
        # Store metadata needed for decoding
        layer_map[layer_id] = {
            "meta": meta,
            "start_frame": current_frame
        }
        current_frame += meta["num_frames"]
        
    encoder.close()
    print("Encoding complete.")
    
    # 4. Decode and Verify
    print("Verifying data integrity...")
    loader = VideoWeightLoader(video_path)
    
    all_passed = True
    
    for layer_id, original_tensor in layers.items():
        info = layer_map[layer_id]
        print(f"  Decoding {layer_id} from frame {info['start_frame']}...")
        
        decoded_tensor = loader.load_layer(info['meta'], info['start_frame'], device=device)
        
        # Verify
        if torch.equal(original_tensor, decoded_tensor):
            print(f"    ✅ {layer_id} matched perfectly.")
        else:
            print(f"    ❌ {layer_id} mismatch!")
            # Check error rate
            diff = torch.abs(original_tensor.float() - decoded_tensor.float())
            print(f"       Max diff: {diff.max()}")
            print(f"       Mean diff: {diff.mean()}")
            all_passed = False
            
    loader.close()
    
    if all_passed:
        print("\nSUCCESS: All layers recovered from video storage.")
    else:
        print("\nFAILURE: Data corruption detected (likely due to lossy compression).")
        print("Note: Standard mp4v/avc1 codecs are lossy. For perfect reconstruction,")
        print("use a lossless codec (e.g., ffv1) or raw storage.")

if __name__ == "__main__":
    main()
