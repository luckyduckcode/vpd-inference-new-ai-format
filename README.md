# Video Pixel Decoding (VPD) for RAM-Partitioned LLM Inference

## 📄 [Read the Research Paper](research_paper.md)

**Video Pixel Decoding (VPD)** is a novel memory-partitioning technique designed to run massive Large Language Models (LLMs) on hardware with limited RAM. By encoding model weights into lossless video frames and streaming them layer-by-layer during inference, VPD decouples the model size from the peak memory requirement.

### 🚀 Key Concept
Instead of loading a 24GB model entirely into RAM, VPD keeps the model on disk as a video file. It reads and decodes only the weights needed for the *current* layer, performs the computation, and then discards them.

*   **Standard Inference:** Peak RAM ≈ Model Size (e.g., 24GB)
*   **VPD Inference:** Peak RAM ≈ Layer Size (e.g., 300MB) + Buffer

### 📂 Project Structure

*   `encoder/`: **VideoWeightEncoder** - Tools to convert PyTorch tensors into video frames.
*   `decoder/`: **VideoWeightLoader** - Tools to stream and decode video frames back into tensors.
*   `demo.py`: A Proof-of-Concept script that demonstrates the full encode/decode cycle with data integrity verification.
*   `research_paper.md`: Detailed academic explanation of the methodology, theoretical analysis, and future work.

### 🛠️ Installation

1.  **Prerequisites:** Python 3.8+, `pip`, `ffmpeg` (required for FFV1 codec)
2.  **Install Dependencies:**
    ```bash
    pip install -r requirements.txt
    ```

### 🏃 Usage

Run the demonstration script to see the pipeline in action:

```bash
python demo.py
```

**Expected Output:**
1.  Generates dummy "layers" (random tensors).
2.  Encodes them into `model_weights.avi` using the **FFV1 Lossless Codec**.
3.  Decodes them back layer-by-layer.
4.  Verifies that the decoded weights match the originals bit-for-bit.

### ⚠️ Note on Codecs
This implementation uses the **FFV1** codec to ensure **lossless** compression. This is critical for model accuracy, as standard video codecs (like H.264/AVC) introduce artifacts that corrupt weight values.

---
*Concept and implementation by GitHub Copilot.*
