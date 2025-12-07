from setuptools import setup, find_packages

setup(
    name="vpd_inference",
    version="0.1.0",
    packages=find_packages(),
    install_requires=[
        "numpy",
        "opencv-python",
        "torch",
    ],
    author="GitHub Copilot",
    description="Video Pixel Decoding for RAM-Partitioned LLM Inference",
)
