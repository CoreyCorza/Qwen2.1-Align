# Qwen2.1 Align

ComfyUI/custom_nodes  
`git clone https://github.com/CoreyCorza/Qwen2.1-Align.git`  


Eliminate Qwen2.1 (and other editing models) pixel shift/drift.    
Uses OpenCV SIFT feature matching and RANSAC to estimate transform correction.     

## Nodes

- **Qwen2.1 Align**: the original alignment node. Outputs the aligned edit and a report.
- **Qwen2.1 Align v2**: aligns the edit, then restores unchanged pixels from the original with a feathered change mask and optional shade matching. The mask input forces selected areas to keep the edit. If feature matching is unreliable, v2 returns the resized edit without compositing.

Both nodes are under `Qwen2.1/image`. v2 accepts RGB or RGBA images and outputs RGB at the original resolution. `change_threshold`, `blur`, `feather`, and `shade_match` use the same defaults as Ideogram 4.6 Snapback. ComfyUI supplies PyTorch, SciPy, and Kornia; install the packages in `requirements.txt` into ComfyUI's Python environment if needed.


<img width="1035" height="934" alt="image" src="https://github.com/user-attachments/assets/c67137cc-446c-4b53-8bf2-8beb6f12f689" />


<img width="723" height="499" alt="image" src="https://github.com/user-attachments/assets/06dc4125-75c7-4828-9552-d90692e035e7" />







