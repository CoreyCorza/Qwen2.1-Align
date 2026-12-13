# Qwen2.1 Align

ComfyUI/custom_nodes  
`git clone https://github.com/CoreyCorza/Qwen2.1-Align.git`  


Eliminates Qwen2.1 (and other editing models) pixel shift/drift.    
Uses OpenCV SIFT feature matching and RANSAC to estimate transform correction.     

## Nodes

- **Qwen2.1 Align**: the original alignment node. Outputs the aligned edit.
- **Qwen2.1 Align v2**: a hybrid of ideograms snapback node - aligns the edit SIFT/RANSAC, then restores unchanged pixels from the original with a feathered change mask and optional shade matching. The mask input forces selected areas to keep the edit (optional: if auto-compositing is failing)
 


<img width="1354" height="768" alt="image" src="https://github.com/user-attachments/assets/2527479d-e4d9-40e3-bfd4-904c635d6ae7" />







