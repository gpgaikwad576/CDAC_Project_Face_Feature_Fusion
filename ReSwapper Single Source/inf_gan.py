import os
import cv2
import torch
import torch.nn.functional as F
import numpy as np
import argparse

# Import your model and helper utilities
from models.fs_networks_fix import Generator_Adain_Upsample
import iresnet
import face_align
import Image  # Assuming this is your local utility for getBlob, getLatent, and blend_swapped_image
from insightface.app import FaceAnalysis


def run_inference(source_path, target_path, output_path, model_path, arcface_path, device, resolution, no_paste_back):
    # 1. Initialize Face Analysis
    # Set ctx_id=-1 if no GPU is available to avoid CUDA errors
    ctx_id = 0 if (device.type == 'cuda' and torch.cuda.is_available()) else -1
    app = FaceAnalysis(name='buffalo_l', root='')
    app.prepare(ctx_id=ctx_id, det_size=(640, 640))

    # 2. Load ArcFace
    arcface = iresnet.iresnet50()
    arcface.load_state_dict(torch.load(arcface_path, map_location=device))
    arcface.to(device)
    arcface.eval()

    # 3. Load the Generator
    netG = Generator_Adain_Upsample()
    state_dict = torch.load(model_path, map_location=device)
    if 'netG' in state_dict:
        netG.load_state_dict(state_dict['netG'])
    else:
        netG.load_state_dict(state_dict)
    netG.to(device)
    netG.eval()

    # 4. Process Source Image
    src_img = cv2.imread(source_path)
    if src_img is None:
        raise FileNotFoundError(f"Source image not found: {source_path}")

    src_faces = app.get(src_img)
    if len(src_faces) == 0:
        print("No face detected in source image.")
        return
    src_face = sorted(src_faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))[-1]

    # Align and extract latent
    aligned_src, _ = face_align.norm_crop2(src_img, src_face.kps, 112)
    src_blob = Image.getBlob(aligned_src, (112, 112))
    src_tensor = torch.from_numpy(src_blob).to(device)

    with torch.no_grad():
        latent_id = Image.getLatent_v2(arcface, (src_tensor + 1) / 2)

    # 5. Process Target Image
    tgt_img = cv2.imread(target_path)
    if tgt_img is None:
        raise FileNotFoundError(f"Target image not found: {target_path}")

    tgt_faces = app.get(tgt_img)
    if len(tgt_faces) == 0:
        print("No face detected in target image.")
        return
    tgt_face = sorted(tgt_faces, key=lambda x: (x.bbox[2] - x.bbox[0]) * (x.bbox[3] - x.bbox[1]))[-1]

    # Align target and save Matrix M for pasting back
    aligned_tgt, M = face_align.norm_crop2(tgt_img, tgt_face.kps, resolution)
    tgt_blob = Image.getBlob(aligned_tgt, (resolution, resolution))
    tgt_tensor = torch.from_numpy(tgt_blob).to(device)

    # 6. Generate Swapped Face
    with torch.no_grad():
        img_fake = netG(tgt_tensor, latent_id)

    # 7. Post-process
    swapped_face = Image.postprocess_face(img_fake)

    # 8. Paste Back (The "Target Size" part)
    if not no_paste_back:
        # This uses Matrix M to warp the face back to original image dimensions
        swapped_face = Image.blend_swapped_image(swapped_face, tgt_img, M)

    # Save output
    output_folder = os.path.dirname(output_path)
    if output_folder:
        os.makedirs(output_folder, exist_ok=True)
    cv2.imwrite(output_path, swapped_face)
    print(f"Swapped image saved to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument('--source', type=str, required=True, help='Path to source image')
    parser.add_argument('--target', type=str, required=True, help='Path to target image')
    parser.add_argument('--output', type=str, default='output.jpg', help='Path to save result')
    parser.add_argument('--model_path', type=str, required=True, help='Path to Generator checkpoint')
    parser.add_argument('--arcface_path', type=str, default='arcface_w600k_r50.pth')
    parser.add_argument('--resolution', type=int, default=256, help='Resolution (match your model training)')
    parser.add_argument('--no-paste-back', action='store_true', help='Disable pasting back onto original image')

    args = parser.parse_args()

    # Auto-detect device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    run_inference(
        args.source,
        args.target,
        args.output,
        args.model_path,
        args.arcface_path,
        device,
        args.resolution,
        args.no_paste_back
    )