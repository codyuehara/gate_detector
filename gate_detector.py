#!/usr/bin/env python3
"""
AlphaPilot-style gate detector (UNet-5) core module
Separate from ROS 2 so it can be run standalone.
"""

import os
import math
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

# -------------------------
# UNet-5 architecture
# -------------------------
class ConvBlock(nn.Module):
    def __init__(self, in_ch, out_ch, kernel_size=3, leaky_slope=0.01):
        super().__init__()
        pad = kernel_size // 2
        self.conv = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, kernel_size, padding=pad),
            nn.LeakyReLU(negative_slope=leaky_slope, inplace=True),
            nn.Conv2d(out_ch, out_ch, kernel_size, padding=pad),
            nn.LeakyReLU(negative_slope=leaky_slope, inplace=True),
        )

    def forward(self, x):
        return self.conv(x)

class UNet5(nn.Module):
    def __init__(self, in_ch=3, out_corner_maps=4, out_pafs=8, filters=None, kernel_sizes=None):
        super().__init__()
        if filters is None:
            filters = [12, 18, 24, 32, 32]
        if kernel_sizes is None:
            kernel_sizes = [3, 3, 3, 5, 7]

        self.enc_blocks = nn.ModuleList()
        self.downs = nn.ModuleList()
        prev_ch = in_ch
        for f, k in zip(filters, kernel_sizes):
            self.enc_blocks.append(ConvBlock(prev_ch, f, kernel_size=k))
            prev_ch = f
            self.downs.append(nn.MaxPool2d(2))

        self.bottleneck = ConvBlock(filters[-1], filters[-1], kernel_size=kernel_sizes[-1])

        self.upconvs = nn.ModuleList()
        self.dec_blocks = nn.ModuleList()
        rev_filters = list(reversed(filters))
        for idx in range(len(rev_filters)-1):
            self.upconvs.append(nn.ConvTranspose2d(rev_filters[idx], rev_filters[idx+1], kernel_size=2, stride=2))
            self.dec_blocks.append(ConvBlock(rev_filters[idx] + rev_filters[idx+1], rev_filters[idx+1], kernel_size=kernel_sizes[-(idx+2)]))

        self.final_conv = nn.Sequential(
            nn.Conv2d(filters[0], 12, kernel_size=3, padding=1),
            nn.LeakyReLU(0.01, inplace=True)
        )

        self.head = nn.Conv2d(12, out_corner_maps + out_pafs, kernel_size=1)

    def forward(self, x):
        enc_feats = []
        cur = x
        for enc, down in zip(self.enc_blocks, self.downs):
            cur = enc(cur)
            enc_feats.append(cur)
            cur = down(cur)

        cur = self.bottleneck(cur)

        for upconv, dec, enc_feat in zip(self.upconvs, self.dec_blocks, reversed(enc_feats[:-1])):
            cur = upconv(cur)
            if cur.shape[-2:] != enc_feat.shape[-2:]:
                cur = F.interpolate(cur, size=enc_feat.shape[-2:], mode='bilinear', align_corners=False)
            cur = torch.cat([cur, enc_feat], dim=1)
            cur = dec(cur)

        last_enc = enc_feats[0]
        if cur.shape[-2:] != last_enc.shape[-2:]:
            cur = F.interpolate(cur, size=last_enc.shape[-2:], mode='bilinear', align_corners=False)
        cur = torch.cat([cur, last_enc], dim=1)

        out = self.final_conv(cur)
        out = self.head(out)
        corner_maps = torch.sigmoid(out[:, :4])
        pafs = out[:, 4:]
        return corner_maps, pafs

# -------------------------
# Postprocessing helpers
# -------------------------
def nms_heatmap(heatmap, k=3, threshold=0.2):
    hm = heatmap.copy()
    map_max = cv2.dilate(hm, np.ones((k,k), np.uint8))
    keep = (hm == map_max) & (hm >= threshold)
    ys, xs = np.where(keep)
    scores = hm[ys, xs]
    candidates = list(zip(xs.tolist(), ys.tolist(), scores.tolist()))
    candidates.sort(key=lambda x: x[2], reverse=True)
    return candidates

def paf_score_along_line(paf_x, paf_y, p0, p1, num_samples=10):
    vx = p1[0] - p0[0]
    vy = p1[1] - p0[1]
    norm = math.hypot(vx, vy)
    if norm < 1e-6:
        return 0.0
    ux, uy = vx / norm, vy / norm
    scores = []
    for t in np.linspace(0.0, 1.0, num_samples):
        x = int(round(p0[0] + t * vx))
        y = int(round(p0[1] + t * vy))
        if x < 0 or x >= paf_x.shape[1] or y < 0 or y >= paf_x.shape[0]:
            continue
        px = paf_x[y, x]
        py = paf_y[y, x]
        scores.append(px * ux + py * uy)
    return float(np.mean(scores)) if scores else 0.0

def associate_corners_robust(candidates_by_class, pafs_np, edge_pairs=[(0,1),(1,2),(2,3),(3,0)], score_thresh=0.05):
    """More robust corner association following the paper more closely"""
    
    # Step 1: Get all valid edges for each class
    edges_by_class = []
    for ei, (k, l) in enumerate(edge_pairs):
        left_candidates = candidates_by_class[k]
        right_candidates = candidates_by_class[l]
        
        if not left_candidates or not right_candidates:
            edges_by_class.append([])
            continue
            
        # Create all possible edge candidates
        edge_candidates = []
        paf_x = pafs_np[2*ei]
        paf_y = pafs_np[2*ei+1]
        
        for i, left_corner in enumerate(left_candidates):
            for j, right_corner in enumerate(right_candidates):
                score = paf_score_along_line(
                    paf_x, paf_y, 
                    (left_corner[0], left_corner[1]), 
                    (right_corner[0], right_corner[1]), 
                    num_samples=15
                )
                if score >= score_thresh:
                    edge_candidates.append({
                        'left': left_corner,
                        'right': right_corner, 
                        'score': score,
                        'left_idx': i,
                        'right_idx': j
                    })
        
        # Sort by score (best first)
        edge_candidates.sort(key=lambda x: x['score'], reverse=True)
        edges_by_class.append(edge_candidates)
    
    # Step 2: Assemble gates by finding valid 4-corner cycles
    gates = []
    used_corners = set()  # Track used corners to avoid conflicts
    
    # Try to build gates from highest scoring edges
    for edge_class_idx in range(len(edges_by_class)):
        for edge in edges_by_class[edge_class_idx]:
            if _is_corner_used(edge, used_corners):
                continue
                
            # Try to complete a gate starting from this edge
            gate = _try_complete_gate(edge, edge_class_idx, edges_by_class, used_corners)
            if gate:
                gates.append(gate)
                _mark_corners_used(gate, used_corners)
    
    return gates

def _is_corner_used(edge, used_corners):
    """Check if either corner of an edge is already used"""
    left_key = (edge['left'][0], edge['left'][1])
    right_key = (edge['right'][0], edge['right'][1])
    return left_key in used_corners or right_key in used_corners

def _try_complete_gate(start_edge, start_class, edges_by_class, used_corners):
    """Try to complete a gate starting from a given edge"""
    # Map edge classes to corner types
    corner_types = ['TL', 'TR', 'BR', 'BL']
    
    # Start building the gate
    gate_corners = {}
    current_corner = start_edge['right']
    gate_corners[corner_types[start_class]] = (start_edge['left'][0], start_edge['left'][1])
    gate_corners[corner_types[(start_class + 1) % 4]] = (current_corner[0], current_corner[1])
    
    # Try to find the next 2 edges to complete the gate
    for step in range(2):
        next_class = (start_class + step + 2) % 4
        found_edge = None
        
        for edge in edges_by_class[next_class]:
            if _is_corner_used(edge, used_corners):
                continue
            # Check if this edge starts from our current corner
            if abs(edge['left'][0] - current_corner[0]) < 2 and abs(edge['left'][1] - current_corner[1]) < 2:
                found_edge = edge
                break
        
        if not found_edge:
            return None
            
        current_corner = found_edge['right']
        gate_corners[corner_types[(next_class + 1) % 4]] = (current_corner[0], current_corner[1])
    
    # Check if the gate closes properly (last corner connects back to first)
    first_corner = gate_corners[corner_types[start_class]]
    if abs(current_corner[0] - first_corner[0]) < 10 and abs(current_corner[1] - first_corner[1]) < 10:
        return gate_corners
    
    return None

def _mark_corners_used(gate, used_corners):
    """Mark all corners in a gate as used"""
    for corner_pos in gate.values():
        used_corners.add(corner_pos)

# Enhanced inference function
def infer_image_enhanced(model, image_bgr: np.ndarray, device='cuda', resize_to=(592,352), corner_thresh=0.2):
    """Enhanced inference with better multi-gate detection"""
    img = cv2.resize(image_bgr, resize_to)
    img_in = img.astype(np.float32)/255.0
    img_in = np.transpose(img_in, (2,0,1))[None]
    img_t = torch.from_numpy(img_in).float().to(device)
    
    model.to(device).eval()
    with torch.no_grad():
        pred_corners, pred_pafs = model(img_t)
    
    pc = pred_corners[0].cpu().numpy()
    pp = pred_pafs[0].cpu().numpy()
    
    # Use more conservative NMS to avoid merging nearby corners
    candidates_by_class = [
        nms_heatmap(pc[ci], k=3, threshold=corner_thresh) 
        for ci in range(pc.shape[0])
    ]
    
    # Use enhanced association
    gates = associate_corners_robust(candidates_by_class, pp, score_thresh=0.1)
    
    # Scale coordinates back to original image size if needed
    scale_x = image_bgr.shape[1] / resize_to[0] 
    scale_y = image_bgr.shape[0] / resize_to[1]
    
    for gate in gates:
        for corner_type in gate:
            x, y = gate[corner_type]
            gate[corner_type] = (int(x * scale_x), int(y * scale_y))
    
    return gates, pc, pp


