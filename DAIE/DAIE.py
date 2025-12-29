"""
Dual-stage Adaptive Image Enhancement (DAIE)

Author: shipeng
Paper: Enhanced Recognition of Low-Discernibility Railway Sleeper Serial Numbers 
       via Dual-Stage Adaptive Image Enhancement and Position Prior-Guided Detection

"""

import cv2
import numpy as np
import json
import os
from pathlib import Path


class DualStageAdaptiveImageEnhancement:
    """
    Dual-stage Adaptive Image Enhancement (DAIE)
    
    This class implements a two-stage enhancement process for height map images:
    Stage 1: Convert low-resolution height map to RGB using JET colormap
    Stage 2: Detect ROI using detection network (external process)
    Stage 3: Crop high-resolution regions based on scaled ROI coordinates
    Stage 4: Apply enhanced processing to cropped regions
    """
    
    def __init__(self, stage1_image_path, stage2_high_res_path, roi_coordinate_path, output_dir="output"):
        """
        Initialize DAIE processor
        
        Args:
            stage1_image_path: Path to low-resolution image (e.g., 640x670)
            stage2_high_res_path: Path to high-resolution image (e.g., 3200x3350)
            roi_coordinate_path: Path to ROI coordinate file
            output_dir: Directory to save output images
        """
        self.stage1_image_path = stage1_image_path
        self.stage2_high_res_path = stage2_high_res_path
        self.roi_coordinate_path = roi_coordinate_path
        self.output_dir = output_dir
        
        os.makedirs(output_dir, exist_ok=True)
    
    def stage1_low_res_enhancement(self):
        """
        Stage 1: Low-resolution image enhancement
        
        Process:
        1. Load the low-resolution height map (640x670, 16-bit)
        2. Convert to uint8 using np.astype
        3. Apply JET colormap to generate RGB image
        4. Save as 1-stage-RGB.png
        
        Returns:
            stage1_rgb: RGB image after JET colormap
        """
        print("=" * 60)
        print("Stage 1: Low-resolution Enhancement")
        print("=" * 60)
        
        img = cv2.imread(self.stage1_image_path, cv2.IMREAD_UNCHANGED)
        print(f"Loaded image: {self.stage1_image_path}")
        print(f"Original shape: {img.shape}, dtype: {img.dtype}")
        
        img_uint8 = img.astype(np.uint8)
        print(f"Converted to uint8, shape: {img_uint8.shape}, dtype: {img_uint8.dtype}")
        
        stage1_rgb = cv2.applyColorMap(img_uint8, cv2.COLORMAP_JET)
        print(f"Applied JET colormap, shape: {stage1_rgb.shape}")
        
        output_path = os.path.join(self.output_dir, "1-stage-RGB.png")
        cv2.imwrite(output_path, stage1_rgb)
        print(f"Saved Stage 1 output: {output_path}")
        print()
        
        return stage1_rgb
    
    def stage2_detection_network(self):
        """
        Stage 2: ROI Detection using Detection Network
        
        NOTE: This stage is performed by an external detection network (e.g., RSSN detector).
        The detection network takes 1-stage-RGB.png as input and outputs ROI coordinates
        to the coordinate file (e.g., 2.1-stage-roi-coordinate.txt).
        
        This function is a placeholder to document the workflow.
        In practice, you would run your detection model separately:
        
        Example:
            detection_model.predict("output/1-stage-RGB.png") 
            -> saves to "2.1-stage-roi-coordinate.txt"
        
        The coordinate file format should be JSON with bounding box coordinates:
        {
            "transcription": "label",
            "points": [[x1, y1], [x2, y2], [x3, y3], [x4, y4]],
            "difficult": false
        }
        """
        print("=" * 60)
        print("Stage 2: ROI Detection (External Process)")
        print("=" * 60)
        print("NOTE: This stage requires running a detection network externally.")
        print("Input: output/1-stage-RGB.png")
        print(f"Output: {self.roi_coordinate_path}")
        print("The detection network identifies RSSN regions and saves coordinates.")
        print()
    
    def stage3_high_res_crop(self, scale_factor=5):
        """
        Stage 3: High-resolution ROI cropping
        
        Process:
        1. Read ROI coordinates from coordinate file
        2. Scale coordinates by scale_factor (default 5x)
        3. Crop corresponding regions from high-resolution image
        4. Save cropped regions as 16-bit height images (preserve original format)
        
        Args:
            scale_factor: Coordinate scaling factor (default: 5)
        
        Returns:
            cropped_regions: List of cropped 16-bit height images
        """
        print("=" * 60)
        print("Stage 3: High-resolution ROI Cropping")
        print("=" * 60)
        
        with open(self.roi_coordinate_path, 'r', encoding='utf-8') as f:
            content = f.read().strip()
        
        parts = content.split('\t')
        if len(parts) >= 2:
            roi_data = json.loads(parts[1])
        else:
            roi_data = json.loads(content)
        
        print(f"Loaded ROI coordinates from: {self.roi_coordinate_path}")
        
        high_res_img = cv2.imread(self.stage2_high_res_path, cv2.IMREAD_UNCHANGED)
        print(f"Loaded high-resolution image: {self.stage2_high_res_path}")
        print(f"High-res shape: {high_res_img.shape}, dtype: {high_res_img.dtype}")
        
        cropped_regions = []
        
        if isinstance(roi_data, list):
            roi_list = roi_data
        else:
            roi_list = [roi_data]
        
        for idx, roi in enumerate(roi_list):
            points = np.array(roi['points'])
            
            scaled_points = points * scale_factor
            print(f"\nROI {idx + 1}:")
            print(f"  Original coordinates: {points.tolist()}")
            print(f"  Scaled coordinates (×{scale_factor}): {scaled_points.tolist()}")
            
            x_min = int(np.min(scaled_points[:, 0]))
            y_min = int(np.min(scaled_points[:, 1]))
            x_max = int(np.max(scaled_points[:, 0]))
            y_max = int(np.max(scaled_points[:, 1]))
            
            x_min = max(0, x_min)
            y_min = max(0, y_min)
            x_max = min(high_res_img.shape[1], x_max)
            y_max = min(high_res_img.shape[0], y_max)
            
            print(f"  Bounding box: x=[{x_min}, {x_max}], y=[{y_min}, {y_max}]")
            
            cropped = high_res_img[y_min:y_max, x_min:x_max]
            print(f"  Cropped shape: {cropped.shape}, dtype: {cropped.dtype}")
            
            output_path = os.path.join(self.output_dir, f"16-bit RSSN height image_{idx + 1}.png")
            cv2.imwrite(output_path, cropped)
            print(f"  Saved: {output_path}")
            
            cropped_regions.append(cropped)
        
        print()
        return cropped_regions
    
    def stage4_final_enhancement(self, cropped_regions):
        """
        Stage 4: Final enhancement with minmax normalization and JET colormap
        
        Process:
        1. Apply minmax normalization to 16-bit cropped images
        2. Convert to 8-bit range [0, 255]
        3. Apply JET colormap to generate final RGB images
        4. Save as 8-bit 2-stage RSSN RGB images
        
        Args:
            cropped_regions: List of 16-bit cropped height images
        
        Returns:
            enhanced_regions: List of final enhanced RGB images
        """
        print("=" * 60)
        print("Stage 4: Final Enhancement (Minmax + JET)")
        print("=" * 60)
        
        enhanced_regions = []
        
        for idx, cropped in enumerate(cropped_regions):
            print(f"\nProcessing ROI {idx + 1}:")
            print(f"  Input shape: {cropped.shape}, dtype: {cropped.dtype}")
            
            min_val = np.min(cropped)
            max_val = np.max(cropped)
            print(f"  Value range: [{min_val}, {max_val}]")
            
            if max_val > min_val:
                normalized = ((cropped - min_val) / (max_val - min_val) * 255).astype(np.uint8)
            else:
                normalized = np.zeros_like(cropped, dtype=np.uint8)
            
            print(f"  Normalized to uint8: range [0, 255]")
            
            enhanced_rgb = cv2.applyColorMap(normalized, cv2.COLORMAP_JET)
            print(f"  Applied JET colormap, shape: {enhanced_rgb.shape}")
            
            output_path = os.path.join(self.output_dir, f"8-bit 2-stage RSSN RGB image_{idx + 1}.png")
            cv2.imwrite(output_path, enhanced_rgb)
            print(f"  Saved: {output_path}")
            
            enhanced_regions.append(enhanced_rgb)
        
        print()
        return enhanced_regions
    
    def stage5_histogram_equalization(self, enhanced_regions):
        """
        Stage 5 (Optional): Histogram Equalization on RGB images
        
        Process:
        1. Convert RGB to YUV color space
        2. Apply histogram equalization on Y channel
        3. Convert back to RGB
        4. Save as HE-enhanced images
        
        Args:
            enhanced_regions: List of 8-bit RGB images from Stage 4
        
        Returns:
            he_enhanced_regions: List of HE-enhanced RGB images
        """
        print("=" * 60)
        print("Stage 5 (Optional): Histogram Equalization")
        print("=" * 60)
        
        he_enhanced_regions = []
        
        for idx, rgb_img in enumerate(enhanced_regions):
            print(f"\nProcessing ROI {idx + 1}:")
            print(f"  Input shape: {rgb_img.shape}, dtype: {rgb_img.dtype}")
            
            yuv_img = cv2.cvtColor(rgb_img, cv2.COLOR_BGR2YUV)
            
            yuv_img[:, :, 0] = cv2.equalizeHist(yuv_img[:, :, 0])
            
            he_rgb = cv2.cvtColor(yuv_img, cv2.COLOR_YUV2BGR)
            print(f"  Applied Histogram Equalization on Y channel")
            print(f"  Output shape: {he_rgb.shape}")
            
            output_path = os.path.join(self.output_dir, f"8-bit 2-stage RSSN RGB image_{idx + 1}_HE.png")
            cv2.imwrite(output_path, he_rgb)
            print(f"  Saved: {output_path}")
            
            he_enhanced_regions.append(he_rgb)
        
        print()
        return he_enhanced_regions
    
    def run(self, apply_he=False):
        """
        Execute the complete DAIE pipeline
        
        Args:
            apply_he: Whether to apply histogram equalization (Stage 5)
        
        Workflow:
        1. Stage 1: Convert low-res image to RGB using JET
        2. Stage 2: (External) Detect ROI using detection network
        3. Stage 3: Crop high-res regions based on scaled coordinates
        4. Stage 4: Apply final enhancement to cropped regions
        5. Stage 5 (Optional): Apply histogram equalization
        """
        print("\n" + "=" * 60)
        print("Dual-stage Adaptive Image Enhancement (DAIE)")
        print("=" * 60)
        print()
        
        stage1_rgb = self.stage1_low_res_enhancement()
        
        self.stage2_detection_network()
        
        cropped_regions = self.stage3_high_res_crop(scale_factor=5)
        
        enhanced_regions = self.stage4_final_enhancement(cropped_regions)
        
        he_enhanced_regions = None
        if apply_he:
            he_enhanced_regions = self.stage5_histogram_equalization(enhanced_regions)
        
        print("=" * 60)
        print("DAIE Processing Complete!")
        print("=" * 60)
        print(f"Output directory: {self.output_dir}")
        print(f"Total ROI processed: {len(enhanced_regions)}")
        if apply_he:
            print(f"HE enhancement applied: Yes")
        print()
        
        return {
            'stage1_rgb': stage1_rgb,
            'cropped_regions': cropped_regions,
            'enhanced_regions': enhanced_regions,
            'he_enhanced_regions': he_enhanced_regions
        }


def main():
    """
    Example usage of DAIE
    """
    stage1_image = "1.demo-1-640-670.png"
    stage2_high_res = "3.demo-1-3200-3350.png"
    roi_coordinates = "2.1-stage-roi-coordinate.txt"
    output_directory = "output"
    
    apply_he = True
    
    daie = DualStageAdaptiveImageEnhancement(
        stage1_image_path=stage1_image,
        stage2_high_res_path=stage2_high_res,
        roi_coordinate_path=roi_coordinates,
        output_dir=output_directory
    )
    
    results = daie.run(apply_he=apply_he)
    
    print("Results:")
    print(f"  Stage 1 RGB shape: {results['stage1_rgb'].shape}")
    print(f"  Number of cropped regions: {len(results['cropped_regions'])}")
    print(f"  Number of enhanced regions: {len(results['enhanced_regions'])}")
    if results['he_enhanced_regions'] is not None:
        print(f"  Number of HE enhanced regions: {len(results['he_enhanced_regions'])}")


if __name__ == "__main__":
    main()
