# SplatSpace — Technical Architecture & Implementation Guide

> Turn a phone walkthrough into a 3D model, floor plan, and marketing assets — automatically.

---

## Table of Contents

1. [Overview](#overview)
2. [Tech Stack Summary](#tech-stack-summary)
3. [Phase 1: Mobile Capture App](#phase-1-mobile-capture-app)
4. [Phase 2: 3D Reconstruction Pipeline](#phase-2-3d-reconstruction-pipeline)
5. [Phase 3: AI-Powered Cleanup](#phase-3-ai-powered-cleanup)
6. [Phase 4: Floor Plan Generation](#phase-4-floor-plan-generation)
7. [Phase 5: Marketing Asset Generation](#phase-5-marketing-asset-generation)
8. [Infrastructure & Deployment](#infrastructure--deployment)
9. [Implementation Roadmap](#implementation-roadmap)
10. [Key Challenges & Mitigations](#key-challenges--mitigations)

---

## Overview

SplatSpace transforms a simple phone video walkthrough into a complete visual marketing package for real estate listings. The system leverages **Gaussian Splatting** technology combined with mobile LiDAR and multi-camera systems to create photorealistic 3D reconstructions.

### Output Deliverables

| Asset | Description |
|-------|-------------|
| Photorealistic 3D Model | Interactive virtual tour with full textures |
| Empty Room 3D Model | Decluttered structural shell |
| Floor Plan | Professional architectural-style 2D plan |
| Isometric Views | Stylized room illustrations |
| Property Icon | Airbnb-style house illustration |

---

## Tech Stack Summary

### Mobile (iOS)

| Component | Technology |
|-----------|------------|
| Language | Swift 5.9+ |
| UI Framework | SwiftUI |
| 3D/AR Framework | ARKit, RealityKit |
| Depth Capture | LiDAR (iPhone Pro/iPad Pro) |
| GPU Processing | Metal, MetalPerformanceShaders |
| Camera | AVFoundation (multi-camera) |
| Local ML | Core ML, Vision |

### Backend & Processing

| Component | Technology |
|-----------|------------|
| Primary Language | Python 3.11+ |
| GPU Framework | CUDA 12.x, PyTorch 2.x |
| 3D Processing | Open3D, PyTorch3D |
| Gaussian Splatting | 3D Gaussian Splatting (3DGS) |
| Structure from Motion | COLMAP, hloc |
| API Framework | FastAPI |
| Task Queue | Celery + Redis |
| Storage | AWS S3 / CloudFlare R2 |

### AI/ML Models

| Component | Technology |
|-----------|------------|
| Semantic Segmentation | Segment Anything Model (SAM) 2 |
| Depth Estimation | Depth Anything V2 |
| Object Detection | YOLO v8 / RT-DETR |
| Inpainting | Stable Diffusion Inpainting |
| Floor Plan Generation | Custom CNN + Vector extraction |
| Illustration Generation | Stable Diffusion XL / FLUX |

### Infrastructure

| Component | Technology |
|-----------|------------|
| Cloud Provider | AWS / GCP |
| GPU Instances | NVIDIA A100/H100 (processing) |
| Container Orchestration | Kubernetes |
| CI/CD | GitHub Actions |
| Monitoring | Prometheus + Grafana |
| CDN | CloudFlare |

---

## Phase 1: Mobile Capture App

### Objective
Build an iOS app that captures video, depth data, and camera poses simultaneously during a property walkthrough.

### Step 1.1: Project Setup

```bash
# Create Xcode project with:
# - SwiftUI App lifecycle
# - Minimum iOS 17.0
# - Device capabilities: arkit, metal
```

### Step 1.2: ARKit Session Configuration

```swift
// Key ARKit configuration for depth + camera capture
import ARKit
import RealityKit

class CaptureSession: NSObject, ARSessionDelegate {
    let session = ARSession()

    func configure() {
        let config = ARWorldTrackingConfiguration()

        // Enable LiDAR depth
        if ARWorldTrackingConfiguration.supportsSceneReconstruction(.mesh) {
            config.sceneReconstruction = .mesh
        }

        // Enable frame semantics for depth
        config.frameSemantics = [.sceneDepth, .smoothedSceneDepth]

        // High-resolution capture
        if let hiResFormat = ARWorldTrackingConfiguration.supportedVideoFormats
            .filter({ $0.captureDeviceType == .builtInWideAngleCamera })
            .max(by: { $0.imageResolution.height < $1.imageResolution.height }) {
            config.videoFormat = hiResFormat
        }

        session.delegate = self
        session.run(config)
    }
}
```

### Step 1.3: Data Capture Pipeline

Capture and store the following per frame:
- RGB image (full resolution)
- Depth map (LiDAR)
- Confidence map
- Camera intrinsics
- Camera extrinsics (pose matrix)
- Timestamp

```swift
struct CapturedFrame: Codable {
    let timestamp: Double
    let imageData: Data          // HEIC compressed
    let depthData: Data          // Float32 array
    let confidenceData: Data     // UInt8 array
    let intrinsics: [[Float]]    // 3x3 matrix
    let extrinsics: [[Float]]    // 4x4 transform matrix
    let exposureDuration: Double
    let iso: Float
}
```

### Step 1.4: Stereo Vision Fallback

For devices without LiDAR, use multi-camera stereo:

```swift
// Dual camera depth estimation
class StereoDepthEstimator {
    let multiCamSession = AVCaptureMultiCamSession()

    func setupDualCamera() {
        // Wide + Ultra-wide for stereo baseline
        guard let wide = AVCaptureDevice.default(.builtInWideAngleCamera, for: .video, position: .back),
              let ultraWide = AVCaptureDevice.default(.builtInUltraWideCamera, for: .video, position: .back)
        else { return }

        // Configure synchronized capture
        // Compute disparity -> depth using calibration data
    }
}
```

### Step 1.5: Guidance UI

Build a capture guidance system:
- Coverage visualization (show scanned vs unscanned areas)
- Movement speed indicator
- Overlap percentage display
- Corner/edge detection prompts
- Audio cues for optimal capture

### Step 1.6: Local Data Packaging

```swift
// Package capture session for upload
struct CapturePackage {
    let sessionId: UUID
    let frames: [CapturedFrame]
    let deviceModel: String
    let captureSettings: CaptureSettings

    func export() -> URL {
        // Create compressed archive
        // - frames/ directory with images
        // - depth/ directory with depth maps
        // - poses.json with all camera poses
        // - metadata.json with device info
    }
}
```

---

## Phase 2: 3D Reconstruction Pipeline

### Objective
Convert captured frames into a Gaussian Splat 3D model.

### Step 2.1: Structure from Motion (SfM)

Use COLMAP for camera pose refinement and sparse point cloud generation:

```python
# pipeline/sfm.py
import pycolmap
from pathlib import Path

def run_sfm(image_dir: Path, output_dir: Path, initial_poses: dict = None):
    """
    Run Structure from Motion on captured images.
    Uses initial poses from ARKit if available for faster convergence.
    """

    # Feature extraction
    pycolmap.extract_features(
        database_path=output_dir / "database.db",
        image_path=image_dir,
        camera_mode=pycolmap.CameraMode.SINGLE,  # Same camera throughout
        sift_options=pycolmap.SiftExtractionOptions(
            max_num_features=8192,
            first_octave=-1,  # More features for indoor scenes
        )
    )

    # Feature matching
    pycolmap.match_exhaustive(
        database_path=output_dir / "database.db",
        sift_matching_options=pycolmap.SiftMatchingOptions(
            guided_matching=True
        )
    )

    # Sparse reconstruction
    pycolmap.incremental_mapping(
        database_path=output_dir / "database.db",
        image_path=image_dir,
        output_path=output_dir / "sparse",
        initial_image_pair_callback=None  # Use ARKit poses as priors
    )

    return output_dir / "sparse" / "0"
```

### Step 2.2: Gaussian Splatting Training

Implement 3D Gaussian Splatting for photorealistic reconstruction:

```python
# pipeline/gaussian_splatting.py
import torch
from gaussian_splatting import GaussianModel, train

def train_gaussians(
    colmap_path: Path,
    output_path: Path,
    iterations: int = 30000,
    depth_maps: dict = None  # LiDAR depth for supervision
):
    """
    Train 3D Gaussian Splatting model from SfM output.
    """

    # Initialize Gaussians from SfM point cloud
    gaussians = GaussianModel(sh_degree=3)
    gaussians.load_from_colmap(colmap_path)

    # Training configuration
    config = {
        "iterations": iterations,
        "position_lr": 0.00016,
        "feature_lr": 0.0025,
        "opacity_lr": 0.05,
        "scaling_lr": 0.005,
        "rotation_lr": 0.001,

        # Densification
        "densify_from_iter": 500,
        "densify_until_iter": 15000,
        "densification_interval": 100,

        # Depth supervision (if LiDAR available)
        "use_depth_loss": depth_maps is not None,
        "depth_loss_weight": 0.1,
    }

    # Train with depth supervision
    trained_model = train(
        gaussians=gaussians,
        config=config,
        depth_maps=depth_maps
    )

    # Export trained model
    trained_model.save_ply(output_path / "point_cloud.ply")
    trained_model.save_splat(output_path / "model.splat")

    return trained_model
```

### Step 2.3: Depth-Supervised Training

Leverage LiDAR depth for improved geometry:

```python
# pipeline/depth_loss.py
import torch
import torch.nn.functional as F

def depth_loss(
    rendered_depth: torch.Tensor,
    lidar_depth: torch.Tensor,
    confidence: torch.Tensor
):
    """
    Compute depth supervision loss with confidence weighting.
    """
    # Mask invalid depths
    valid_mask = (lidar_depth > 0) & (confidence > 0.5)

    # Scale-invariant depth loss
    diff = torch.log(rendered_depth[valid_mask]) - torch.log(lidar_depth[valid_mask])
    loss = torch.sqrt((diff ** 2).mean() - 0.5 * (diff.mean() ** 2))

    return loss
```

### Step 2.4: Model Optimization

Post-process the Gaussian model for web delivery:

```python
# pipeline/optimize.py
def optimize_for_web(model_path: Path, output_path: Path):
    """
    Optimize Gaussian splat for web viewer.
    - Reduce Gaussian count
    - Compress spherical harmonics
    - Generate LOD levels
    """

    model = GaussianModel.load(model_path)

    # Remove low-opacity Gaussians
    model.prune(opacity_threshold=0.005)

    # Reduce SH degree for smaller file size
    model.reduce_sh_degree(target_degree=2)

    # Quantize positions and colors
    model.quantize(position_bits=16, color_bits=8)

    # Export compressed format
    model.save_compressed(output_path / "model_web.splat")

    return output_path / "model_web.splat"
```

---

## Phase 3: AI-Powered Cleanup

### Objective
Remove furniture and clutter to produce an empty-room 3D model.

### Step 3.1: Semantic Segmentation

Use SAM 2 (Segment Anything Model 2) to identify structural vs non-structural elements:

```python
# pipeline/segmentation.py
from sam2 import SAM2ImagePredictor
import numpy as np

class StructuralSegmenter:
    STRUCTURAL_CLASSES = [
        "wall", "floor", "ceiling", "door", "window",
        "stairs", "column", "beam", "built-in"
    ]

    REMOVABLE_CLASSES = [
        "furniture", "chair", "table", "sofa", "bed",
        "cabinet", "appliance", "decoration", "plant",
        "rug", "curtain", "electronics"
    ]

    def __init__(self):
        self.sam = SAM2ImagePredictor.from_pretrained("facebook/sam2-hiera-large")
        self.classifier = load_semantic_classifier()  # Fine-tuned on interior scenes

    def segment_frame(self, image: np.ndarray) -> dict:
        """
        Segment image into structural and removable regions.
        Returns masks for each category.
        """
        # Get all segments
        masks = self.sam.generate(image)

        # Classify each segment
        structural_mask = np.zeros(image.shape[:2], dtype=bool)
        removable_mask = np.zeros(image.shape[:2], dtype=bool)

        for mask in masks:
            crop = image * mask[:,:,None]
            label = self.classifier.predict(crop)

            if label in self.STRUCTURAL_CLASSES:
                structural_mask |= mask
            elif label in self.REMOVABLE_CLASSES:
                removable_mask |= mask

        return {
            "structural": structural_mask,
            "removable": removable_mask,
            "depth_edges": self.detect_depth_discontinuities(image)
        }
```

### Step 3.2: 3D Consistent Segmentation

Propagate segmentation across all views with 3D consistency:

```python
# pipeline/consistent_segmentation.py
import torch
from pytorch3d.structures import Pointclouds

def propagate_labels_to_3d(
    gaussians: GaussianModel,
    segmentation_masks: list[dict],
    camera_poses: list[torch.Tensor]
):
    """
    Project 2D segmentation masks to 3D Gaussians.
    Uses voting across multiple views for consistency.
    """

    num_gaussians = len(gaussians.positions)
    votes_structural = torch.zeros(num_gaussians)
    votes_removable = torch.zeros(num_gaussians)
    vote_counts = torch.zeros(num_gaussians)

    for mask, pose in zip(segmentation_masks, camera_poses):
        # Project Gaussians to image plane
        projected = project_gaussians(gaussians, pose)

        for i, (u, v, visible) in enumerate(projected):
            if not visible:
                continue

            vote_counts[i] += 1
            if mask["structural"][v, u]:
                votes_structural[i] += 1
            if mask["removable"][v, u]:
                votes_removable[i] += 1

    # Assign labels based on majority vote
    is_structural = votes_structural > votes_removable
    is_removable = votes_removable > votes_structural

    return is_structural, is_removable
```

### Step 3.3: Gaussian Removal & Inpainting

Remove non-structural Gaussians and fill gaps:

```python
# pipeline/cleanup.py
from diffusers import StableDiffusionInpaintPipeline

class ModelCleaner:
    def __init__(self):
        self.inpaint = StableDiffusionInpaintPipeline.from_pretrained(
            "stabilityai/stable-diffusion-2-inpainting"
        )

    def clean_model(
        self,
        gaussians: GaussianModel,
        removable_mask: torch.Tensor
    ) -> GaussianModel:
        """
        Remove furniture Gaussians and inpaint exposed surfaces.
        """

        # Step 1: Remove non-structural Gaussians
        cleaned = gaussians.filter(~removable_mask)

        # Step 2: Identify gap regions (exposed surfaces behind furniture)
        gap_regions = self.identify_gaps(gaussians, removable_mask)

        # Step 3: Render views and inpaint gaps
        for pose in self.select_key_views(cleaned):
            rendered = cleaned.render(pose)
            gap_mask = self.project_gaps(gap_regions, pose)

            if gap_mask.any():
                # Inpaint the gap
                inpainted = self.inpaint(
                    prompt="empty room wall floor interior",
                    image=rendered,
                    mask=gap_mask
                )

                # Add new Gaussians for inpainted region
                new_gaussians = self.lift_to_3d(inpainted, gap_mask, pose)
                cleaned = cleaned.merge(new_gaussians)

        return cleaned
```

### Step 3.4: Structural Regularization

Enforce architectural priors (flat walls, level floors):

```python
# pipeline/regularization.py
import numpy as np
from scipy.spatial import ConvexHull

def regularize_structure(gaussians: GaussianModel) -> GaussianModel:
    """
    Apply architectural priors to clean up the structural model.
    """

    # Detect dominant planes (walls, floor, ceiling)
    planes = detect_planes_ransac(gaussians.positions)

    for plane in planes:
        # Snap nearby Gaussians to plane
        distances = point_to_plane_distance(gaussians.positions, plane)
        near_plane = distances < 0.05  # 5cm threshold

        # Project to plane
        gaussians.positions[near_plane] = project_to_plane(
            gaussians.positions[near_plane],
            plane
        )

        # Flatten normals
        gaussians.rotations[near_plane] = align_to_plane_normal(plane)

    # Enforce vertical walls
    wall_mask = detect_walls(planes)
    for wall in planes[wall_mask]:
        wall.normal = make_vertical(wall.normal)

    # Enforce horizontal floor/ceiling
    floor_ceiling_mask = detect_floor_ceiling(planes)
    for surface in planes[floor_ceiling_mask]:
        surface.normal = np.array([0, 1, 0])  # Up vector

    return gaussians
```

---

## Phase 4: Floor Plan Generation

### Objective
Generate professional 2D floor plans from the cleaned 3D model.

### Step 4.1: Top-Down Projection

```python
# pipeline/floorplan.py
import numpy as np
import cv2

def generate_top_down_view(
    gaussians: GaussianModel,
    resolution: float = 0.01  # 1cm per pixel
) -> np.ndarray:
    """
    Project cleaned 3D model to top-down occupancy grid.
    """

    positions = gaussians.positions

    # Find bounds
    min_x, max_x = positions[:, 0].min(), positions[:, 0].max()
    min_z, max_z = positions[:, 2].min(), positions[:, 2].max()

    # Create occupancy grid
    width = int((max_x - min_x) / resolution)
    height = int((max_z - min_z) / resolution)

    occupancy = np.zeros((height, width), dtype=np.float32)

    # Project Gaussians at wall height (1-2m above floor)
    wall_height_mask = (positions[:, 1] > 0.3) & (positions[:, 1] < 2.5)
    wall_positions = positions[wall_height_mask]

    for pos in wall_positions:
        x = int((pos[0] - min_x) / resolution)
        z = int((pos[2] - min_z) / resolution)
        if 0 <= x < width and 0 <= z < height:
            occupancy[z, x] += 1

    # Normalize
    occupancy = np.clip(occupancy / occupancy.max(), 0, 1)

    return occupancy
```

### Step 4.2: Wall Detection & Vectorization

```python
# pipeline/wall_detection.py
import cv2
import numpy as np
from shapely.geometry import LineString, Polygon

def extract_walls(occupancy: np.ndarray) -> list[LineString]:
    """
    Detect walls and convert to vector format.
    """

    # Threshold to binary
    binary = (occupancy > 0.3).astype(np.uint8) * 255

    # Morphological cleanup
    kernel = np.ones((3, 3), np.uint8)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel)

    # Edge detection
    edges = cv2.Canny(binary, 50, 150)

    # Hough line detection
    lines = cv2.HoughLinesP(
        edges,
        rho=1,
        theta=np.pi/180,
        threshold=50,
        minLineLength=30,
        maxLineGap=10
    )

    # Convert to LineString objects
    wall_lines = []
    for line in lines:
        x1, y1, x2, y2 = line[0]
        wall_lines.append(LineString([(x1, y1), (x2, y2)]))

    # Merge collinear segments
    merged_walls = merge_collinear_lines(wall_lines)

    # Snap to grid (architectural regularity)
    snapped_walls = snap_to_grid(merged_walls, grid_size=0.1)

    return snapped_walls
```

### Step 4.3: Room Detection

```python
# pipeline/room_detection.py
from shapely.geometry import Polygon
from shapely.ops import polygonize

def detect_rooms(walls: list[LineString]) -> list[Polygon]:
    """
    Identify enclosed rooms from wall segments.
    """

    # Create room polygons from wall network
    rooms = list(polygonize(walls))

    # Filter out exterior/invalid polygons
    valid_rooms = []
    for room in rooms:
        area = room.area
        if 2.0 < area < 500.0:  # Reasonable room size in m²
            valid_rooms.append(room)

    return valid_rooms
```

### Step 4.4: Floor Plan Rendering

```python
# pipeline/floorplan_render.py
import svgwrite
from dataclasses import dataclass

@dataclass
class FloorPlanStyle:
    wall_thickness: float = 0.15  # meters
    wall_color: str = "#333333"
    floor_color: str = "#FFFFFF"
    door_color: str = "#8B4513"
    window_color: str = "#87CEEB"
    dimension_color: str = "#666666"
    font_family: str = "Helvetica"

def render_floor_plan(
    walls: list[LineString],
    rooms: list[Polygon],
    doors: list[dict],
    windows: list[dict],
    scale: float = 50,  # pixels per meter
    style: FloorPlanStyle = FloorPlanStyle()
) -> str:
    """
    Render floor plan to SVG format.
    """

    # Calculate bounds
    all_coords = []
    for wall in walls:
        all_coords.extend(wall.coords)

    min_x = min(c[0] for c in all_coords)
    min_y = min(c[1] for c in all_coords)
    max_x = max(c[0] for c in all_coords)
    max_y = max(c[1] for c in all_coords)

    width = (max_x - min_x) * scale + 100
    height = (max_y - min_y) * scale + 100

    dwg = svgwrite.Drawing(size=(width, height))

    # Draw room fills
    for room in rooms:
        points = [(
            (x - min_x) * scale + 50,
            (y - min_y) * scale + 50
        ) for x, y in room.exterior.coords]

        dwg.add(dwg.polygon(
            points,
            fill=style.floor_color,
            stroke="none"
        ))

    # Draw walls
    for wall in walls:
        x1, y1 = wall.coords[0]
        x2, y2 = wall.coords[1]

        dwg.add(dwg.line(
            ((x1 - min_x) * scale + 50, (y1 - min_y) * scale + 50),
            ((x2 - min_x) * scale + 50, (y2 - min_y) * scale + 50),
            stroke=style.wall_color,
            stroke_width=style.wall_thickness * scale
        ))

    # Draw doors (with swing arc)
    for door in doors:
        draw_door(dwg, door, min_x, min_y, scale, style)

    # Draw windows
    for window in windows:
        draw_window(dwg, window, min_x, min_y, scale, style)

    # Add dimensions
    add_dimensions(dwg, walls, min_x, min_y, scale, style)

    return dwg.tostring()
```

### Step 4.5: Measurement Extraction

```python
# pipeline/measurements.py
from dataclasses import dataclass

@dataclass
class RoomMeasurements:
    name: str
    area_sqm: float
    area_sqft: float
    perimeter_m: float
    dimensions: list[tuple[str, float]]  # ("length", 5.2), ("width", 4.1)

def extract_measurements(
    rooms: list[Polygon],
    room_labels: list[str] = None
) -> list[RoomMeasurements]:
    """
    Calculate measurements for each room.
    """

    measurements = []

    for i, room in enumerate(rooms):
        area_sqm = room.area
        area_sqft = area_sqm * 10.764  # Convert to sq ft
        perimeter = room.length

        # Get bounding box dimensions
        minx, miny, maxx, maxy = room.bounds
        length = max(maxx - minx, maxy - miny)
        width = min(maxx - minx, maxy - miny)

        name = room_labels[i] if room_labels else f"Room {i+1}"

        measurements.append(RoomMeasurements(
            name=name,
            area_sqm=round(area_sqm, 2),
            area_sqft=round(area_sqft, 2),
            perimeter_m=round(perimeter, 2),
            dimensions=[("length", round(length, 2)), ("width", round(width, 2))]
        ))

    return measurements
```

---

## Phase 5: Marketing Asset Generation

### Objective
Generate stylized illustrations for marketing materials.

### Step 5.1: Isometric View Rendering

```python
# pipeline/isometric.py
import numpy as np
from dataclasses import dataclass

@dataclass
class IsometricCamera:
    """
    Standard isometric projection (30° angle).
    """
    angle: float = 30.0  # degrees
    scale: float = 1.0

    def get_projection_matrix(self) -> np.ndarray:
        angle_rad = np.radians(self.angle)

        # Isometric projection matrix
        return np.array([
            [np.cos(angle_rad), 0, -np.cos(angle_rad)],
            [np.sin(angle_rad), 1, np.sin(angle_rad)],
            [0, 0, 0]
        ])

def render_isometric_view(
    gaussians: GaussianModel,
    room_polygon: Polygon,
    camera: IsometricCamera = IsometricCamera()
) -> np.ndarray:
    """
    Render a single room in isometric view.
    """

    # Filter Gaussians to room
    room_gaussians = filter_gaussians_to_room(gaussians, room_polygon)

    # Apply isometric projection
    projected_positions = camera.get_projection_matrix() @ room_gaussians.positions.T

    # Render with custom shader for illustration style
    image = render_with_style(
        positions=projected_positions.T,
        colors=room_gaussians.colors,
        style="isometric_illustration"
    )

    return image
```

### Step 5.2: Airbnb-Style Property Icons

Use generative AI to create stylized house illustrations:

```python
# pipeline/property_icon.py
from diffusers import StableDiffusionXLPipeline
import torch

class PropertyIconGenerator:
    def __init__(self):
        self.pipe = StableDiffusionXLPipeline.from_pretrained(
            "stabilityai/stable-diffusion-xl-base-1.0",
            torch_dtype=torch.float16
        )

        # Load LoRA for Airbnb illustration style
        self.pipe.load_lora_weights("path/to/airbnb-style-lora")

    def generate_icon(
        self,
        property_type: str,  # "apartment", "house", "condo"
        features: list[str],  # ["balcony", "garden", "pool"]
        style: str = "airbnb_minimal"
    ) -> np.ndarray:
        """
        Generate stylized property icon.
        """

        # Build prompt
        feature_str = ", ".join(features)
        prompt = f"""
        Minimalist illustration of a {property_type},
        {feature_str},
        Airbnb illustration style,
        simple flat colors,
        clean lines,
        warm pastel palette,
        white background,
        icon design
        """

        negative_prompt = """
        photorealistic, 3d render, complex, cluttered,
        dark, moody, detailed texture
        """

        image = self.pipe(
            prompt=prompt,
            negative_prompt=negative_prompt,
            num_inference_steps=30,
            guidance_scale=7.5
        ).images[0]

        return np.array(image)
```

### Step 5.3: Virtual Staging (Bonus Feature)

```python
# pipeline/virtual_staging.py
from diffusers import StableDiffusionControlNetPipeline, ControlNetModel

class VirtualStager:
    """
    Add virtual furniture to empty room renders.
    """

    def __init__(self):
        controlnet = ControlNetModel.from_pretrained(
            "lllyasviel/control_v11p_sd15_seg"
        )

        self.pipe = StableDiffusionControlNetPipeline.from_pretrained(
            "runwayml/stable-diffusion-v1-5",
            controlnet=controlnet
        )

    def stage_room(
        self,
        empty_room_image: np.ndarray,
        room_type: str,  # "living_room", "bedroom", "kitchen"
        style: str = "modern_minimalist"
    ) -> np.ndarray:
        """
        Add appropriate furniture to empty room.
        """

        # Generate segmentation mask for furniture placement
        seg_mask = self.generate_furniture_layout(empty_room_image, room_type)

        prompt = f"""
        {room_type} interior design, {style} style,
        professional real estate photography,
        high-end furniture, well-lit, inviting atmosphere
        """

        staged = self.pipe(
            prompt=prompt,
            image=empty_room_image,
            control_image=seg_mask,
            num_inference_steps=30
        ).images[0]

        return np.array(staged)
```

---

## Infrastructure & Deployment

### Backend Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                         Load Balancer                            │
└─────────────────────────────────────────────────────────────────┘
                                │
                ┌───────────────┼───────────────┐
                ▼               ▼               ▼
        ┌───────────┐   ┌───────────┐   ┌───────────┐
        │  API Pod  │   │  API Pod  │   │  API Pod  │
        │ (FastAPI) │   │ (FastAPI) │   │ (FastAPI) │
        └───────────┘   └───────────┘   └───────────┘
                │               │               │
                └───────────────┼───────────────┘
                                │
                        ┌───────▼───────┐
                        │  Redis Queue  │
                        └───────────────┘
                                │
        ┌───────────────────────┼───────────────────────┐
        ▼                       ▼                       ▼
┌───────────────┐       ┌───────────────┐       ┌───────────────┐
│  GPU Worker   │       │  GPU Worker   │       │  GPU Worker   │
│ (A100/H100)   │       │ (A100/H100)   │       │ (A100/H100)   │
│               │       │               │       │               │
│ - SfM         │       │ - Segmentation│       │ - Icon Gen    │
│ - 3DGS Train  │       │ - Inpainting  │       │ - Floor Plan  │
│ - Cleanup     │       │ - Cleanup     │       │ - Isometric   │
└───────────────┘       └───────────────┘       └───────────────┘
                                │
                        ┌───────▼───────┐
                        │   S3 Storage  │
                        │  (Models/Assets)│
                        └───────────────┘
```

### API Design

```python
# api/main.py
from fastapi import FastAPI, UploadFile, BackgroundTasks
from pydantic import BaseModel
import uuid

app = FastAPI(title="SplatSpace API")

class ProcessingJob(BaseModel):
    job_id: str
    status: str  # "pending", "processing", "completed", "failed"
    progress: float
    outputs: dict | None

@app.post("/api/v1/captures/upload")
async def upload_capture(
    file: UploadFile,
    background_tasks: BackgroundTasks
) -> ProcessingJob:
    """
    Upload captured data and start processing pipeline.
    """
    job_id = str(uuid.uuid4())

    # Store uploaded file
    await store_upload(file, job_id)

    # Queue processing job
    background_tasks.add_task(start_processing_pipeline, job_id)

    return ProcessingJob(
        job_id=job_id,
        status="pending",
        progress=0.0,
        outputs=None
    )

@app.get("/api/v1/jobs/{job_id}")
async def get_job_status(job_id: str) -> ProcessingJob:
    """
    Get current status and progress of a processing job.
    """
    return await fetch_job_status(job_id)

@app.get("/api/v1/jobs/{job_id}/outputs")
async def get_outputs(job_id: str) -> dict:
    """
    Get URLs to all generated assets.
    """
    return {
        "3d_model": f"https://cdn.splatspace.app/{job_id}/model.splat",
        "3d_model_clean": f"https://cdn.splatspace.app/{job_id}/model_clean.splat",
        "floor_plan_svg": f"https://cdn.splatspace.app/{job_id}/floorplan.svg",
        "floor_plan_pdf": f"https://cdn.splatspace.app/{job_id}/floorplan.pdf",
        "isometric_views": [
            f"https://cdn.splatspace.app/{job_id}/isometric_{i}.png"
            for i in range(4)
        ],
        "property_icon": f"https://cdn.splatspace.app/{job_id}/icon.png",
        "measurements": f"https://cdn.splatspace.app/{job_id}/measurements.json"
    }
```

### GPU Worker Configuration

```yaml
# kubernetes/gpu-worker.yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: splatspace-gpu-worker
spec:
  replicas: 3
  selector:
    matchLabels:
      app: gpu-worker
  template:
    metadata:
      labels:
        app: gpu-worker
    spec:
      containers:
      - name: worker
        image: splatspace/gpu-worker:latest
        resources:
          limits:
            nvidia.com/gpu: 1
            memory: "64Gi"
            cpu: "8"
          requests:
            nvidia.com/gpu: 1
            memory: "32Gi"
            cpu: "4"
        env:
        - name: CUDA_VISIBLE_DEVICES
          value: "0"
        - name: REDIS_URL
          valueFrom:
            secretKeyRef:
              name: redis-credentials
              key: url
        volumeMounts:
        - name: model-cache
          mountPath: /models
      volumes:
      - name: model-cache
        persistentVolumeClaim:
          claimName: model-cache-pvc
      nodeSelector:
        gpu-type: a100
```

---

## Implementation Roadmap

### Phase 1: MVP (Months 1-3)

| Week | Milestone | Deliverables |
|------|-----------|--------------|
| 1-2 | Project Setup | Repo structure, CI/CD, dev environment |
| 3-4 | iOS Capture | Basic ARKit capture, depth + RGB + poses |
| 5-6 | SfM Pipeline | COLMAP integration, pose refinement |
| 7-8 | 3DGS Training | Basic Gaussian splat from captures |
| 9-10 | Web Viewer | Three.js splat viewer, basic controls |
| 11-12 | Integration | End-to-end pipeline, basic UI |

**MVP Output:** Photorealistic 3D model from phone capture

### Phase 2: Cleanup & Floor Plans (Months 4-5)

| Week | Milestone | Deliverables |
|------|-----------|--------------|
| 13-14 | Segmentation | SAM2 integration, structural labeling |
| 15-16 | 3D Cleanup | Furniture removal, gap detection |
| 17-18 | Inpainting | Stable Diffusion integration, 3D lifting |
| 19-20 | Floor Plans | Top-down projection, vectorization |

**Phase 2 Output:** Clean 3D model + floor plan

### Phase 3: Marketing Assets (Month 6)

| Week | Milestone | Deliverables |
|------|-----------|--------------|
| 21-22 | Isometric Views | Room rendering, illustration style |
| 23-24 | Property Icons | SDXL + LoRA, style consistency |

**Phase 3 Output:** Full marketing package

### Phase 4: Polish & Scale (Months 7-8)

| Week | Milestone | Deliverables |
|------|-----------|--------------|
| 25-26 | Performance | Processing optimization, caching |
| 27-28 | Quality | Edge case handling, accuracy improvements |
| 29-30 | Scale | Auto-scaling, multi-region deployment |
| 31-32 | Launch Prep | Beta testing, documentation, onboarding |

---

## Key Challenges & Mitigations

### Challenge 1: Capture Quality Variability

**Problem:** Users may capture with poor lighting, motion blur, or insufficient coverage.

**Mitigations:**
- Real-time quality feedback during capture
- Automatic detection of problem areas
- Guided re-capture prompts
- ML-based image enhancement preprocessing

### Challenge 2: Accurate Furniture Removal

**Problem:** Distinguishing built-in furniture from removable items is ambiguous.

**Mitigations:**
- Fine-tune segmentation on interior design datasets
- User confirmation for ambiguous items
- Conservative removal (keep if uncertain)
- Allow manual adjustment in web editor

### Challenge 3: Floor Plan Accuracy

**Problem:** Wall detection from point clouds can be noisy.

**Mitigations:**
- Multi-view consistency voting
- RANSAC plane fitting
- Architectural regularization priors
- Manual dimension correction option

### Challenge 4: Processing Time

**Problem:** Full pipeline may take too long for good UX.

**Mitigations:**
- Progressive delivery (3D model first, then floor plan)
- On-device preprocessing
- Efficient model compression
- Preview generation within seconds

### Challenge 5: Device Compatibility

**Problem:** LiDAR only available on Pro iPhones.

**Mitigations:**
- Stereo vision fallback for non-LiDAR devices
- Depth Anything V2 for monocular depth estimation
- Graceful degradation of accuracy
- Clear device requirements in app store listing

---

## Cost Estimation

### Infrastructure Costs (Per Property)

| Resource | Cost |
|----------|------|
| GPU Processing (A100, ~15 min) | $0.50 - $1.00 |
| Storage (5GB/property, 1 month) | $0.10 |
| Bandwidth (model delivery) | $0.05 |
| AI Models (inpainting, icons) | $0.30 |
| **Total per property** | **~$1.00 - $1.50** |

### Pricing Strategy

| Tier | Price | Includes |
|------|-------|----------|
| Pay-as-you-go | $9.99/property | All outputs |
| Pro (25/month) | $99/month | 25 properties, priority processing |
| Agency (100/month) | $299/month | 100 properties, API access, white-label |

---

## Open Source Dependencies

| Library | License | Purpose |
|---------|---------|---------|
| 3D Gaussian Splatting | Custom (research) | Core 3D reconstruction |
| COLMAP | BSD | Structure from Motion |
| Segment Anything 2 | Apache 2.0 | Semantic segmentation |
| Stable Diffusion | CreativeML | Inpainting, icon generation |
| Open3D | MIT | Point cloud processing |
| PyTorch3D | BSD | 3D deep learning |
| Three.js | MIT | Web 3D viewer |

---

## References

1. Kerbl, B., et al. "3D Gaussian Splatting for Real-Time Radiance Field Rendering" (SIGGRAPH 2023)
2. Schönberger, J.L., & Frahm, J.M. "Structure-from-Motion Revisited" (CVPR 2016)
3. Kirillov, A., et al. "Segment Anything" (ICCV 2023)
4. Rombach, R., et al. "High-Resolution Image Synthesis with Latent Diffusion Models" (CVPR 2022)
5. Yang, L., et al. "Depth Anything V2" (2024)

---

*Document Version: 1.0*
*Last Updated: February 2026*
