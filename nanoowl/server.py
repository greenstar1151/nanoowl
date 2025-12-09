# SPDX-FileCopyrightText: Copyright (c) 2023 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
NanoOWL HTTP Server

A simple FastAPI-based HTTP wrapper for NanoOWL object detection.
Designed for easy integration with ROS2 nodes or other HTTP clients.

Usage:
    python -m nanoowl.server --image_encoder_engine data/owl_image_encoder_patch32.engine

Or with uvicorn directly:
    uvicorn nanoowl.server:app --host 0.0.0.0 --port 8000
"""

import argparse
import base64
import io
import time
from contextlib import asynccontextmanager
from typing import List, Optional, Union

import PIL.Image
import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel, Field

from .owl_predictor import OwlPredictor


# Global state
class AppState:
    predictor: Optional[OwlPredictor] = None
    prompts: List[str] = ["object"]
    threshold: Union[float, List[float]] = 0.1
    text_encodings = None
    model_name: str = "google/owlvit-base-patch32"
    image_encoder_engine: Optional[str] = None


state = AppState()


# Pydantic models for API
class HealthResponse(BaseModel):
    status: str = Field(..., description="Server health status")
    model_loaded: bool = Field(..., description="Whether the model is loaded")
    model_name: str = Field(..., description="Name of the loaded model")
    current_prompts: List[str] = Field(..., description="Currently configured prompts")
    current_threshold: Union[float, List[float]] = Field(..., description="Current detection threshold(s)")


class PromptConfig(BaseModel):
    prompts: List[str] = Field(..., description="List of text prompts for detection", json_schema_extra={"example": ["a person", "a car", "a dog"]})
    threshold: Optional[Union[float, List[float]]] = Field(
        default=None, 
        description="Detection threshold(s). Single value applies to all prompts, or provide list for per-prompt thresholds",
        json_schema_extra={"example": 0.1}
    )


class PromptResponse(BaseModel):
    success: bool
    prompts: List[str]
    threshold: Union[float, List[float]]
    message: str


class BoundingBox(BaseModel):
    x1: float = Field(..., description="Left coordinate (pixels)")
    y1: float = Field(..., description="Top coordinate (pixels)")
    x2: float = Field(..., description="Right coordinate (pixels)")
    y2: float = Field(..., description="Bottom coordinate (pixels)")


class Detection(BaseModel):
    label: str = Field(..., description="Detected object label")
    label_index: int = Field(..., description="Index of the label in the prompt list")
    score: float = Field(..., description="Confidence score (0-1)")
    box: BoundingBox = Field(..., description="Bounding box coordinates")


class DetectionResponse(BaseModel):
    success: bool
    detections: List[Detection]
    inference_time_ms: float = Field(..., description="Inference time in milliseconds")
    image_width: int
    image_height: int
    prompts: List[str] = Field(..., description="Prompts used for this detection")


class Base64ImageRequest(BaseModel):
    image: str = Field(..., description="Base64 encoded image data")
    prompts: Optional[List[str]] = Field(
        default=None,
        description="Optional: Override prompts for this request only"
    )
    threshold: Optional[Union[float, List[float]]] = Field(
        default=None,
        description="Optional: Override threshold for this request only"
    )


# Lifespan context manager for startup/shutdown
@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    if state.image_encoder_engine:
        print(f"Loading model: {state.model_name}")
        print(f"Image encoder engine: {state.image_encoder_engine}")
        state.predictor = OwlPredictor(
            state.model_name,
            image_encoder_engine=state.image_encoder_engine
        )
        state.text_encodings = state.predictor.encode_text(state.prompts)
        print("Model loaded successfully!")
    yield
    # Shutdown
    state.predictor = None
    state.text_encodings = None


app = FastAPI(
    title="NanoOWL Detection API",
    description="""
HTTP API for NanoOWL open-vocabulary object detection.

## Features
- Configure detection prompts dynamically
- Send images for inference via file upload or base64
- Get bounding box detections with confidence scores

## Usage with ROS2
This API is designed for easy integration with ROS2 nodes.
Send images from your ROS2 node to the `/detect` endpoint and receive
structured detection results.
    """,
    version="0.1.0",
    lifespan=lifespan,
)


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """
    Check server health and current configuration.
    
    Returns the server status, whether the model is loaded,
    and the current prompt configuration.
    """
    return HealthResponse(
        status="healthy" if state.predictor else "model_not_loaded",
        model_loaded=state.predictor is not None,
        model_name=state.model_name,
        current_prompts=state.prompts,
        current_threshold=state.threshold,
    )


@app.post("/prompts", response_model=PromptResponse, tags=["Configuration"])
async def set_prompts(config: PromptConfig):
    """
    Set detection prompts and threshold.
    
    The prompts are text descriptions of objects to detect.
    The text encodings are pre-computed for faster inference.
    
    Example prompts:
    - ["a person", "a car", "a bicycle"]
    - ["an owl", "a glove"]
    - ["a face", "a hand"]
    """
    if not state.predictor:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    state.prompts = config.prompts
    if config.threshold is not None:
        state.threshold = config.threshold
    
    # Pre-encode text for faster inference
    state.text_encodings = state.predictor.encode_text(state.prompts)
    
    return PromptResponse(
        success=True,
        prompts=state.prompts,
        threshold=state.threshold,
        message=f"Configured {len(state.prompts)} prompts"
    )


@app.get("/prompts", response_model=PromptResponse, tags=["Configuration"])
async def get_prompts():
    """
    Get current detection prompts and threshold configuration.
    """
    return PromptResponse(
        success=True,
        prompts=state.prompts,
        threshold=state.threshold,
        message="Current configuration"
    )


def _run_detection(
    image: PIL.Image.Image,
    prompts: Optional[List[str]] = None,
    threshold: Optional[Union[float, List[float]]] = None
) -> DetectionResponse:
    """Run detection on an image."""
    if not state.predictor:
        raise HTTPException(status_code=503, detail="Model not loaded")
    
    # Use provided or default prompts/threshold
    use_prompts = prompts if prompts is not None else state.prompts
    use_threshold = threshold if threshold is not None else state.threshold
    
    # Get text encodings (use cached if using default prompts)
    if prompts is not None:
        text_encodings = state.predictor.encode_text(use_prompts)
    else:
        text_encodings = state.text_encodings
    
    # Run inference
    torch.cuda.current_stream().synchronize()
    t0 = time.perf_counter()
    
    output = state.predictor.predict(
        image=image,
        text=use_prompts,
        text_encodings=text_encodings,
        threshold=use_threshold,
        pad_square=False
    )
    
    torch.cuda.current_stream().synchronize()
    t1 = time.perf_counter()
    inference_time_ms = (t1 - t0) * 1000
    
    # Convert output to response format
    detections = []
    num_detections = len(output.labels)
    
    for i in range(num_detections):
        box = output.boxes[i].tolist()
        label_idx = int(output.labels[i])
        score = float(output.scores[i].detach())
        
        detections.append(Detection(
            label=use_prompts[label_idx],
            label_index=label_idx,
            score=score,
            box=BoundingBox(
                x1=box[0],
                y1=box[1],
                x2=box[2],
                y2=box[3]
            )
        ))
    
    return DetectionResponse(
        success=True,
        detections=detections,
        inference_time_ms=inference_time_ms,
        image_width=image.width,
        image_height=image.height,
        prompts=use_prompts
    )


@app.post("/detect", response_model=DetectionResponse, tags=["Detection"])
async def detect_objects(file: UploadFile = File(..., description="Image file to process")):
    """
    Detect objects in an uploaded image.
    
    Upload an image file (JPEG, PNG, etc.) and receive detection results.
    Uses the currently configured prompts and threshold.
    
    Returns:
    - List of detections with labels, scores, and bounding boxes
    - Inference time in milliseconds
    - Image dimensions
    """
    # Read and decode image
    contents = await file.read()
    try:
        image = PIL.Image.open(io.BytesIO(contents)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid image: {str(e)}")
    
    return _run_detection(image)


@app.post("/detect/base64", response_model=DetectionResponse, tags=["Detection"])
async def detect_objects_base64(request: Base64ImageRequest):
    """
    Detect objects in a base64-encoded image.
    
    Send image data as base64 string. Optionally override prompts
    and threshold for this specific request.
    
    This endpoint is useful when sending images from ROS2 nodes
    where base64 encoding is more convenient than file upload.
    
    Example request:
    ```json
    {
        "image": "<base64_encoded_image_data>",
        "prompts": ["a person", "a car"],  // optional
        "threshold": 0.15  // optional
    }
    ```
    """
    # Decode base64 image
    try:
        image_data = base64.b64decode(request.image)
        image = PIL.Image.open(io.BytesIO(image_data)).convert("RGB")
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Invalid base64 image: {str(e)}")
    
    return _run_detection(image, request.prompts, request.threshold)


def main():
    """Main entry point for running the server."""
    import uvicorn
    
    parser = argparse.ArgumentParser(description="NanoOWL HTTP Server")
    parser.add_argument(
        "--model", 
        type=str, 
        default="google/owlvit-base-patch32",
        help="HuggingFace model name"
    )
    parser.add_argument(
        "--image_encoder_engine", 
        type=str, 
        default=None,
        help="Path to TensorRT engine file for image encoder"
    )
    parser.add_argument(
        "--host", 
        type=str, 
        default="0.0.0.0",
        help="Host to bind to"
    )
    parser.add_argument(
        "--port", 
        type=int, 
        default=8000,
        help="Port to bind to"
    )
    parser.add_argument(
        "--prompts",
        type=str,
        default="object",
        help="Initial prompts (comma-separated)"
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.1,
        help="Initial detection threshold"
    )
    args = parser.parse_args()
    
    # Configure state
    state.model_name = args.model
    state.image_encoder_engine = args.image_encoder_engine
    state.prompts = [p.strip() for p in args.prompts.split(",")]
    state.threshold = args.threshold
    
    # Run server
    uvicorn.run(app, host=args.host, port=args.port)


if __name__ == "__main__":
    main()
