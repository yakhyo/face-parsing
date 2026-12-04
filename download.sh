#!/bin/bash

# Check if the weights directory exists, create it if it doesn't
if [ ! -d "weights" ]; then
  mkdir -p weights
fi

# Download ResNet18 weights (v2)
if [ ! -f "weights/resnet18_v2.pt" ]; then
  wget -O weights/resnet18_v2.pt https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18_v2.pt
fi

if [ ! -f "weights/resnet18_v2.onnx" ]; then
  wget -O weights/resnet18_v2.onnx https://github.com/yakhyo/face-parsing/releases/download/weights/resnet18_v2.onnx
fi

# Download ResNet34 weights (v2)
if [ ! -f "weights/resnet34_v2.pt" ]; then
  wget -O weights/resnet34_v2.pt https://github.com/yakhyo/face-parsing/releases/download/weights/resnet34_v2.pt
fi

if [ ! -f "weights/resnet34_v2.onnx" ]; then
  wget -O weights/resnet34_v2.onnx https://github.com/yakhyo/face-parsing/releases/download/weights/resnet34_v2.onnx
fi

echo "All weights have been downloaded to the 'weights' folder."
