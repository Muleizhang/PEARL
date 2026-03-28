#!/bin/bash

# Project root (PEARL)
PROJECT_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

OUTPUT_DIR="${1:-${PROJECT_ROOT}/data/video-level/output_clips}"
METHOD="${2:-scenedetect}"  # "scenedetect" (default) or "embedding"

# Configure the video directory and Python script path relative to the project root
VIDEO_DIR="${PROJECT_ROOT}/data/video-level/videos"
SCRIPT_PATH="${PROJECT_ROOT}/video_scene_splitter.py"

echo "Output directory: ${OUTPUT_DIR}"
echo "Method: ${METHOD}"

# Build extra arguments for the embedding method
EXTRA_ARGS=""
if [ "$METHOD" = "embedding" ]; then
    EMBEDDING_API_URL="${EMBEDDING_API_URL:-http://localhost:5000}"
    CHUNK_DURATION="${CHUNK_DURATION:-2.0}"
    SIMILARITY_THRESHOLD="${SIMILARITY_THRESHOLD:-0.85}"
    EXTRA_ARGS="--method embedding --embedding_api_url ${EMBEDDING_API_URL} --chunk_duration ${CHUNK_DURATION} --similarity_threshold ${SIMILARITY_THRESHOLD}"
    echo "Embedding API URL: ${EMBEDDING_API_URL}"
    echo "Chunk duration: ${CHUNK_DURATION}s"
    echo "Similarity threshold: ${SIMILARITY_THRESHOLD}"
fi

# Iterate over all mp4 files in the directory
for video_file in "$VIDEO_DIR"/*.mp4; do
    # Check whether the file exists to avoid errors when no mp4 files are present
    if [ -f "$video_file" ]; then
        echo "Processing: $video_file"
        python "$SCRIPT_PATH" --video_path "$video_file" --output_dir "$OUTPUT_DIR" ${EXTRA_ARGS}
        echo "Finished: $video_file"
        echo "-----------------------------------"
    fi
done

echo "All videos have been processed!"
