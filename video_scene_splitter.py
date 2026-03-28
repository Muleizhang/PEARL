#!/usr/bin/env python3
"""
Video scene splitting tool.
Uses PySceneDetect to split a video into multiple clips by scene.
"""

import argparse
import os
import json
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import requests
from scenedetect import VideoManager, SceneManager
from scenedetect.detectors import ContentDetector


def split_single_scene(video_path, start_time, end_time, output_path, scene_idx, total_scenes, output_fps=None):
    """
    Split a single scene using ffmpeg.

    Args:
        video_path: Input video path
        start_time: Start time in seconds
        end_time: End time in seconds
        output_path: Output file path
        scene_idx: Scene index for progress display
        total_scenes: Total number of scenes

    Returns:
        (scene_idx, success, error_message)
    """
    duration = float(end_time) - float(start_time)
    if duration <= 0:
        return (scene_idx, False, f"Invalid clip duration: start={start_time}, end={end_time}")
    cmd = [
        'ffmpeg',
        '-hide_banner',
        '-ss', str(start_time),
        '-i', video_path,
        '-t', str(duration),
        '-vf', f"trim=start=0:end={duration},setpts=PTS-STARTPTS",
        '-af', f"atrim=start=0:end={duration},asetpts=PTS-STARTPTS",
    ]
    if output_fps is not None and output_fps > 0:
        cmd += ['-r', f"{output_fps:.3f}", '-fps_mode', 'cfr']
    cmd += [
        '-c:v', 'libx264',
        '-c:a', 'aac',
        '-pix_fmt', 'yuv420p',
        '-avoid_negative_ts', 'make_zero',
        '-movflags', '+faststart',
        '-y',  # Overwrite existing files
        output_path
    ]
    
    result = subprocess.run(
        cmd,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )
    
    if result.returncode != 0:
        return (scene_idx, False, result.stderr)
    else:
        return (scene_idx, True, None)


def split_video_by_scenes(
    video_path: str,
    output_dir: str = "./output_clips",
    threshold: float = 27.0,
    min_scene_len: int = 15,
    min_clip_duration: float = 3.0,
    max_clip_duration: float = 10.0
):
    """
    Split a video into multiple clips by detected scenes.

    Args:
        video_path: Input video path
        output_dir: Output directory
        threshold: Scene detection threshold (0-255); lower values are more sensitive
        min_scene_len: Minimum scene length in frames
        min_clip_duration: Minimum clip duration in seconds
        max_clip_duration: Maximum clip duration in seconds; longer scenes are split further
    """
    
    # Use mp4 output and show a progress bar by default
    output_format = "mp4"
    show_progress = True
    
    # Check whether the video file exists
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file does not exist: {video_path}")
    
    # Get the video filename without extension
    video_name = os.path.splitext(os.path.basename(video_path))[0]
    
    # Create a subdirectory named after the video inside output_dir
    clips_output_dir = os.path.join(output_dir, video_name)
    
    # Skip processing if the output directory for this video already exists
    if os.path.exists(clips_output_dir):
        print(f"Existing output directory detected, skipping: {clips_output_dir}")
        json_output_path = os.path.join(clips_output_dir, f"{video_name}_clips_info.json")
        if os.path.exists(json_output_path):
            print(f"✓ Existing JSON metadata file: {json_output_path}")
        return
    
    # Create a fresh output directory
    os.makedirs(clips_output_dir, exist_ok=True)
    
    # Create the video manager
    video_manager = VideoManager([video_path])
    scene_manager = SceneManager()
    
    # Add the content detector
    scene_manager.add_detector(
        ContentDetector(threshold=threshold, min_scene_len=min_scene_len)
    )
    
    # Set the base timecode
    base_timecode = video_manager.get_base_timecode()
    
    # Start the video manager
    video_manager.set_downscale_factor()
    video_manager.start()
    
    print(f"Starting video analysis: {video_path}")
    print(f"Detection threshold: {threshold}")
    print(f"Minimum scene length: {min_scene_len} frame(s)")
    
    # Run scene detection
    scene_manager.detect_scenes(frame_source=video_manager, show_progress=show_progress)
    
    # Get the detected scene list
    scene_list = scene_manager.get_scene_list(base_timecode)
    
    print(f"\nDetected {len(scene_list)} scene(s)")
    
    if len(scene_list) == 0:
        print("No scene changes detected; splitting uniformly by maximum clip duration")
        # Use ffprobe to get the total video duration
        probe_result = subprocess.run(
            [
                'ffprobe', '-v', 'error',
                '-show_entries', 'format=duration',
                '-of', 'default=noprint_wrappers=1:nokey=1',
                video_path
            ],
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True
        )
        try:
            total_duration = float(probe_result.stdout.strip())
        except ValueError:
            print("Unable to determine total video duration; cannot continue splitting")
            return

        clip_len = max_clip_duration if max_clip_duration > 0 else total_duration
        final_clips = []
        t = 0.0
        while t < total_duration:
            end = min(t + clip_len, total_duration)
            if end - t >= min_clip_duration:
                final_clips.append((t, end))
            t = end

        print(f"Total video duration: {total_duration:.2f}s, split into {len(final_clips)} segment(s) with clip length {clip_len} seconds")

        if len(final_clips) == 0:
            print(f"All segments are shorter than {min_clip_duration} seconds; no valid clips")
            return
    else:
        # Filter out scenes shorter than min_clip_duration
        if min_clip_duration > 0:
            filtered_scene_list = []
            for scene in scene_list:
                start_time = scene[0].get_seconds()
                end_time = scene[1].get_seconds()
                duration = end_time - start_time
                if duration >= min_clip_duration:
                    filtered_scene_list.append(scene)
            
            filtered_count = len(scene_list) - len(filtered_scene_list)
            if filtered_count > 0:
                print(f"Filtered out {filtered_count} clip(s) shorter than {min_clip_duration} seconds")
            
            scene_list = filtered_scene_list
            
            if len(scene_list) == 0:
                print(f"All scenes are shorter than {min_clip_duration} seconds; no valid clips")
                return
        
        print(f"Valid scenes: {len(scene_list)}")
        
        # Split scenes that exceed max_clip_duration into multiple clips
        if max_clip_duration > 0:
            split_scenes = []
            discarded_count = 0
            for scene in scene_list:
                start_time = scene[0].get_seconds()
                end_time = scene[1].get_seconds()
                duration = end_time - start_time
                
                if duration > max_clip_duration:
                    # Split into multiple sub-clips
                    num_splits = int(duration / max_clip_duration) + (1 if duration % max_clip_duration > 0 else 0)
                    for j in range(num_splits):
                        sub_start = start_time + j * max_clip_duration
                        sub_end = min(start_time + (j + 1) * max_clip_duration, end_time)
                        sub_duration = sub_end - sub_start
                        
                        # Check whether the sub-clip meets the minimum duration requirement
                        if sub_duration >= min_clip_duration:
                            split_scenes.append((sub_start, sub_end))
                        else:
                            discarded_count += 1
                else:
                    split_scenes.append((start_time, end_time))
            
            split_count = len(split_scenes) - len(scene_list)
            if split_count > 0:
                print(f"Further split scenes longer than {max_clip_duration} seconds")
            if discarded_count > 0:
                print(f"Discarded {discarded_count} trailing segment(s) shorter than {min_clip_duration} seconds")
            
            # Use the split scene list in tuple form
            final_clips = split_scenes
        else:
            # If no max duration is enforced, use the original scenes
            final_clips = [(scene[0].get_seconds(), scene[1].get_seconds()) for scene in scene_list]
    
    print(f"Final clip count: {len(final_clips)}")
    
    # Print clip timestamps
    print("\nClip timestamps:")
    for i, clip in enumerate(final_clips):
        if isinstance(clip, tuple):
            start_time, end_time = clip
        else:
            start_time = clip[0].get_seconds()
            end_time = clip[1].get_seconds()
        duration = end_time - start_time
        print(f"  Clip {i+1:03d}: {start_time:.2f}s -> {end_time:.2f}s (duration: {duration:.2f}s)")
    
    # Split the video with multithreading
    print(f"\nStarting video splitting into directory: {clips_output_dir}")
    
    # Get the video frame rate
    fps = video_manager.get_framerate()
    if fps:
        print(f"Video frame rate: {fps:.2f} fps")
    else:
        print("Video frame rate: unknown (CFR output will not be forced)")
    
    # Set a frame offset to avoid overlapping frames between adjacent clips
    # For all clips except the first, the start time is shifted by this offset
    frame_offset = 0  # 4-frame offset
    if fps and fps > 0:
        time_offset = frame_offset / fps  # Convert to seconds
        print(f"Time offset: {frame_offset} frame(s) ({time_offset:.3f} seconds)")
    else:
        time_offset = 0.0
        print("Time offset: 0 frames (0.000 seconds)")
    
    # Prepare all split tasks
    tasks = []
    for i, clip in enumerate(final_clips):
        if isinstance(clip, tuple):
            start_time, end_time = clip
        else:
            start_time = clip[0].get_seconds()
            end_time = clip[1].get_seconds()
        
        # Shift the start time for non-first clips to avoid overlapping frames
        if i > 0:
            start_time += time_offset
        
        # Build the output filename
        output_filename = f"{video_name}_scene_{i+1:03d}.{output_format}"
        output_path = os.path.join(clips_output_dir, output_filename)
        
        tasks.append({
            'video_path': video_path,
            'start_time': start_time,
            'end_time': end_time,
            'output_path': output_path,
            'scene_idx': i + 1,
            'total_scenes': len(final_clips),
            'output_fps': fps
        })
    
    # Execute split tasks with multithreading
    # The thread count is tuned for I/O-heavy work
    max_workers = 8
    print(f"\nPreparing to split with up to {max_workers} threads...")
    failed_scenes = []
    
    print(f"Processing in parallel with {max_workers} threads...")
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        # Submit all tasks
        future_to_task = {}
        for task in tasks:
            future = executor.submit(
                split_single_scene,
                task['video_path'],
                task['start_time'],
                task['end_time'],
                task['output_path'],
                task['scene_idx'],
                task['total_scenes'],
                task['output_fps']
            )
            future_to_task[future] = task
        
        # Collect results
        completed = 0
        for future in as_completed(future_to_task):
            scene_idx, success, error_msg = future.result()
            completed += 1
            
            if show_progress:
                task = future_to_task[future]
                print(f"  [{completed}/{len(final_clips)}] Clip {scene_idx}: {task['start_time']:.2f}s - {task['end_time']:.2f}s {'✓' if success else '✗'}")
            
            if not success:
                failed_scenes.append((scene_idx, error_msg))
    
    # Show failed scenes
    if failed_scenes:
        print(f"\n⚠ Warning: failed to split {len(failed_scenes)} clip(s):")
        for scene_idx, error_msg in failed_scenes:
            print(f"  Clip {scene_idx}: {error_msg[:100]}")
    
    print(f"\n✓ Done! Generated {len(final_clips) - len(failed_scenes)}/{len(final_clips)} video clip(s)")
    print(f"Output directory: {clips_output_dir}")
    
    # Generate the JSON file
    clips_info = []
    for i, clip in enumerate(final_clips):
        if isinstance(clip, tuple):
            start_time, end_time = clip
        else:
            start_time = clip[0].get_seconds()
            end_time = clip[1].get_seconds()
        
        # Apply the same time offset used during splitting
        if i > 0:
            start_time += time_offset
        
        # Build the clip filename using the same naming convention
        clip_filename = f"{video_name}_scene_{i+1:03d}.{output_format}"
        clip_path = os.path.join(clips_output_dir, clip_filename)
        
        # Convert to an absolute path
        clip_abs_path = os.path.abspath(clip_path)
        
        clips_info.append({
            "clip_id": i,
            "clip_path": clip_abs_path,
            "start_time": round(start_time, 2),
            "end_time": round(end_time, 2),
            "duration": round(end_time - start_time, 2),
            "concept1": False
        })
    
    # Build the full output payload
    output_data = {
        "source_video": os.path.abspath(video_path),
        "concept1_path": "",
        "total_clips": len(clips_info),
        "clips": clips_info
    }
    
    # Save the JSON file
    json_output_path = os.path.join(clips_output_dir, f"{video_name}_clips_info.json")
    with open(json_output_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)
    
    print(f"✓ JSON metadata file saved: {json_output_path}")


def _get_video_duration(video_path: str) -> float:
    """Get the total duration of a video in seconds using ffprobe."""
    probe_result = subprocess.run(
        [
            'ffprobe', '-v', 'error',
            '-show_entries', 'format=duration',
            '-of', 'default=noprint_wrappers=1:nokey=1',
            video_path
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )
    return float(probe_result.stdout.strip())


def _get_video_fps(video_path: str) -> float:
    """Get the frame rate of a video using ffprobe."""
    probe_result = subprocess.run(
        [
            'ffprobe', '-v', 'error',
            '-select_streams', 'v:0',
            '-show_entries', 'stream=r_frame_rate',
            '-of', 'default=noprint_wrappers=1:nokey=1',
            video_path
        ],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True
    )
    # r_frame_rate is returned as a fraction, e.g. "30/1"
    fps_str = probe_result.stdout.strip()
    if '/' in fps_str:
        num, den = fps_str.split('/')
        return float(num) / float(den)
    return float(fps_str)


def _extract_chunk_video(video_path: str, start_time: float, duration: float, output_path: str) -> bool:
    """Extract a small chunk of video to a temporary file."""
    cmd = [
        'ffmpeg', '-hide_banner', '-loglevel', 'error',
        '-ss', str(start_time),
        '-i', video_path,
        '-t', str(duration),
        '-c:v', 'libx264', '-c:a', 'aac',
        '-pix_fmt', 'yuv420p',
        '-y', output_path
    ]
    result = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    return result.returncode == 0


def compute_video_chunk_embeddings(
    video_path: str,
    chunk_duration: float = 2.0,
    api_base_url: str = "http://localhost:5000",
    batch_size: int = 5
) -> tuple:
    """
    Split a video into small temporal chunks and compute an embedding for each.

    Args:
        video_path: Path to the input video file
        chunk_duration: Duration of each chunk in seconds
        api_base_url: Base URL for the embedding API
        batch_size: Number of chunks to process per API call

    Returns:
        A tuple of (embeddings as np.ndarray of shape [N, D], list of (start, end) tuples)
    """
    total_duration = _get_video_duration(video_path)
    print(f"Video duration: {total_duration:.2f}s, chunk duration: {chunk_duration}s")

    # Compute chunk boundaries
    chunks = []
    t = 0.0
    while t < total_duration:
        end = min(t + chunk_duration, total_duration)
        if end - t >= 0.5:  # Skip trivially short tail chunks
            chunks.append((t, end))
        t = end

    print(f"Total chunks: {len(chunks)}")

    # Extract chunks to temporary files and compute embeddings in batches
    all_embeddings = []
    tmp_dir = tempfile.mkdtemp(prefix="pearl_chunks_")

    try:
        api_url = f"{api_base_url}/get_embeddings"
        total_batches = (len(chunks) + batch_size - 1) // batch_size

        for batch_idx in range(0, len(chunks), batch_size):
            batch_chunks = chunks[batch_idx:batch_idx + batch_size]
            batch_num = batch_idx // batch_size + 1
            print(f"  Processing batch {batch_num}/{total_batches} ({len(batch_chunks)} chunk(s))...")

            # Extract chunk videos
            chunk_paths = []
            for i, (start, end) in enumerate(batch_chunks):
                chunk_path = os.path.join(tmp_dir, f"chunk_{batch_idx + i:04d}.mp4")
                success = _extract_chunk_video(video_path, start, end - start, chunk_path)
                if not success:
                    print(f"    ⚠ Failed to extract chunk {batch_idx + i} ({start:.2f}s-{end:.2f}s)")
                    chunk_paths.append(None)
                else:
                    chunk_paths.append(chunk_path)

            # Build API inputs
            inputs = []
            valid_indices = []
            for i, path in enumerate(chunk_paths):
                if path is not None and os.path.exists(path):
                    inputs.append({"video": path})
                    valid_indices.append(i)

            if not inputs:
                # Fill with zeros if entire batch failed
                for _ in batch_chunks:
                    all_embeddings.append(None)
                continue

            # Call the embedding API
            response = requests.post(api_url, json={"inputs": inputs}, timeout=300)
            response.raise_for_status()
            result = response.json()
            batch_embeddings = result["embeddings"]

            # Map embeddings back to chunk indices
            emb_map = {valid_indices[j]: batch_embeddings[j] for j in range(len(valid_indices))}
            for i in range(len(batch_chunks)):
                if i in emb_map:
                    all_embeddings.append(emb_map[i])
                else:
                    all_embeddings.append(None)

            # Clean up temporary chunk files
            for path in chunk_paths:
                if path and os.path.exists(path):
                    os.remove(path)

    finally:
        # Clean up temporary directory
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # Replace None embeddings with zero vectors
    embedding_dim = None
    for emb in all_embeddings:
        if emb is not None:
            embedding_dim = len(emb)
            break

    if embedding_dim is None:
        raise RuntimeError("Failed to compute any chunk embeddings")

    final_embeddings = []
    for emb in all_embeddings:
        if emb is not None:
            final_embeddings.append(emb)
        else:
            final_embeddings.append([0.0] * embedding_dim)

    embeddings_array = np.array(final_embeddings)
    print(f"✓ Computed embeddings for {len(chunks)} chunk(s), shape: {embeddings_array.shape}")

    return embeddings_array, chunks


def find_scene_cut_points(embeddings: np.ndarray, similarity_threshold: float = 0.85) -> list:
    """
    Detect scene cut points based on cosine similarity drops between consecutive chunk embeddings.

    Args:
        embeddings: np.ndarray of shape [N, D], one embedding per temporal chunk
        similarity_threshold: When the cosine similarity between consecutive chunks
            falls below this value, a cut point is inserted

    Returns:
        List of cut point indices (each index i means "cut between chunk i and chunk i+1")
    """
    if len(embeddings) < 2:
        return []

    # L2 normalize
    norms = np.linalg.norm(embeddings, axis=1, keepdims=True)
    norms = np.clip(norms, 1e-8, None)
    normalized = embeddings / norms

    # Compute cosine similarity between consecutive windows
    similarities = np.sum(normalized[:-1] * normalized[1:], axis=1)

    cut_points = []
    for i, sim in enumerate(similarities):
        if sim < similarity_threshold:
            cut_points.append(i)

    print(f"Similarity stats: min={similarities.min():.4f}, max={similarities.max():.4f}, "
          f"mean={similarities.mean():.4f}, std={similarities.std():.4f}")
    print(f"Found {len(cut_points)} cut point(s) with threshold {similarity_threshold}")

    return cut_points


def split_video_by_embeddings(
    video_path: str,
    output_dir: str = "./output_clips",
    chunk_duration: float = 2.0,
    similarity_threshold: float = 0.85,
    min_clip_duration: float = 3.0,
    max_clip_duration: float = 8.0,
    api_base_url: str = "http://localhost:5000",
    batch_size: int = 5
):
    """
    Split a video into scene clips using embedding-based semantic similarity.

    Instead of detecting visual shot changes (like PySceneDetect's ContentDetector),
    this method:
      1. Splits the video into small temporal chunks (e.g. 2 seconds each)
      2. Computes a video embedding for each chunk via the embedding API
      3. Measures cosine similarity between consecutive chunk embeddings
      4. Cuts the video where similarity drops below a threshold
      5. Merges short segments and splits long ones to enforce duration constraints

    This approach captures semantic scene boundaries and handles long takes well
    (unlike threshold-based visual change detection which may fall back to
    uniform max-duration splitting).

    Args:
        video_path: Input video path
        output_dir: Output directory for clips
        chunk_duration: Duration of each embedding chunk in seconds
        similarity_threshold: Similarity threshold for cut point detection (0-1);
            lower values allow more variation before cutting
        min_clip_duration: Minimum clip duration in seconds
        max_clip_duration: Maximum clip duration in seconds
        api_base_url: Embedding API base URL
        batch_size: Batch size for embedding computation
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file does not exist: {video_path}")

    video_name = os.path.splitext(os.path.basename(video_path))[0]
    clips_output_dir = os.path.join(output_dir, video_name)

    # Skip if output directory already exists
    if os.path.exists(clips_output_dir):
        print(f"Existing output directory detected, skipping: {clips_output_dir}")
        json_output_path = os.path.join(clips_output_dir, f"{video_name}_clips_info.json")
        if os.path.exists(json_output_path):
            print(f"✓ Existing JSON metadata file: {json_output_path}")
        return

    os.makedirs(clips_output_dir, exist_ok=True)

    print(f"Starting embedding-based scene segmentation: {video_path}")
    print(f"Parameters: chunk={chunk_duration}s, threshold={similarity_threshold}, "
          f"min_clip={min_clip_duration}s, max_clip={max_clip_duration}s")

    # Step 1: Compute chunk embeddings
    print("\n[Step 1] Computing chunk embeddings...")
    embeddings, chunk_boundaries = compute_video_chunk_embeddings(
        video_path, chunk_duration=chunk_duration,
        api_base_url=api_base_url, batch_size=batch_size
    )

    # Step 2: Find cut points
    print("\n[Step 2] Finding scene cut points...")
    cut_points = find_scene_cut_points(embeddings, similarity_threshold=similarity_threshold)

    # Step 3: Build scene segments from cut points
    print("\n[Step 3] Building scene segments...")
    total_duration = _get_video_duration(video_path)

    # Build segment boundaries: scenes run from one cut to the next
    # Each cut point i means "cut after chunk i", so the new scene starts at chunk i+1
    scene_starts = [0.0]
    for cp in cut_points:
        # The cut happens at the end of chunk cp, which is chunk_boundaries[cp][1]
        scene_starts.append(chunk_boundaries[cp + 1][0] if cp + 1 < len(chunk_boundaries) else chunk_boundaries[cp][1])
    scene_ends = scene_starts[1:] + [total_duration]

    raw_scenes = list(zip(scene_starts, scene_ends))
    print(f"Raw scenes: {len(raw_scenes)}")

    # Step 4: Merge short scenes
    merged_scenes = []
    for start, end in raw_scenes:
        dur = end - start
        if merged_scenes and dur < min_clip_duration:
            # Merge with the previous scene
            prev_start, _ = merged_scenes.pop()
            merged_scenes.append((prev_start, end))
        else:
            merged_scenes.append((start, end))

    # Check the last scene
    if len(merged_scenes) > 1:
        last_start, last_end = merged_scenes[-1]
        if last_end - last_start < min_clip_duration:
            prev_start, _ = merged_scenes.pop(-2)
            merged_scenes[-1] = (prev_start, last_end)

    print(f"After merging short scenes: {len(merged_scenes)}")

    # Step 5: Split long scenes
    final_clips = []
    for start, end in merged_scenes:
        dur = end - start
        if dur > max_clip_duration:
            num_splits = int(dur / max_clip_duration) + (1 if dur % max_clip_duration > 0 else 0)
            for j in range(num_splits):
                sub_start = start + j * max_clip_duration
                sub_end = min(start + (j + 1) * max_clip_duration, end)
                if sub_end - sub_start >= min_clip_duration:
                    final_clips.append((sub_start, sub_end))
        else:
            final_clips.append((start, end))

    print(f"Final clip count: {len(final_clips)}")

    # Print clip timestamps
    print("\nClip timestamps:")
    for i, (start, end) in enumerate(final_clips):
        print(f"  Clip {i+1:03d}: {start:.2f}s -> {end:.2f}s (duration: {end - start:.2f}s)")

    # Step 6: Split the video using ffmpeg
    print(f"\nStarting video splitting into directory: {clips_output_dir}")
    fps = _get_video_fps(video_path)
    output_format = "mp4"

    tasks = []
    for i, (start_time, end_time) in enumerate(final_clips):
        output_filename = f"{video_name}_scene_{i+1:03d}.{output_format}"
        output_path = os.path.join(clips_output_dir, output_filename)
        tasks.append({
            'video_path': video_path,
            'start_time': start_time,
            'end_time': end_time,
            'output_path': output_path,
            'scene_idx': i + 1,
            'total_scenes': len(final_clips),
            'output_fps': fps
        })

    max_workers = 8
    failed_scenes = []

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_task = {}
        for task in tasks:
            future = executor.submit(
                split_single_scene,
                task['video_path'], task['start_time'], task['end_time'],
                task['output_path'], task['scene_idx'], task['total_scenes'],
                task['output_fps']
            )
            future_to_task[future] = task

        completed = 0
        for future in as_completed(future_to_task):
            scene_idx, success, error_msg = future.result()
            completed += 1
            task = future_to_task[future]
            print(f"  [{completed}/{len(final_clips)}] Clip {scene_idx}: "
                  f"{task['start_time']:.2f}s - {task['end_time']:.2f}s "
                  f"{'✓' if success else '✗'}")
            if not success:
                failed_scenes.append((scene_idx, error_msg))

    if failed_scenes:
        print(f"\n⚠ Warning: failed to split {len(failed_scenes)} clip(s):")
        for scene_idx, error_msg in failed_scenes:
            print(f"  Clip {scene_idx}: {error_msg[:100]}")

    print(f"\n✓ Done! Generated {len(final_clips) - len(failed_scenes)}/{len(final_clips)} video clip(s)")
    print(f"Output directory: {clips_output_dir}")

    # Generate JSON metadata
    clips_info = []
    for i, (start_time, end_time) in enumerate(final_clips):
        clip_filename = f"{video_name}_scene_{i+1:03d}.{output_format}"
        clip_path = os.path.join(clips_output_dir, clip_filename)
        clip_abs_path = os.path.abspath(clip_path)

        clips_info.append({
            "clip_id": i,
            "clip_path": clip_abs_path,
            "start_time": round(start_time, 2),
            "end_time": round(end_time, 2),
            "duration": round(end_time - start_time, 2),
            "concept1": False
        })

    output_data = {
        "source_video": os.path.abspath(video_path),
        "concept1_path": "",
        "total_clips": len(clips_info),
        "clips": clips_info
    }

    json_output_path = os.path.join(clips_output_dir, f"{video_name}_clips_info.json")
    with open(json_output_path, "w", encoding="utf-8") as f:
        json.dump(output_data, f, ensure_ascii=False, indent=2)

    print(f"✓ JSON metadata file saved: {json_output_path}")


def main():
    parser = argparse.ArgumentParser(
        description="Use PySceneDetect to split a video into multiple clips by scene"
    )
    
    parser.add_argument(
        "--video_path",
        type=str,
        default="/mnt/shared-storage-user/mineru2-shared/zqt/zqt2/PSVBench/data/video-level/videos/jianshen1.mp4",
        help="Input video path"
    )
    
    parser.add_argument(
        "--output_dir",
        type=str,
        default="/mnt/shared-storage-user/mineru2-shared/zqt/zqt2/PSVBench/0121/output_clips",
        help="Output directory, default: ./output_clips"
    )
    
    parser.add_argument(
        "--threshold",
        type=float,
        default=27.0,
        help="Scene detection threshold (0-255); lower values are more sensitive, default: 27.0"
    )
    
    parser.add_argument(
        "--min_scene_len",
        type=int,
        default=15,
        help="Minimum scene length in frames, default: 15"
    )
    
    parser.add_argument(
        "--min_clip_duration",
        type=float,
        default=1.0,
        help="Minimum clip duration in seconds; shorter clips are filtered out, default: 3.0"
    )
    
    parser.add_argument(
        "--max_clip_duration",
        type=float,
        default=8.0,
        # default=10.0,
        help="Maximum clip duration in seconds; longer scenes are split into multiple clips, default: 10.0"
    )

    # Embedding-based method parameters
    parser.add_argument(
        "--method",
        type=str,
        default="scenedetect",
        choices=["scenedetect", "embedding"],
        help="Scene detection method: 'scenedetect' (PySceneDetect, default) or 'embedding' (semantic similarity)"
    )
    parser.add_argument(
        "--chunk_duration",
        type=float,
        default=2.0,
        help="Chunk duration in seconds for embedding-based method, default: 2.0"
    )
    parser.add_argument(
        "--similarity_threshold",
        type=float,
        default=0.85,
        help="Similarity threshold for embedding-based method (0-1); lower values detect fewer cuts, default: 0.85"
    )
    parser.add_argument(
        "--embedding_api_url",
        type=str,
        default="http://localhost:5000",
        help="Embedding API URL for embedding-based method, default: http://localhost:5000"
    )
    parser.add_argument(
        "--embedding_batch_size",
        type=int,
        default=5,
        help="Batch size for embedding computation, default: 5"
    )

    args = parser.parse_args()

    if args.method == "embedding":
        # Run embedding-based splitting
        split_video_by_embeddings(
            video_path=args.video_path,
            output_dir=args.output_dir,
            chunk_duration=args.chunk_duration,
            similarity_threshold=args.similarity_threshold,
            min_clip_duration=args.min_clip_duration,
            max_clip_duration=args.max_clip_duration,
            api_base_url=args.embedding_api_url,
            batch_size=args.embedding_batch_size
        )
    else:
        # Run PySceneDetect-based splitting (default)
        split_video_by_scenes(
            video_path=args.video_path,
            output_dir=args.output_dir,
            threshold=args.threshold,
            min_scene_len=args.min_scene_len,
            min_clip_duration=args.min_clip_duration,
            max_clip_duration=args.max_clip_duration
        )


if __name__ == "__main__":
    main()
