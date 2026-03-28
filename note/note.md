# PEARL Project Learning Notes

## Project Overview

**PEARL** (Personalized Streaming Video Understanding) is a framework for personalized streaming video understanding. It focuses on:
- Recognizing user-defined concepts in videos
- Localizing concepts at precise timestamps
- Answering personalized queries over continuous video streams

### Key Paper Points
- Paper: [arXiv:2507.09446](https://arxiv.org/abs/2507.09446)
- Dataset: [PEARL-Bench](https://huggingface.co/datasets/zyh200727/PEARL-Data)
- Framework: Dual-grained memory + concept-aware retrieval algorithm

---

## Project Structure

```
PEARL/
├── concept_database.py    # Concept storage and querying (frame/clip mode)
├── clip_memory.py         # Video clip memory with embedding-based retrieval
├── concept_desc.py        # Generate distinctive descriptions for concepts
├── video_qa_inference.py # Main inference pipeline
├── video_scene_splitter.py# Video scene splitting using PySceneDetect
├── utils.py              # Utility functions
├── eval.py               # Evaluation script
├── requirements.txt      # Dependencies
├── scripts/
│   ├── split_scene.sh    # Scene splitting pipeline
│   ├── eval_qwen.sh      # Evaluation pipeline
│   └── start_multi_gpu_servers.sh # Server startup
├── server/               # Flask servers for VLM and embedding models
├── models/               # Model storage (Qwen3-VL-8B-Instruct, etc.)
├── data/                 # Dataset storage
│   ├── frame-level/      # Frame-level annotations and clips
│   └── video-level/      # Video-level annotations and clips
└── note/                 # This folder for learning notes
```

---

## Architecture & Data Flow

```mermaid
flowchart TD
    A[Video File] --> B[video_scene_splitter.py]
    B --> C[Scene Clips + clips_info.json]
    
    D[Annotation File] --> E[concept_database.py]
    E --> F[Concept Database + Frames/Clips]
    
    F --> G[concept_desc.py]
    G --> H[retrieval_description Generated]
    
    C --> I[clip_memory.py]
    H --> I
    
    I --> J[VideoQAInference]
    J --> K[VLM Response]
    
    style A fill:#e1f5fe
    style K fill:#c8e6c9
```

---

## Current Retrieval Mechanism

### 1. Concept Database ([`concept_database.py`](concept_database.py))

**Purpose**: Store and manage concepts extracted from annotation files.

**Concept Structure**:
```python
{
    "concept_name": str,          # User-defined concept name
    "description": str,           # Original question/annotation
    "frame_path": str,           # Path to extracted frame or clip
    "concept_type": "frame" | "clip",  # Type of concept
    "timestamp": str,            # For frame-type concepts (HH:MM:SS)
    "start_time": str,           # For clip-type concepts
    "end_time": str,             # For clip-type concepts
    "video_path": str,           # Source video path
    "retrieval_description": str # Generated distinctive description
}
```

**Key Methods**:
- [`add_concept()`](concept_database.py:130): Add concept (frame or clip mode)
- [`query_by_name()`](concept_database.py:215): Query concept by name
- [`add_concepts_from_annotation_file()`](concept_database.py:251): Batch add from annotation

### 2. Concept Description Generation ([`concept_desc.py`](concept_desc.py))

**Purpose**: Generate distinctive descriptions from concept media (frame/clip).

**Two Types of Prompts**:

**Frame-level** ([`_build_frame_level_prompt()`](concept_desc.py:13)):
- Focuses on PERMANENT/STABLE features
- Gender, face features, hair, body type, age
- AVOIDS: clothing, accessories, temporary expressions, background

**Video-level** ([`_build_video_level_prompt()`](concept_desc.py:46)):
- Focuses on CORE KINEMATICS/MOVEMENT PATTERNS
- Core body movements, sequence of motions, body parts involved
- AVOIDS: identity, appearance, background

### 3. Clip Memory & Retrieval ([`clip_memory.py`](clip_memory.py))

**Purpose**: Store video clip embeddings and perform similarity search.

**Initialization Parameters**:
- `use_video_embedding=False`: Use text description embeddings
- `use_video_embedding=True`: Use actual video embeddings

**Current Retrieval Flow**:
```python
# In VideoQAInference.__init__ (video_qa_inference.py:106-114)
for concept in self.concept_db.data['concepts']:
    concept['retrieval_description'] = generate_distinctive_description(...)
    
# Build retrieval map (video_qa_inference.py:121-125)
self.concept_retrieval_map = {
    concept['concept_name']: concept['retrieval_description']
    ...
}

# In retrieve_relevant_clips (video_qa_inference.py:267-306)
query = extract_question_without_options(question)
query = self.replace_concepts_with_descriptions(query)  # Replace {Concept} with description
results = self.clip_memory.search(query, top_k=top_k)  # Text-based search
```

**ClipMemory.search()** ([`clip_memory.py:310`](clip_memory.py:310)):
```python
def search(self, query: str, top_k: int = 5):
    query_embedding = self._get_query_embedding(query)  # ALWAYS TEXT
    similarity_scores = query_embedding @ self.clip_embeddings.T
    # Return top-k clips
```

---

## Current Scene Segmentation Mechanism

### Video Scene Splitter ([`video_scene_splitter.py`](video_scene_splitter.py))

**Uses PySceneDetect** with `ContentDetector` for scene change detection.

**Key Parameters**:
| Parameter           | Default | Description                                                 |
| ------------------- | ------- | ----------------------------------------------------------- |
| `threshold`         | 27.0    | Scene detection sensitivity (0-255), lower = more sensitive |
| `min_scene_len`     | 15      | Minimum scene length in frames                              |
| `min_clip_duration` | 3.0     | Minimum clip duration (seconds), shorter filtered out       |
| `max_clip_duration` | 8.0     | Maximum clip duration (seconds), longer clips split further |

**Algorithm**:
1. Detect scene changes using ContentDetector
2. Filter scenes shorter than `min_clip_duration`
3. Split scenes longer than `max_clip_duration` into multiple clips
4. If no scenes detected, uniformly split by `max_clip_duration`

**Output**:
- Video clips in `output_clips/{video_name}/`
- JSON metadata: `{video_name}_clips_info.json`

---

## Your Improvement Ideas - Analysis & Plans

### Improvement #1: Video Embedding Query for Concept Retrieval

**Current State**:
- Query embedding: ALWAYS text-based via [`_get_query_embedding()`](clip_memory.py:278)
- Clip embeddings: Can be video or text-based (via `use_video_embedding`)
- Problem: Text description loses visual information

**Your Observation**:
> "如果一个人带着红帽子，那么文字描述可能会说他是红帽子的人，但是他可能在下一个场景出现的时候带着绿帽子，那文字描述就会失效"

**Your Idea**:
> Use concept's video/frame embedding directly as query instead of text description

**Implementation Plan**:

```mermaid
flowchart TD
    A[Concept Frame/Clip] --> B[Get Video Embedding]
    B --> C[Query Embedding = Concept Embedding]
    C --> D[Similarity Search in Clip Embeddings]
    D --> E[Retrieve Relevant Clips]
    
    style B fill:#fff3e0
    style C fill:#fff3e0
```

**Files to Modify**:

1. **[`video_qa_inference.py`](video_qa_inference.py)**:
   - Modify [`VideoQAInference.__init__()`](video_qa_inference.py:40) to store concept embeddings
   - Add method to get concept embedding from frame/clip media
   - Modify [`retrieve_relevant_clips()`](video_qa_inference.py:267) to support video embedding query

2. **[`clip_memory.py`](clip_memory.py)**:
   - Add method to support video embedding query (not just text)
   - May need to add [`_get_video_query_embedding()`](clip_memory.py) similar to `_get_query_embedding()`

**Detailed Modification Steps**:

1. **Step 1**: Add concept embedding storage in `VideoQAInference.__init__`
   ```python
   # Store concept embeddings alongside retrieval descriptions
   self.concept_embeddings = {}  # concept_name -> embedding vector
   ```

2. **Step 2**: Add method to generate concept video embeddings
   ```python
   def _get_concept_video_embedding(self, concept_info: Dict) -> np.ndarray:
       # Use embedding API to get video/image embedding
       # If concept_type == 'clip': use video embedding
       # If concept_type == 'frame': use image embedding
   ```

3. **Step 3**: Modify `ClipMemory.search()` to support video query
   ```python
   def search_with_video_query(self, video_path: str, top_k: int = 5) -> List[Dict]:
       # Get video embedding
       # Compute similarity with all clip embeddings
       # Return top-k
   ```

4. **Step 4**: Modify `VideoQAInference.retrieve_relevant_clips()`
   - Add parameter: `use_concept_embedding=False`
   - When enabled, get concept's video embedding and use it for search

---

### Improvement #2: Embedding-based Clustering for Scene Segmentation

**Current State**:
- Uses PySceneDetect ContentDetector for scene change detection
- Threshold-based (visual difference detection)
- Falls back to uniform 8s splitting when no scene changes detected
- Problem: May not capture semantic scene boundaries well

**Your Observation**:
> "用PySceneDetect可能在长镜头下会一直触发8s的截断上限"

**Your Idea**:
> Use video embedding similarity clustering for semantic scene segmentation

**Implementation Plan**:

```mermaid
flowchart TD
    A[Video] --> B[Extract Frames/Chunks]
    B --> C[Compute Video Embeddings]
    C --> D[Embedding Similarity Matrix]
    D --> E[Clustering: Find Cut Points]
    E --> F[Semantic Scene Segments]
    
    style C fill:#e8f5e9
    style D fill:#e8f5e9
    style E fill:#e8f5e9
```

**Files to Modify**:

1. **[`video_scene_splitter.py`](video_scene_splitter.py)**:
   - Add new function `split_video_by_embeddings()`
   - Keep existing PySceneDetect-based method for compatibility
   - Add parameter `--method` with options: `scenedetect` | `embedding`

**Detailed Modification Steps**:

1. **Step 1**: Add new function to compute video chunk embeddings
   ```python
   def compute_video_chunk_embeddings(video_path: str, chunk_duration: float = 2.0) -> List[np.ndarray]:
       # Split video into small chunks (e.g., 2 seconds)
       # Get embedding for each chunk using embedding API
       # Return list of embeddings
   ```

2. **Step 2**: Add similarity-based cut point detection
   ```python
   def find_scene_cut_points(embeddings: List[np.ndarray], threshold: float = 0.85) -> List[int]:
       # Compute cosine similarity between consecutive embeddings
       # When similarity drops below threshold, mark as cut point
       # Return list of cut point indices
   ```

3. **Step 3**: Add new main function
   ```python
   def split_video_by_embeddings(
       video_path: str,
       output_dir: str,
       chunk_duration: float = 2.0,
       similarity_threshold: float = 0.85,
       min_scene_duration: float = 3.0,
       max_scene_duration: float = 8.0
   ):
       # Compute embeddings
       # Find cut points
       # Merge short scenes
       # Split long scenes
       # Generate clips
   ```

4. **Step 4**: Modify CLI argument parsing
   ```python
   parser.add_argument(
       "--method",
       type=str,
       default="scenedetect",
       choices=["scenedetect", "embedding"],
       help="Scene detection method"
   )
   parser.add_argument(
       "--similarity_threshold",
       type=float,
       default=0.85,
       help="Similarity threshold for embedding-based method"
   )
   ```

---

## Key Files Reference

| File                                                 | Purpose               | Key Classes/Functions                |
| ---------------------------------------------------- | --------------------- | ------------------------------------ |
| [`concept_database.py`](concept_database.py)         | Store/query concepts  | `ConceptDatabase`                    |
| [`concept_desc.py`](concept_desc.py)                 | Generate descriptions | `generate_distinctive_description()` |
| [`clip_memory.py`](clip_memory.py)                   | Clip retrieval        | `ClipMemory.search()`                |
| [`video_qa_inference.py`](video_qa_inference.py)     | Main inference        | `VideoQAInference`                   |
| [`video_scene_splitter.py`](video_scene_splitter.py) | Scene segmentation    | `split_video_by_scenes()`            |
| [`utils.py`](utils.py)                               | Utilities             | Various helper functions             |

---

## Server Infrastructure

The project uses Flask servers for model inference:

1. **VLM Server** ([`server/qwenvl_flask_server.py`](server/qwenvl_flask_server.py))
   - Handles VLM inference for QA
   - Default port: 22003

2. **Embedding Server** ([`server/embedding_server.py`](server/embedding_server.py))
   - Handles embedding generation (text, image, video)
   - Default port: 5000

3. **LLMVA Server** ([`server/llava_ov_flask_server.py`](server/llava_ov_flask_server.py))
   - Alternative VLM (optional)

---

## Important Data Structures

### clips_info.json Structure
```json
{
    "source_video": "/path/to/video.mp4",
    "total_clips": 42,
    "clips": [
        {
            "clip_id": 0,
            "clip_path": "/path/to/clip_000.mp4",
            "start_time": 0.0,
            "end_time": 8.0,
            "duration": 8.0,
            "description": "A person walking in the park"
        },
        ...
    ]
}
```

### Annotation File Structure
```json
[
    {
        "video_path": "/path/to/video.mp4",
        "timestamps": [
            {
                "qa_type": "concept definition",
                "question": "Show {red_hat_person}",
                "time": "00:01:30",
                "start_time": "00:01:25",
                "end_time": "00:01:35"
            },
            ...
        ]
    }
]
```

---

## Next Steps for Implementation

### For Improvement #1 (Video Embedding Query):
1. [ ] Read and understand embedding API in `server/embedding_server.py`
2. [ ] Modify `ClipMemory` to support video query embedding
3. [ ] Add concept embedding generation in `VideoQAInference`
4. [ ] Test retrieval with both text and video query modes

### For Improvement #2 (Embedding-based Scene Segmentation):
1. [ ] Create new function `split_video_by_embeddings()`
2. [ ] Implement chunk embedding computation
3. [ ] Implement similarity-based cut point detection
4. [ ] Add CLI parameters for new method
5. [ ] Test on videos with long takes

---

## Questions for Clarification

1. For Improvement #1: Do you want to completely replace text-based retrieval, or provide it as an alternative mode?
2. For Improvement #2: What chunk duration do you want to use for embedding computation? (2s, 5s, etc.)
3. For Improvement #2: Do you want to keep PySceneDetect as fallback when embedding method fails?

---

*Notes generated for PEARL project learning*
