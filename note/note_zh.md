# PEARL 项目学习笔记

## 项目概述

**PEARL**（Personalized Streaming Video Understanding，个性化流式视频理解）是一个面向个性化流式视频理解的框架。主要关注以下方面：
- 在视频中识别用户自定义的概念
- 在精确时间戳处定位概念
- 在连续视频流上回答个性化查询

### 论文要点
- 论文：[arXiv:2507.09446](https://arxiv.org/abs/2507.09446)
- 数据集：[PEARL-Bench](https://huggingface.co/datasets/zyh200727/PEARL-Data)
- 框架：双粒度记忆 + 概念感知检索算法

---

## 项目结构

```
PEARL/
├── concept_database.py    # 概念存储与查询（帧/片段模式）
├── clip_memory.py         # 基于嵌入的视频片段记忆检索
├── concept_desc.py        # 为概念生成区分性描述
├── video_qa_inference.py  # 主推理流程
├── video_scene_splitter.py# 使用 PySceneDetect 进行视频场景切分
├── utils.py               # 工具函数
├── eval.py                # 评估脚本
├── requirements.txt       # 依赖项
├── scripts/
│   ├── split_scene.sh     # 场景切分流程
│   ├── eval_qwen.sh       # 评估流程
│   └── start_multi_gpu_servers.sh # 服务器启动
├── server/                # 用于 VLM 和嵌入模型的 Flask 服务器
├── models/                # 模型存储（Qwen3-VL-8B-Instruct 等）
├── data/                  # 数据集存储
│   ├── frame-level/       # 帧级标注和片段
│   └── video-level/       # 视频级标注和片段
└── note/                  # 学习笔记文件夹
```

---

## 架构与数据流

```mermaid
flowchart TD
    A[视频文件] --> B[video_scene_splitter.py]
    B --> C[场景片段 + clips_info.json]
    
    D[标注文件] --> E[concept_database.py]
    E --> F[概念数据库 + 帧/片段]
    
    F --> G[concept_desc.py]
    G --> H[生成 retrieval_description]
    
    C --> I[clip_memory.py]
    H --> I
    
    I --> J[VideoQAInference]
    J --> K[VLM 响应]
    
    style A fill:#e1f5fe
    style K fill:#c8e6c9
```

---

## 当前检索机制

### 1. 概念数据库（[`concept_database.py`](concept_database.py)）

**用途**：存储和管理从标注文件中提取的概念。

**概念结构**：
```python
{
    "concept_name": str,          # 用户定义的概念名称
    "description": str,           # 原始问题/标注
    "frame_path": str,            # 提取的帧或片段路径
    "concept_type": "frame" | "clip",  # 概念类型
    "timestamp": str,             # 帧类型概念的时间戳（HH:MM:SS）
    "start_time": str,            # 片段类型概念的开始时间
    "end_time": str,              # 片段类型概念的结束时间
    "video_path": str,            # 源视频路径
    "retrieval_description": str  # 生成的区分性描述
}
```

**关键方法**：
- [`add_concept()`](concept_database.py:130)：添加概念（帧或片段模式）
- [`query_by_name()`](concept_database.py:215)：按名称查询概念
- [`add_concepts_from_annotation_file()`](concept_database.py:251)：从标注文件批量添加

### 2. 概念描述生成（[`concept_desc.py`](concept_desc.py)）

**用途**：从概念媒体（帧/片段）生成区分性描述。

**两种提示类型**：

**帧级**（[`_build_frame_level_prompt()`](concept_desc.py:13)）：
- 关注**永久/稳定**特征
- 性别、面部特征、发型、体型、年龄
- **避免**：服装、配饰、临时表情、背景

**视频级**（[`_build_video_level_prompt()`](concept_desc.py:46)）：
- 关注**核心运动学/运动模式**
- 核心身体动作、动作序列、涉及的身体部位
- **避免**：身份、外观、背景

### 3. 片段记忆与检索（[`clip_memory.py`](clip_memory.py)）

**用途**：存储视频片段嵌入并执行相似性搜索。

**初始化参数**：
- `use_video_embedding=False`：使用文本描述嵌入
- `use_video_embedding=True`：使用实际视频嵌入

**当前检索流程**：
```python
# 在 VideoQAInference.__init__ 中（video_qa_inference.py:106-114）
for concept in self.concept_db.data['concepts']:
    concept['retrieval_description'] = generate_distinctive_description(...)
    
# 构建检索映射（video_qa_inference.py:121-125）
self.concept_retrieval_map = {
    concept['concept_name']: concept['retrieval_description']
    ...
}

# 在 retrieve_relevant_clips 中（video_qa_inference.py:267-306）
query = extract_question_without_options(question)
query = self.replace_concepts_with_descriptions(query)  # 用描述替换 {Concept}
results = self.clip_memory.search(query, top_k=top_k)   # 基于文本的搜索
```

**ClipMemory.search()**（[`clip_memory.py:310`](clip_memory.py:310)）：
```python
def search(self, query: str, top_k: int = 5):
    query_embedding = self._get_query_embedding(query)  # 始终是文本
    similarity_scores = query_embedding @ self.clip_embeddings.T
    # 返回 top-k 片段
```

---

## 当前场景分割机制

### 视频场景切分器（[`video_scene_splitter.py`](video_scene_splitter.py)）

**使用 PySceneDetect** 配合 `ContentDetector` 进行场景变化检测。

**关键参数**：
| 参数                | 默认值 | 描述                                         |
| ------------------- | ------ | -------------------------------------------- |
| `threshold`         | 27.0   | 场景检测灵敏度（0-255），值越低越敏感        |
| `min_scene_len`     | 15     | 最小场景长度（帧数）                         |
| `min_clip_duration` | 3.0    | 最小片段时长（秒），更短的将被过滤           |
| `max_clip_duration` | 8.0    | 最大片段时长（秒），更长的片段将被进一步切分 |

**算法流程**：
1. 使用 ContentDetector 检测场景变化
2. 过滤短于 `min_clip_duration` 的场景
3. 将长于 `max_clip_duration` 的场景切分为多个片段
4. 如果未检测到场景变化，按 `max_clip_duration` 均匀切分

**输出**：
- 视频片段保存在 `output_clips/{video_name}/`
- JSON 元数据：`{video_name}_clips_info.json`

---

## 改进方案 - 分析与计划

### 改进方案 #1：使用视频嵌入查询进行概念检索

**当前状态**：
- 查询嵌入：始终通过 [`_get_query_embedding()`](clip_memory.py:278) 进行基于文本的嵌入
- 片段嵌入：可以是视频或文本嵌入（通过 `use_video_embedding`）
- 问题：文本描述会丢失视觉信息

**观察发现**：
> "如果一个人带着红帽子，那么文字描述可能会说他是红帽子的人，但是他可能在下一个场景出现的时候带着绿帽子，那文字描述就会失效"

**改进思路**：
> 直接使用概念的视频/帧嵌入作为查询，而非文本描述

**实现方案**：

```mermaid
flowchart TD
    A[概念帧/片段] --> B[获取视频嵌入]
    B --> C[查询嵌入 = 概念嵌入]
    C --> D[在片段嵌入中进行相似性搜索]
    D --> E[检索相关片段]
    
    style B fill:#fff3e0
    style C fill:#fff3e0
```

**需要修改的文件**：

1. **[`video_qa_inference.py`](video_qa_inference.py)**：
   - 修改 [`VideoQAInference.__init__()`](video_qa_inference.py:40) 以存储概念嵌入
   - 添加从帧/片段媒体获取概念嵌入的方法
   - 修改 [`retrieve_relevant_clips()`](video_qa_inference.py:267) 以支持视频嵌入查询

2. **[`clip_memory.py`](clip_memory.py)**：
   - 添加支持视频嵌入查询的方法（不仅限于文本）
   - 可能需要添加类似于 `_get_query_embedding()` 的 [`_get_video_query_embedding()`](clip_memory.py)

**详细修改步骤**：

1. **步骤 1**：在 `VideoQAInference.__init__` 中添加概念嵌入存储
   ```python
   # 与检索描述一起存储概念嵌入
   self.concept_embeddings = {}  # concept_name -> 嵌入向量
   ```

2. **步骤 2**：添加生成概念视频嵌入的方法
   ```python
   def _get_concept_video_embedding(self, concept_info: Dict) -> np.ndarray:
       # 使用嵌入 API 获取视频/图像嵌入
       # 如果 concept_type == 'clip'：使用视频嵌入
       # 如果 concept_type == 'frame'：使用图像嵌入
   ```

3. **步骤 3**：修改 `ClipMemory.search()` 以支持视频查询
   ```python
   def search_with_video_query(self, video_path: str, top_k: int = 5) -> List[Dict]:
       # 获取视频嵌入
       # 计算与所有片段嵌入的相似度
       # 返回 top-k
   ```

4. **步骤 4**：修改 `VideoQAInference.retrieve_relevant_clips()`
   - 添加参数：`use_concept_embedding=False`
   - 启用时，获取概念的视频嵌入并用于搜索

---

### 改进方案 #2：基于嵌入聚类的场景分割

**当前状态**：
- 使用 PySceneDetect ContentDetector 进行场景变化检测
- 基于阈值（视觉差异检测）
- 未检测到场景变化时回退到均匀 8 秒切分
- 问题：可能无法很好地捕捉语义层面的场景边界

**观察发现**：
> "用 PySceneDetect 可能在长镜头下会一直触发 8s 的截断上限"

**改进思路**：
> 使用视频嵌入相似度聚类进行语义场景分割

**实现方案**：

```mermaid
flowchart TD
    A[视频] --> B[提取帧/分块]
    B --> C[计算视频嵌入]
    C --> D[嵌入相似度矩阵]
    D --> E[聚类：寻找切割点]
    E --> F[语义场景片段]
    
    style C fill:#e8f5e9
    style D fill:#e8f5e9
    style E fill:#e8f5e9
```

**需要修改的文件**：

1. **[`video_scene_splitter.py`](video_scene_splitter.py)**：
   - 添加新函数 `split_video_by_embeddings()`
   - 保留现有的 PySceneDetect 方法以兼容
   - 添加参数 `--method`，选项：`scenedetect` | `embedding`

**详细修改步骤**：

1. **步骤 1**：添加计算视频分块嵌入的新函数
   ```python
   def compute_video_chunk_embeddings(video_path: str, chunk_duration: float = 2.0) -> List[np.ndarray]:
       # 将视频切分为小块（如 2 秒）
       # 使用嵌入 API 获取每个分块的嵌入
       # 返回嵌入列表
   ```

2. **步骤 2**：添加基于相似度的切割点检测
   ```python
   def find_scene_cut_points(embeddings: List[np.ndarray], threshold: float = 0.85) -> List[int]:
       # 计算相邻嵌入之间的余弦相似度
       # 当相似度低于阈值时，标记为切割点
       # 返回切割点索引列表
   ```

3. **步骤 3**：添加新的主函数
   ```python
   def split_video_by_embeddings(
       video_path: str,
       output_dir: str,
       chunk_duration: float = 2.0,
       similarity_threshold: float = 0.85,
       min_scene_duration: float = 3.0,
       max_scene_duration: float = 8.0
   ):
       # 计算嵌入
       # 寻找切割点
       # 合并过短的场景
       # 切分过长的场景
       # 生成片段
   ```

4. **步骤 4**：修改 CLI 参数解析
   ```python
   parser.add_argument(
       "--method",
       type=str,
       default="scenedetect",
       choices=["scenedetect", "embedding"],
       help="场景检测方法"
   )
   parser.add_argument(
       "--similarity_threshold",
       type=float,
       default=0.85,
       help="基于嵌入方法的相似度阈值"
   )
   ```

---

## 关键文件参考

| 文件                                                 | 用途          | 关键类/函数                          |
| ---------------------------------------------------- | ------------- | ------------------------------------ |
| [`concept_database.py`](concept_database.py)         | 存储/查询概念 | `ConceptDatabase`                    |
| [`concept_desc.py`](concept_desc.py)                 | 生成描述      | `generate_distinctive_description()` |
| [`clip_memory.py`](clip_memory.py)                   | 片段检索      | `ClipMemory.search()`                |
| [`video_qa_inference.py`](video_qa_inference.py)     | 主推理流程    | `VideoQAInference`                   |
| [`video_scene_splitter.py`](video_scene_splitter.py) | 场景分割      | `split_video_by_scenes()`            |
| [`utils.py`](utils.py)                               | 工具函数      | 各类辅助函数                         |

---

## 服务器基础设施

项目使用 Flask 服务器进行模型推理：

1. **VLM 服务器**（[`server/qwenvl_flask_server.py`](server/qwenvl_flask_server.py)）
   - 处理 VLM 推理用于问答
   - 默认端口：22003

2. **嵌入服务器**（[`server/embedding_server.py`](server/embedding_server.py)）
   - 处理嵌入生成（文本、图像、视频）
   - 默认端口：5000

3. **LLMVA 服务器**（[`server/llava_ov_flask_server.py`](server/llava_ov_flask_server.py)）
   - 备选 VLM（可选）

---

## 重要数据结构

### clips_info.json 结构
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
            "description": "一个人在公园里散步"
        },
        ...
    ]
}
```

### 标注文件结构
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

## 后续实现步骤

### 改进方案 #1（视频嵌入查询）：
1. [ ] 阅读并理解 `server/embedding_server.py` 中的嵌入 API
2. [ ] 修改 `ClipMemory` 以支持视频查询嵌入
3. [ ] 在 `VideoQAInference` 中添加概念嵌入生成
4. [ ] 测试文本和视频两种查询模式的检索效果

### 改进方案 #2（基于嵌入的场景分割）：
1. [ ] 创建新函数 `split_video_by_embeddings()`
2. [ ] 实现分块嵌入计算
3. [ ] 实现基于相似度的切割点检测
4. [ ] 添加新方法的 CLI 参数
5. [ ] 在长镜头视频上进行测试

---

## 待澄清问题

1. 关于改进方案 #1：是完全替换基于文本的检索，还是作为一种备选模式提供？
2. 关于改进方案 #2：嵌入计算使用多长的分块时长？（2秒、5秒等）
3. 关于改进方案 #2：当嵌入方法失败时，是否保留 PySceneDetect 作为回退方案？

---

*PEARL 项目学习笔记*
