# 360° 素材如何筛选可审阅片段（任务 #5）

对于一条连续拍摄的全景视频，值得保留的人物可能只在身后出现几秒，风景也可能静止且无声。建议保留全片均匀采样作为基线，再比较运动、响度或镜头变化能否帮助找回漏掉的片段。所有候选都应能追溯到源时间、观察图和视角。

## 社区方法与适用范围

| 上游提供的能力 | 在 VibeCut 中建议怎样用 | 容易漏掉或误判的情况 |
| --- | --- | --- |
| PySceneDetect 按相邻帧的 HSV 差异找硬切。AdaptiveDetector 用邻近帧的滚动平均作参照，默认阈值 3.0、窗口半宽 2 帧、最低内容差异 15。[检测器文档](https://www.scenedetect.com/docs/latest/api/detectors.html#adaptivedetector) | 在低分辨率全景代理上找候选边界，避免把两个镜头拼成一次观察。先保留默认值，抽查转身处的误切。 | 单镜头内的人物出场可能没有明显画面突变。 |
| Auto-Editor 支持按响度或运动量选区间，官方示例分别使用 6% 和 2%。[示例](https://auto-editor.com/docs/cookbook) · [编辑方法](https://auto-editor.com/ref/edit) | 将两种信号各自列为加密抽样的理由，记录命中时间，再让视觉模型评估画面。 | 转动相机会产生广域运动，风噪会触发响度阈值，安静的远景可能两者都不触发。 |
| Qwen3-VL-8B-Instruct 接受图像与文字，官方也给出了视频输入路径。[模型卡](https://huggingface.co/Qwen/Qwen3-VL-8B-Instruct) | 本地接口发送有编号的透视图，视觉阶段记录主体和可见证据，文字阶段按用户重点从已有图号中选片。 | 离散帧之间的短事件可能完全漏采；视图中心只能给出建议朝向，无法证明主体精确位置。 |

## 360° 候选实验

1. 对同一段源片，保留仓库基线的 12 个均匀时间窗口、每个采样时刻 14 张重叠透视图和每图 768×432 分辨率。FFmpeg 的 `v360` 支持投影和视角变换，采样时间按工程的实际显示 PTS 回溯。跨 ±180° 的相邻视图可同时看见同一主体，统计命中时按源片段去重。[FFmpeg v360](https://ffmpeg.org/ffmpeg-filters.html#v360)
2. 对照实验固定总采样数，试用 8 个均匀样点和 4 个变化峰附近样点；峰值不足时以均匀点补齐。记录从均匀样点撤走的片段，才能发现增加运动镜头后丢了多少静景。这个配比是待测方案，当前 CLI 的 `--samples` 只调整采样数量。
3. 在看模型输出前冻结至少 3 条素材、12 个窗口的人工标签，分别以人物优先和风景优先运行。每组报告“符合重点的返回窗口数 / 返回窗口总数”、漏检窗口和不确定项；空结果单列。按仓库 AC2，每组相关率均须达到 80%。另记每组分子、分母，便于判断小样本误差。

## RTX 4090 24 GB 本机起步配置

现有模型的质量基线使用已安装的 **Qwen3.8-27B UD Q4_K_XL**。这张 4090 报告总显存 24,564 MiB。在 16,384 token 上下文下，LM Studio 对 Q4_K_XL 与已装 Q5_K_XL 的加载估算分别为 21.45 GiB 和 24.01 GiB。后者已超过卡上报告总量；前者仍须为桌面和图像推理留出余量。以 `lms ls` 核对模型键，使用 `lms load <模型键> --context-length 16384 --estimate-only` 可复查加载估算。[LM Studio 加载参数](https://lmstudio.ai/docs/cli/local-models/load)

历史上一次本机运行以 8 图和 6 图分批观察，随后执行文字选片，共耗时 234.9 秒。在显存足够、所选模型已完整加载到 GPU 的条件下，可先测 3 个均匀样点，保留每批至多 8 图，以 900 秒作为模型累计预算。样点数、修复请求和输出长度都会改变耗时，单次记录不能外推为全片速度。

```powershell
.venv/Scripts/python.exe -m vibecut.cli analyze ./project ./canonical.mp4 --projection equirect --focus "人物优先" --endpoint http://127.0.0.1:1234 --model qwen3.8-27b@q4_k_xl --samples 3 --images-per-request 8 --model-budget 900 --out ./analysis-q4.json
```

先用合成方位标记检查背面、极区和接缝视图，再记录有效样点、每批图数、截断或 OOM、端到端耗时与峰值显存。若视觉阶段显存不足，试将每批图数降至 4，重新计算请求数和累计时间预算。若选择阶段上下文不足，先减少样点再比较。历史耗时与加载估算均未测出语义相关率。

**可选轻量对照**。LM Studio 团队另发布了 Qwen3-VL-8B-Instruct GGUF，Q4_K_M、Q6_K、Q8_0 权重分别为 5.03、6.73、8.71 GB，配套 F16 视觉投影文件为 1.16 GB。若另行部署，可先比较 8B Q4_K_M 与本机 27B 的同批图片、同输出预算表现；记录漏检、延迟与峰值显存。本次没有安装或测试该 8B 模型。[量化模型卡](https://huggingface.co/lmstudio-community/Qwen3-VL-8B-Instruct-GGUF) · [文件清单](https://huggingface.co/lmstudio-community/Qwen3-VL-8B-Instruct-GGUF/tree/main)

### 全 GPU 驻留与 MoE 选择

本次空载 LM Studio 实例清单为空，显卡可用 19,447 MiB（18.99 GiB）。以实际可用显存决定配置。已装 27B Q4 在 `--gpu max` 下，4,096 与 8,192 上下文的加载估算分别为 19.92 与 20.43 GiB，均超过这次余量。80% GPU 卸载能降低显存需求，同时也要在系统内存保留部分权重，与本机优先全 GPU 的目标不符。显存紧张时优先选占用更小的视觉模型。已启动模型后，同源同配置的观察缓存可用于比较不同选片重点。[LM Studio 估算命令](https://lmstudio.ai/docs/cli/local-models/load)

| 视觉模型 | Q4_K_M 权重 + 视觉投影文件 | 本机用途 |
| --- | --- | --- |
| Qwen3-VL-8B-Instruct | 5.03 + 1.16 GB，约 5.77 GiB | 显存余量最大的候选，适合先测试多图观察与中文选片。[量化文件](https://huggingface.co/lmstudio-community/Qwen3-VL-8B-Instruct-GGUF/tree/main) |
| Gemma 4 26B-A4B-it | 16.8 + 1.19 GB，约 16.75 GiB | 优先比较的视觉 MoE。每 token 激活约 3.8B 参数。按当前显存与文件大小的差额约 2.24 GiB，还须容纳 KV 缓存、图像计算和运行时缓冲。[Google 模型卡](https://huggingface.co/google/gemma-4-26B-A4B-it) · [量化文件](https://huggingface.co/lmstudio-community/gemma-4-26B-A4B-it-GGUF/tree/main) |
| Qwen3-VL-30B-A3B-Instruct | 18.6 + 1.08 GB，约 18.33 GiB | 文件体积与现有余量已很接近。当前优先级低于 Gemma 4 和 8B。[Qwen 模型卡](https://huggingface.co/Qwen/Qwen3-VL-30B-A3B-Instruct) · [量化文件](https://huggingface.co/lmstudio-community/Qwen3-VL-30B-A3B-Instruct-GGUF/tree/main) |

MoE 的稀疏激活可减少逐 token 解码的计算量。全 GPU 驻留仍要考虑所有专家的权重；多图剪辑还要计算视觉编码、提示预填充和 JSON 输出。上表只比较文件体积，三款候选均未在本机安装或计时。

对新模型，建议先用 `lms load <模型键> --gpu max --context-length 8192 --estimate-only`，待估算有余量再加载。第一轮可用 `--samples 1 --images-per-request 4 --max-requests 8 --model-budget 600`，保持 14 个视角，共 4 次观察和 1 次选片（无重试、冷缓存）。通过后再测 3 个样点。与已装基线比较时固定样点、批量及素材，记录冷缓存观察和选片各自耗时、证据命中、独立显存峰值及系统内存增量。出现共享显存增长或吞吐下降时，优先降低每批图片数或改用 8B。

### 本次预处理测量

在同一份 240 帧、192×96 灰度合成输入上，用 12 个时间窗口计算六个方向的亮度、对比度和运动特征。比较旧版整文件读取与新版逐帧读取，每种各跑 5 次，含读取及特征序列化的中位耗时分别为 0.251 秒和 0.109 秒，两份特征 JSON 相等。原始灰度输入每次读取 18 KiB，旧版达到 1,200 帧时会一次读入约 21.1 MiB。该测量不含视频解码、模型推理或渲染。

另用 1,200 帧相同输入、相同特征计算函数，对比整文件读入与逐帧读入。tracemalloc 记录的 Python 分配峰值分别为 22.04 MiB 与 0.94 MiB，输出一致。此数值只覆盖该阶段的 Python 分配，FFmpeg 和模型服务各有独立进程。
