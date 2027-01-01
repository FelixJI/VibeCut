# VibeCut

VibeCut 把单目 equirectangular（360° 全景）SDR MP4 剪成**普通平面视频**。
支持固定视角和动态虚拟相机：探测 → 工程 → 路径/多源顺序剪辑 → 1080p H.264/AAC/BT.709，
不依赖任何 SDK、模型、GPU、Qt 或网络服务，核心包只用 Python 标准库。

## 快速开始

```bash
# Python 3.12 + uv；ffmpeg/ffprobe 需在 PATH，或用环境变量指定：
#   VIBECUT_FFMPEG=C:\tools\ffmpeg\bin\ffmpeg.exe
#   VIBECUT_FFPROBE=C:\tools\ffmpeg\bin\ffprobe.exe
uv sync --frozen             # 安装锁定环境（运行时零第三方依赖，dev 组为 pytest）
uv run vibecut init ./proj   # 建工程（vibecut.project.json, project schema v2, revision 1）
uv run vibecut inspect 输入.mp4 --projection equirect   # 打印 MediaSource 合同
uv run vibecut add-source ./proj 输入.mp4 --projection equirect
uv run vibecut export ./proj 输入.mp4 成片.mp4 --projection equirect --yaw 90 --pitch 0 --hfov 90
```

出口码：`0` 成功；`2` 用法/不支持的源；`3` ffmpeg/ffprobe 缺失；`4` 渲染/验证失败；`5` 冲突（输出已存在/源被改动/工程锁）。

## Windows 桌面编辑器（可选）

在仓库根目录用已装 PySide6 和 Qt Multimedia 的 Python 启动。FFmpeg 和 ffprobe 按上方设置。本机验证使用 Python 3.13.15、PySide6 和 Qt 6.11.2。核心命令和默认测试不加载 Qt。

```powershell
$previous = $env:PYTHONPATH
try {
    $env:PYTHONPATH = (Resolve-Path -LiteralPath .\src).Path
    python -P -B -X utf8 -m vibecut.ui
} finally {
    $env:PYTHONPATH = $previous
}
```

1. **导入**。选择“新建工程”并指定单独的文件夹，新工程为 30 fps。“导入 2:1 全景”接收恒定帧率、BT.709 限幅 SDR 的单目全景。X6 入口需本机可用的 MediaSDKTest、配套模型目录和双轨素材，也可先在相机软件拼接，再导入标准全景。
2. **初剪**。选择素材，在左栏填中文重点、目标秒数和画幅。按当前本地服务填写回环地址及视觉模型实例。点“生成初剪”，从中栏查看阶段、耗时、版本和播放画面。自动取景需要复核。初剪下可用同一分析生成另一画幅，原版保留。
3. **调整**。右栏取消勾选可去掉镜头，用上下移按钮调序，“头”和“尾”填写要裁掉的帧数。暂停并点选画面中的主体，调整水平角、俯仰角和视野后，点“固定本段”或“设关键帧”。窗口段内位置从已保存镜头的第 1 帧起算。选中关键帧并定位到保留区间内的新帧，点“移至当前帧”可移动锁点。运动靠关键帧间插值，点选一次只指定当下方向。点“保存为新预览”后检查结果。
4. **恢复和导出**。从“已保存的版本”切回原剪辑。部分镜头已手工锁定时，可在重新初剪时选择保留它们。可用替代镜头不足时继续保留原版。看完目标版本后点“导出成片”，确认机位并另选新的 MP4 文件名。横版为 1920×1080，竖版为 1080×1920。

首次分析需要本机可用的视觉服务。已有版本可以关掉模型再重剪和导出。原片换盘后用“重连原片”选择内容完全相同的文件。代理损坏时用“重建代理”，下次分析会重新观察这一条原片。若工程同时被修改，先重新载入或重新打开核对。任务执行中可点“取消任务”，待退出后再操作。现有模型服务由用户管理。

Windows 桌面入口在 Qt 能识别软件适配器时，默认用 CPU 解码和显示预览，避免本地模型占用显存时首帧或定位卡住。该选择仅在本次启动生效，不改变 FFmpeg 导出选项。若已设置 `QT_D3D_ADAPTER_INDEX`、`QT_FFMPEG_DECODING_HW_DEVICE_TYPES` 或 `QT_MEDIA_BACKEND`，或 Qt 未找到软件适配器，保留原有播放配置。

在同时装有 pytest 的桌面环境中，可把上面命令的 `-m vibecut.ui` 换成 `-m pytest -q tests/desktop_smoke.py`。这组可选测试使用隐藏的 Windows 窗口、合成全景和本机回环，实际解码预览及成片。真实 X6、人物选片质量和 8K 冷热性能仍需另行验收。

## 一条命令试剪全景

先在本机启动一个兼容的视觉模型服务。用 `uv run vibecut check-model` 查看本机是否有唯一已加载的视觉实例。下例会自动使用这个实例，在默认回环地址把全景原片剪成约 12 秒的竖版预览。服务地址不同可加 `--endpoint`，明确选择实例可加 `--model`。VibeCut 不会自行启动或切换服务。

```bash
uv run vibecut autocut ./trip panorama.mp4 draft.mp4 --projection equirect --focus "风景优先，剪出12秒" --aspect 9:16
```

- `check-model` 只查询模型清单。加 `--json` 可读取每个实例的标识、加载状态和视觉能力。只在接口返回 404 时依次尝试较旧的接口。仅报告 ID 的服务需明确给出 `--model`，这时加载状态和视觉能力仍未确认。已知未加载时须先加载，或明确指定该模型并加 `--allow-jit-load` 授权首次推理按需加载。
- `autocut` 检查原片后先核对模型再制作代理。模型清单检查失败时，修正配置后可重用同一个输出名。推理开始后如果已经留下分析记录，重试请换新文件名。保留同一工程可复用已保存的有效批次。分步 `analyze` 保留原默认模型，服务不可用时仍可查看本地候选。
- 明确指定实例后，响应若自报不同的模型名称，程序会停止本次分析。缓存分别核对回环地址、实例和清单报告的模型键、所选变体与量化名称。首次升级可能需要重新观察，已有有效分析仍可离线重放。服务省略响应模型名时无法核实实际执行者，同一地址下未在清单中显现的后台替换也无法自动识别。
- 试剪进度写入标准错误，`analyze --json` 保留机器输出。管道输出会限制进度总量。与标准输出合并时请持续读取，普通输出会等待接收方。进度管道拥堵或断开时，终端提示和诊断可能不完整，可查看已保存的分析记录。按“实际”时刻数和每批图数核对分母。观察已保存或复用才计入完成批次，纠正回复会消耗一次推理。预算过小时可能改变实际采样。观察与选片缓存可用于续跑，离线重开需要有效的分析记录，预览完成以命令成功和已保存的版本为准。
- 新工程自动登记原片并采用原片帧率。已有工程也可以用，保留工程帧率、历史版本和手工修改。切换终端目录后，用绝对路径指定工程和原片。旧版以相对路径登记的缓存代理仍从工程目录读取。省略 `--aspect` 时生成横版。
- 先保存 `draft.analysis.json`，再制作 `draft.mp4`。这两个名字都必须空闲。命令会报告实际时长、短缺、画幅、帧率和预览版本。改重点或时长时给出新的输出名，继续用同一工程可以复用已缓存的观察。
- 查看镜头、重剪和离线重试时，复制终端示例，在同一目录运行。遇到路径含单引号或终端无法显示的字符时，先把提示中的 `PROJECT`、`ANALYSIS.json`、`PREVIEW.mp4` 换成实际路径。示例里的 `--unique-suffix` 会在预览重名时自动加编号，如 `draft-1.mp4`，保留原预览。编号会跳过已登记的原片、代理和它们需要的目录，即使素材已临时移走。
- 推理失败或没有可用镜头时，检查终端提示及保存的分析记录。若已有可用选片，预览中断、输出冲突或想换画幅时，保留原片和工程，关闭模型后使用下面的命令。多段镜头的顺序和长度也可以用 [`recut` 调整](#从已有预览重剪)。想从不同预览各挑几段时，可用 [`assemble` 混剪](#从多个版本挑镜头混剪)。

**需要短片交代全程？**　在 `autocut` 或 `analyze` 的重点里写“开头、中段、结尾各选一段，剪出12秒”，或加 `--coverage thirds`。首中尾按原片时长分三等份，按镜头里能播放的图像时刻计数。写“四个时刻各选一次，剪出16秒”或加 `--coverage 4` 可指定 2 到 8 个不同时刻。`--coverage auto` 默认识别明确的分布要求，`--coverage focus` 使用常规选片。显式选项优先。保持原重点和推理条件不变时，只切换覆盖方式可复用已有推荐。请换一个新的输出名。

用“只保留湖上黄色帆船的片段，不要热气球”这类具体重点时，VibeCut 会在标准采样的观察中查找直接提到主体的机位。在能保留方向、采样时刻与关键动作时，把不同时刻的画面交给同一次本地选片。描述可能有误，排除词、局部和同框要求只作保守识别。人物优先仍采用人物取景。如果自动识别的重点与意图不符，试用 `--scenery-priority` 或 `--person-priority`。未拍到、没有识别出或不适合剪入的镜头可能导致空稿或时长不足。

想看原片中短暂出现的画面时，可以重复使用 `--at`。例如 `vibecut autocut trip pano.mp4 marked.mp4 --projection equirect --focus "找白色方块，剪出2秒" --at 00:49.4`。也可以在 `analyze` 中使用。时刻从原片第一张显示帧算起，支持非负秒数、分数秒、`分:秒` 或 `时:分:秒`，不含原片结束时刻。落在同一帧的标记只占一个采样位置。程序优先观察这些帧，用其余位置覆盖全片。实际时刻数受 `--samples`、可显示帧数及请求预算限制。不同帧超出容量时，减少标记或提高采样与请求预算。

命令行列出实际帧的时间、已观察方向数和选片是否引用了它。分析记录的 `metering.budget.marked_times` 保存精确时间。标记没有保证入选。模型没选中，或只分析了部分方向时，请先查看结果和预算再决定是否重试。

镜头只从已推荐且有图像证据的窗口分配。一个镜头或一条推荐最多计一次。终端和分析文件的 `diagnostics` 会分别报告覆盖数和缺口。凑够 12 秒也可能只覆盖 2/3。模型漏选、低置信度、邻近镜头重叠、人物构图或时长限制都会影响结果。程序不会为此额外请求补选，也不保证每段等长或目标始终可见。

```bash
# 用同一选片制作横版预览
uv run vibecut render-sequence ./trip draft.analysis.json wide.mp4 --from-analysis --preview
# 查找竖版预览的版本号。确认机位后，把下方示例编号换成该版本号再导出
uv run vibecut shots ./trip
uv run vibecut recut ./trip 8d46f21a final.mp4 --accept-derived
```

## 原片改名或换盘后继续剪

```bash
# 查看登记的原片位置和完整编号
uv run vibecut relink ./trip
# 用上一步的原片编号和新文件位置替换示例
uv run vibecut relink ./trip v1:0123456789abcdef "./新目录/全景 副本.mp4"
```

重连会读取完整文件核对内容，只修改指定原片在工程里的位置。旧路径仍在时也可以使用。重复指定同一位置会重新核对，无需再次保存。文件清单只显示路径是否存在。X6 工程请指定登记的全景母版副本，原始相机文件、代理和重新编码的影片都不能代替它。

重连成功后可直接用已有版本离线重剪或换画幅，原片、代理、分析和镜头历史保持原样。自动机位仍需预览确认。旧盘暂时离线时，可逐一重连其中的素材。若在保存时重新插卡，或离线素材所在目录有文件增删、改名，重连可能停止。等目录稳定后，用同一命令重试。

更换原片位置时请选独立文件。若新位置有多个硬链接，请将文件复制到新名称后再重连，以免换盘后两个来源指向同一文件。请直接使用独立的工程文件。工程文件有符号链接别名时，请使用原文件。工程文件有多个硬链接时，请先保存独立副本，避免新位置只写入其中一个文件名。

## 分步分析与导出横竖短片

先启动一个本地视觉模型服务。下例使用默认回环地址和模型，其他兼容服务请给 `analyze` 传入 `--endpoint` 与 `--model`。先登记同一份标准全景原片。已有工程和素材时可跳过前两步。

```bash
uv run vibecut init ./rough
uv run vibecut add-source ./rough pano.mp4 --projection equirect
uv run vibecut analyze ./rough pano.mp4 --projection equirect --focus "风景优先，剪出20秒" --out draft.json
uv run vibecut render-sequence ./rough draft.json wide.mp4 --from-analysis --preview
uv run vibecut render-sequence ./rough draft.json tall.mp4 --from-analysis --aspect 9:16 --preview
# 看过竖版预览并确认自动镜头后，再输出 1080×1920 成片
uv run vibecut render-sequence ./rough draft.json final.mp4 --from-analysis --aspect 9:16 --accept-derived
```

只分析一次。保存好原片、工程和分析文件，关闭模型后也能换画幅和重渲染。默认横版 16:9，预览 640×360，成片 1920×1080。竖版 9:16 交换宽高。每段用一个固定机位，段间直接切镜。原片有音轨时保留相同时间窗口的声音。

分析文件可使用 `autocut` 保存的记录或标准 `analyze --out`（v2）。工程必须登记对应原片，单独运行 `analyze` 不会登记素材。每段只取原区间内的源画面，按工程帧率生成完整帧。自动选段会在有证据的窗口内调整切点，尽量让选中的画面落在完整输出帧上。例如 1 fps 原片第 2 秒的高光，可以从第 2 秒开始剪出 1 秒。新分析中同一镜头有多张依据图时，会记录决定选中该镜头的主图（`anchor_img_id`）。切换帧率后仍须显示主图，不能只留下其他画面。旧分析没有主图标记，沿用原有证据校验。重放已保存的分析时，切点只能向内调整，每端最多一个输出帧。无法保留图像证据时会停止导出。若命令提示 `--source-fps`，整条时间线都可按已登记原片的帧率重试，无需重新分析或修改工程默认帧率。两种帧率均无法表示时，请检查目标时长和选段范围，重新分析。预览和成片请使用相同的帧率选项。命令会显示实际时长和目标差额。`short` 表示选中的素材不够长，`partial` 表示分析不完整。有有效镜头和对应证据时可以先预览，不循环补时。空计划、异常结果、定制采样及证据不匹配的文件不能渲染。新序列独立保存，保留已有手动编辑。普通序列 JSON 仍使用自身的画幅和帧率，不带 `--from-analysis`、`--aspect` 或 `--source-fps`。

### 竖版里看不到横版的主体

先检查竖版预览。横版两侧的景物在竖版中可能被裁掉。用同一份选片换个构图，无需再次推理，也不会修改原版本。

```bash
# 侧边有持续运动时，尝试给运动方向留白
uv run vibecut render-sequence ./rough draft.json motion.mp4 --from-analysis --aspect 9:16 --portrait-framing motion --preview
# 使用预览输出的版本号替换示例编号，确认后直接沿用该版机位
uv run vibecut recut ./rough 8d46f21a confirmed.mp4 --accept-derived
```

`autocut` 和 `render-sequence --from-analysis` 新建 9:16 草稿时可选以下 `--portrait-framing` 设置。切换为横版时去掉该选项。

| 设置 | 如何取景 |
| --- | --- |
| `auto`（默认） | 保留原中心。只有预览和成片尺寸的原竖版在整段都没有可见细节，且侧边有一个持续、位置稳定的区域时，才转向该区域。 |
| `center` | 固定在原视图中心，复用旧版竖屏裁切。希望跳过本地构图检测时用这个选项。 |
| `wide` | 保留所选横版的水平视野。会看到更多上下景物，主体可能变小，边缘拉伸更明显。 |
| `motion` | 先按 `auto` 判断。若自动转向侧边，原中心可能移出画面。若未转向且局部运动始终在同一侧，再尝试偏移并扩大视野，此时保留原构图的方向范围。细小主体可能变得不明显。 |

检测只读取已选时段的原片画面，需要额外解码。每段小图最多 64 MiB，过长或过短的镜头保留中心构图。命令会逐段说明取景依据和角度。运动也可能来自背景，镜头不会跟随主体，请检查整段再确认。若想直接使用看过的机位，选用 `recut` 和预览版本号。重剪和已有序列不会重新判定取景。

## 从已观察的画面中补选镜头

同一次试剪可能看到了两次帆船，却只剪进了气球。保留原片、工程和 `autocut` 或 `analyze` 的标准分析文件，关闭模型也能查看和补选已有画面。一份没有自动入选镜头的记录只要保留了可用的观察，也可以试用。

```bash
uv run vibecut observations ./trip draft.analysis.json --find 帆船
uv run vibecut observations ./trip draft.analysis.json
# 从自己的清单复制完整编号。示例依次选两段不同时间的帆船，中间插入气球。
uv run vibecut render-sequence ./trip draft.analysis.json extra.mp4 --pick s00.eq+150 4 --pick s03.p+180 4 --pick s02.eq-150 4 --aspect 9:16 --preview
uv run vibecut shots ./trip
```

清单按原片时间列出画面编号、从 0 开始的原片帧号、方向和初剪是否引用过这张图。`--find` 在主体和描述中查找文字。模型可能看错或漏写，请核对预览。

清单末尾会尽量给出第一项的预览示例。默认取 4 秒，原片较短时最多取全片。若 4 秒不足一帧，示例可按原片帧率取一帧。

每个 `--pick` 后跟编号和正秒数，秒数可用小数或分数。按参数顺序取景，时长向下取整到完整输出帧。靠近开头或结尾时向片内移动窗口，仍保留所选画面。帧率无法保留该帧时按提示调整长度或用 `--source-fps`。默认横版。竖版保持所选中心方向，可省略取景选项或明确指定 `--portrait-framing center`。

原始选片和手工版本保留。补选生成的版本可以用 `recut` 重剪，也可以用 `assemble` 与其它兼容版本拼接。确认机位后再用 `--accept-derived` 导出成片。

## 从已有预览重剪

用 `shots` 列出保存的版本，最近的任务排在前面。加上任务编号可以查看每个镜头的编号、输出帧、原片时间和起始机位。编号可以用完整值或唯一的前缀，前缀至少 8 位。下面两个编号需要换成你自己的。

```bash
uv run vibecut shots ./rough
uv run vibecut shots ./rough 8d46f21a
# 先放原镜头 3，再放原镜头 1，去掉其余镜头。裁去原镜头 1 开头的 5 帧。
uv run vibecut recut ./rough 8d46f21a edit.mp4 --keep 3 1 --trim 1 5 0 --preview
# 查看新预览。确认自动机位后，用上条命令返回的新任务编号导出。
uv run vibecut recut ./rough c74b053e edit-final.mp4 --accept-derived
# 仍可从初版重新输出
uv run vibecut recut ./rough 8d46f21a original.mp4 --preview
```

- 每次重剪只需工程和对应原片，无需重跑分析、启动模型或准备分析 JSON。画幅、帧率、声音开关和未指定修改的机位均沿用选中的版本。
- `--keep` 按给定顺序保留镜头，省略时保留全部。镜头编号从 1 开始，以本次选中的版本为准。重排后仍按原编号指定裁剪。
- `--trim 镜头编号 开头帧数 结尾帧数` 按该版本的**输出帧**向内裁剪。比如在 30 fps 预览中，`--trim 3 0 15` 会去掉第 3 段末尾半秒。每段至少保留一帧。可为不同镜头多次指定 `--trim`。
- 每次输出都保留独立版本。旧任务内嵌的跟踪报告随原版本保留，重剪版不会沿用旧统计。独立的跟踪草稿请保留原文件。

**镜头太多，提示文件名过长怎么办？**　先用 `shots` 查找已保存的失败版本，再按上面的 `recut` 示例生成预览。保留全部镜头时省略 `--keep`。系统因命令过长而拒绝启动时，程序会把滤镜指令写到本次渲染的临时目录，再启动 FFmpeg。本机在 FFmpeg 9.0.2 验证了 `-/filter_complex`。只有工具明确报告不认识该选项，才尝试旧语法 `-filter_complex_script`。旧版工具的实际编码能力取决于本机安装的构建。素材路径仍要逐段传入。如果路径总长也超过系统限制，可以加 `--cpu` 减少额外参数，仍失败时用 `--keep` 分段导出。已有输出不会被覆盖。如果提示临时文件已变动，程序会保留无法确认归属的文件。检查输出目录后可以按原名重试。

在 Linux 上，长命令重试需要输出盘支持匿名临时文件（`O_TMPFILE`）和硬链接，并允许通过 `/dev/fd` 与 `/proc` 访问文件描述符。编码期间预留的 `.partial` 始终为空。视频通过探测和完整解码后才会取得成片名称。若系统或输出盘不支持，可更换目录或用 `recut --keep` 分段导出。

**手动改向与关键帧**

先从 `shots` 选择一个版本。下面的第一条命令把第 1 段固定在左侧 90°，第二条从同一原版试剪一个跨接缝的转动。示例中的镜头至少 50 帧。用新版本号查看和确认选中的效果。

```bash
uv run vibecut recut ./rough 8d46f21a still.mp4 --view 1 -90 0 75 --preview
uv run vibecut recut ./rough 8d46f21a pan.mp4 --keyframe 1 0 168 0 80 --keyframe 1 49 -168 0 80 --preview
uv run vibecut shots ./rough c74b053e --keys 1
uv run vibecut recut ./rough c74b053e pan-final.mp4 --accept-derived
```

- 三个角度依次为水平角（−180° 到 180°，向右为正）、俯仰角（−90° 到 90°，向上为正）和水平视野（大于 0° 且小于 180°）。视野太接近极值、工具无法准确表达时会提示重选。沿用指定时刻的滚转角。
- `--view` 用固定机位替换该段整条路径，包含原有跳切。用 `--keyframe` 可逐个添加或更新手工关键帧，保留未改的手工键和跳切。两种方式不能用于同一镜头。镜头沿用原编号，帧号从该段本次裁剪后保留的第 0 帧算起。
- 移动已保存的手工键可用 `--move-keyframe 1 12 20`，把第 1 段的第 12 帧机位移到第 20 帧。两个帧号都按本次裁剪后的段内位置计算。只能移到空帧，不能移动或跨过跳切，也不能与同一帧的角度修改冲突。
- 在自动镜头上首次设置关键帧时，新机位替换自动路径。首个键前和末个键后保持角度，转动沿短弧插值，跨接缝时无需绕远路。程序不会自动跟踪目标。`--keys` 列出保留区间的首末画面、关键帧和跳切。旧路径的帧间键以分数显示，新增键使用整数帧。
- 机位锁定后仍用原镜头的取帧规则，重排、裁剪和重开均保留。来自自动选段的版本仍需看过预览并加 `--accept-derived` 才能导出成片。要撤回编辑，从原版本重新剪即可。

**中止与重试**　在命令行渲染时按 Ctrl+C，程序会等待正在运行的工具退出。尚未提交的输出会取消，可以用原文件名重试。已提交的文件会保留，即使正在复制预览缓存。用 `vibecut shots 工程目录` 查看序列版本的状态和实际文件名，包括自动添加的后缀。静态导出也会保留已提交的文件。若终端编码无法显示某个字符，命令行会转义该字符，文件和工程仍保留原名。

若终端管道提前关闭，或保存工程时失败，命令可能返回 4。错误输出中的 `output committed` 表示视频已写入，请先检查所列路径。若错误输出也已关闭，用 `shots` 核实序列版本。工程保存失败时，新状态可能没有记入工程。

**升级后请先重看旧预览。** 旧版手工机位可能少一帧，拼接时下一段的首帧还可能提早出现。第一次用新版重剪旧的手工或多段序列时，会根据原片和已保存的时间重新生成画面，保留旧文件和旧缓存。建议先用上面的 `original.mp4` 命令重新预览，再按新版画面数帧。手工镜头按近邻换帧率，自动镜头保留选片证据的取帧规则。原始取帧区间内没有可用源帧时会报错。

**保存格式**　首次实际裁帧时使用序列格式 v2，记录原始取帧区间。自动片段手工改向，或补齐机位首尾时，序列使用 v3。每段显式记录选段来源 `selection_origin` 与首尾补位标志 `held_edges`，区分手工关键帧和为播放补齐的机位。旧版程序无法打开含不支持版本的工程。需与旧版协作时请先另存工程副本。

v1 仍支持缺省的 `audio` 和 `track-subject` 附带的 `tracking`。素材编号必须是非空字符串。硬切列表 `cuts` 可省略，省略时按连续转动处理。序列、镜头、绑定路径、相机关键帧和跟踪报告请使用对应版本的标准字段。重开会拒绝错放、改名或多余的字段，以免取错帧或丢失硬切。

### 从多个版本挑镜头混剪

假设同一个工程里有两版试剪，一版选了帆船，另一版选了热气球。先用 `shots` 核对两个版本各自的镜头编号，再按播放顺序写下每个 `--take 版本号 镜头编号`。下面的预览依次播放帆船版的第 2 段、气球版的第 1 段、帆船版的第 3 段。

```bash
uv run vibecut shots ./rough 8d46f21a
uv run vibecut shots ./rough eb45ad70
uv run vibecut assemble ./rough mix.mp4 --take 8d46f21a 2 --take eb45ad70 1 --take 8d46f21a 3 --preview
# 用刚输出的混剪版本号替换下面的编号，将新第 2 段的开头裁掉 5 帧
uv run vibecut recut ./rough b709fc45 shorter.mp4 --trim 2 5 0 --preview
```

- 可以重复选同一镜头。每段沿用原本的取帧、方向、关键帧和剪切点。旧版保留，无需模型或分析文件。
- 版本的画幅和输出帧率须相同。原片的帧率可以不同。可用 `shots` 核对画幅、帧率和声音设置。
- 混用静音版和保声版时，加 `--mute` 让整片静音。需要声音时，请先改选保声版本。保声版本里没有音轨的片段仍然无声。
- 查看预览后，可用 `recut` 和该次预览的版本号导出成片。含自动选段或自动机位时仍需明确加 `--accept-derived`。

## 时间与几何合同（v1，已冻结）

- 所有源时间/输出时间用 `Fraction` 精确有理数；序列化为 `"num/den"`。
- **source-relative 时间 0 = 源首个显示帧**（`start_pts * time_base`）；音频与视频按同一**绝对容器时间线**裁切；调用 FFmpeg 时先减去容器起点，将绝对窗口换成 demuxer 的 seek 时间。
- 真 VFR（真实包 PTS 不均匀，或与声明帧率矛盾）在探测阶段 fail-fast 拒绝，绝不按 frame_index 猜测。
- canonical 全景语义：yaw 0 = equirect 中心列，**正 yaw 向右**，**正 pitch 向上**，正 roll = 相机顺时针滚转；**水平 FOV** 为合同 FOV，垂直 FOV 由画幅推导（`tan(v/2)=tan(h/2)·高/宽`）。FFmpeg `v360` 的符号约定与 canonical 一致（映射为恒等）。
- 手工锁定（用户显式给的 yaw/pitch/roll/FOV）永远优先于任何自动推导值。

## 版本化合同对象（`vibecut.core.contracts`，schema **v2**，随本 PR 冻结）

`MediaSource`（稳定 `source_id` = 内容指纹前缀、路径、投影、稳定化 provenance（"none" 或 "insta360-flowstate"）、色彩 primaries/transfer/matrix/range/bit depth（显式 bt709/tv/8bit 或 10bit SDR）、start PTS/time_base/fps 有理数、音频流、VFR 标记）、`NormalizedAsset`（规范资产/代理 + `TimeMap` 时间映射 + 稳定化 provenance）、`EditPlan`（source-relative 入出点 + manual cut 锁定标志、工程帧率、`CameraPath`）、`CameraPath`（provenance="user"/"derived"：手工锁定值优先，静态导出仅接受 "user"，自动序列成片需显式确认）、`JobEvent`（job_id + project_revision）。

帧时序验证（v2 纠偏）：CFR 由视频流真实包 PTS 的均匀间隔验证；`r_frame_rate==avg_frame_rate` 不再作为充分条件（存在同均值真 VFR 夹具回归），PTS 非均匀或与 avg 帧率矛盾均拒绝；首个显示帧 PTS 取自实际包，不盲信 `stream.start_pts`。投影检测（v2 纠偏）仅信任结构化标记（流 side_data `projection` / `ProjectionType` 标签）或显式声明；自由文本/文件名永不参与，立体布局与矛盾标记直接拒绝。

### 内容指纹的生产者/消费者与失败处理（任务 #2 明确契约，无默认扩散）

- **生产者**：`media.probe.probe_source` 对源文件字节做 SHA-256，存入 `MediaSource.content_fingerprint`。
- **消费者**：① `core.cache` 以指纹入键 —— 同名不同内容立即失效缓存；② `render.static` 在每次渲染前后复核源哈希，变动即中止且不提交产物。
- **失败处理**：文件不可读 → `ProbeError`（不产出 MediaSource、不写缓存）；渲染中源变化 → `SourceChangedError`（删除临时产物，不发成功事件）。
- 不做任何下载/交付哈希。

## 持久化与作业

- 工程文件 `vibecut.project.json`：schema/revision，写临时文件 → fsync → 同目录 `os.replace` 原子替换；中断只留下 `*.tmp-*`，最后一版完整工程永远可读。
- 同工程跨进程独占锁（`vibecut.project.json.lock`，msvcrt/flock）；CLI 导入/代理和导出从探测开始一直持锁到最后保存，第二个作业立即拒绝。保存复用当前作业的锁，锁内复核 on-disk revision，迟到写入者被 `StaleRevisionError` 拒绝。
- 导出的 `EditPlan` 在渲染前存入工程，包含入出点、帧率和人工视角，重新 `Project.load` 后可直接再次渲染。素材内容在已导入路径发生变化会拒绝；MVP 不隐式迁移同内容的路径引用，需使用原路径或新建工程。
- `JobEvent` 带 job_id/revision；迟到事件不能覆盖新版本；`succeeded` 只在“产物探测验证通过 + 无覆盖提交”之后发布。
- 缓存（`.vibecut-cache/`）按**源内容 + 工具构建 + 流水线配置 + 色彩合同**为键，绝不绑定 edit revision；改剪辑版本不会清掉规范母版（proxy）。代理在冷/热缓存路径均核对源内容与取消；命中还检查媒体合同并完整解码。使用唯一 payload + 原子替换 manifest 同时发布元数据与 payload 引用，失败保留上一完整条目。崩溃可能留下不可命中的临时或未引用 payload；旧 payload 保留供已打开的读者使用，MVP 尚无缓存垃圾回收。

## 有界进程管理

`core.proc.run_bounded`：argv 直传（绝不经 shell）；总超时 + 可取消事件；stdout/stderr 并发排空到有界尾部缓冲；等待**真实进程退出**；后代持有管道不无限等待（有界 join，`pipes_drained=False` 如实上报）；Windows 用专用 Job Object（KILL_ON_JOB_CLOSE）只终止自家进程树，绝不按进程名杀进程。

## 支持范围（MVP 边界）

- 仅单目 equirect **显式标记 BT.709 / tv-range / 8bit 或 10bit SDR** 的 MP4/MOV，H.264/HEVC；10bit 在 FFmpeg 像素处理中真实转换为 yuv420p 8bit，代理合同同样记录实际 8bit。未知/未标记色彩、非 bt709、全范围（pc/jpeg）、12/16bit、HDR/HLG/PQ/Log/Dolby 一律提前拒绝；真 VFR、非 2:1、未知投影（未声明）、立体/双鱼眼标记、矛盾元数据、多视频流、不可剪音轨同样提前拒绝。
- 取景使用播放器的显示方向。支持无变换、旋转 180°、水平或垂直镜像的固定显示矩阵。先在全景上应用方向，再投影到平面。旧工程可以直接重开，涉及这些变换的旧动态预览会重新生成，原文件与保存的镜头保留。
- 不支持非方形像素、容器声明的显示裁切、交换宽高、斜转、位移、缩放或随时间变化的方向。即使裁切后的画面仍是 2:1，也会丢掉一部分球面。请保留完整全景，并使用能报告裁切信息的同版本 FFmpeg 和 ffprobe。
- 编码器可以在右侧和底部补齐到编码单元边界。若起始画面有左侧或顶部裁切，或裁掉了整个编码单元，请重新导出。补齐超过下一条 16 像素边界且仍可能合法时，程序会用 FFmpeg 的 `trace_headers` 读取开头的序列参数。H.264 每个编码行可能高 16 或 32 像素，逐行画面也可能需要按 32 像素补齐。HEVC 编码树单元的边长可以是 16、32 或 64 像素。只看文件无法区分正常补齐和恰好落在补齐范围内的右、下裁切。
- 导入与重开渲染时会检查视频流和起始包可读到的方向信息。若剪过的 MP4 需要从剪辑点之前的关键帧开始解码，会单独检查实际使用的起始视频包，跳过已完全剪掉的片段。播放起点和声音仍按剪辑后的时间线计算。无法确认起始画面时会提示更换开头可解码的文件。若只在画面内声明变换、声明重复或相互冲突，请先用原设备软件导出方向固定的 2:1 全景。代理和母版也会核对显示方向和像素比例。若开头几个视频包都只用于解码，会单独检查第一个包，并核实之后的实际显示时间。预览和成片必须能验证显示画面才会交付。只检查开头无法判断中途变化，也无法还原旧观察生成时代理的历史状态。
- 重开分析或跟踪时，程序会核对代理的制作记录、原片、尺寸和显示方向。若只是读取中断或超时，请先检查磁盘并重试。
- 若代理丢失、损坏或画面与原片不符，先确认原片仍在，再运行 `vibecut rebuild-proxy PROJECT SOURCE_ID`。把两个参数换成工程路径和错误提示中的完整原片编号。此命令不访问模型，只重建指定原片的代理。已有制作记录或已登记的代理丢失时，普通登记和跟踪会停下并提示重建，以免沿用旧画面的观察。确认成功后再分析，首次会重新观察这份原片，后续可以复用新结果。跟踪也会读取新的代理。
- 旧代理和分析记录会保留并继续占用空间，其它原片的缓存、已存版本和手工机位保持不变。直接打开旧分析仍会看到旧结果。请用新文件名保存重新分析的结果。
- 无音频不失败（输出无音轨）；有音频转 AAC 192k，输出移除全部 spherical metadata 并带 faststart。
- 源与既有成片**永不覆盖**：目标冲突失败（`--unique-suffix` 另建唯一输出）。

## 测试与 CI

```bash
uv run pytest          # 全部测试：纯核心 + 真实 ffmpeg 合成夹具（无 ffmpeg 自动跳过媒体测试）
```

合成夹具由测试内生成（方向标记全景图、luma 阶跃视频、正弦音轨经 stdin 喂给 ffmpeg），不读取任何用户素材。
CI（`.github/workflows/ci.yml`）：从 Ubuntu 官方软件包安装 ffmpeg 并打印真实版本，不依赖 runner 预装；`permissions: contents: read`，无 secret、无发布、无 `pull_request_target`、无模型下载，仅 CPU 合成测试。

## 布局

```
src/vibecut/core/     contracts(合同)/geometry(几何)/project(工程)/jobs/cache/proc(进程)
src/vibecut/media/    ffmpeg(工具发现)/probe(探测+产物验证)/proxy(规范代理)
src/vibecut/render/   static(唯一产物事务)/dynamic(动态相机与序列图)
src/vibecut/cli.py    headless CLI（惰性导入，核心无 ffmpeg 依赖）
tests/                纯核心测试 + ffmpeg 合成媒体测试
```

## 依赖与许可记录（任务 #2）

- Python 3.12：PSF License；本机验证使用 CPython 3.12.12。
- 运行时无第三方 Python 包。开发测试依赖 pytest（MIT）；构建依赖 hatchling（MIT），dev 的精确解析结果在 `uv.lock`，构建后端由隔离构建环境安装。
- FFmpeg/ffprobe 是外部工具。本机实际验证为 9.0.2 essentials build，配置包含 `--enable-gpl --enable-version3`，因此该构建按 GPLv3 分发。CI 使用 Ubuntu 软件包版本并在日志打印真实版本；不同构建的完整 version/configuration 文本参与缓存身份。
- 此处记录依赖许可，不替 VibeCut 项目选择开源许可；本任务不打包或再分发 FFmpeg。

本机验证入口（仓库根目录，已准备 `.venv`，无需重新解析依赖）：

```powershell
$env:PYTHONDONTWRITEBYTECODE = "1"
$env:VIBECUT_REQUIRE_FFMPEG = "1"
.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider
# 与 uv run vibecut 使用相同 CLI 入口：
.venv/Scripts/python.exe -m vibecut.cli --help
```

Windows 产物提交需要目标文件系统支持硬链接且运行环境允许创建硬链接；不满足时明确失败并保留现有文件。受限 AppContainer 可拒绝这一操作；本机媒体验收使用正常 NTFS 进程权限。

## 动态相机与多源剪辑（任务 #4）

旧 `CameraPath` / `EditPlan` schema v2、静态 API 和旧 schema1 工程保持可读。工程保存升级为 project schema2，使旧读取器明确拒绝，而非忽略并丢失 `sequences`；contract schema 仍为 v2。`core.sequence` 独立提供 schema v1：
`BoundCameraPath(asset_id, aspect, camera, cuts, geometry_revision=1)`、`SequenceClip(source_id, cut_in_rel, cut_out_rel, path)` 和 `SequencePlan(clips, project_fps, aspect, audio=True)`。
这里 asset_id 绑定已探测原素材的 source_id（其内容身份已由 #2 指纹合同验证），geometry revision 1 固定绝对 Ry(yaw) Rx(pitch) Rz(roll) 世界参考。

路径键时间仍是源首显示帧起算的 Fraction。路径须覆盖完整片段且所有键位于实际源范围内；键时间严格递增、数值有限、pitch 在 ±90°、水平 FOV 在 (0,180)。yaw 和 roll 沿最短圆弧线性插值；pitch/FOV 线性插值。`cuts` 必须命名非首个现有键；切点之前保持上一键，切点处立即采用新键。片段边界本身也是硬切。每段时长必须是整数个输出帧，避免多段舍入累积；不同源帧率由实际 PTS 校验后的源统一到 project_fps。

横屏路径必须绑定 `16:9`，竖屏路径必须另建并绑定 `9:16`。默认最终尺寸分别为 1920×1080 和 1080×1920；预览分别为 640×360 和 360×640。预览/最终共用同一评估器、绝对源时间、v360 投影与每帧运行时命令（`reset_rot=1,rorder=ypr`）；只降低分辨率和编码质量。每帧命令在 PTS 归零及 fps 统一之后应用。

在工程导入素材后，可以用标准库 API 写入可检查的序列 JSON：

```python
import json
from fractions import Fraction as F
from pathlib import Path
from vibecut.core import CONTRACT_VERSION, CameraPath, CameraView, BoundCameraPath, SequenceClip, SequencePlan
from vibecut.core.project import Project

project = Project.load(Path("proj/vibecut.project.json"))
source = next(iter(project.sources.values()))
camera = CameraPath(CONTRACT_VERSION, ((F(0), CameraView(178)), (F(1), CameraView(-178))))
path = BoundCameraPath(source.source_id, "16:9", camera)
plan = SequencePlan((SequenceClip(source.source_id, F(0), F(1), path),), F(30))
Path("sequence.json").write_text(json.dumps(plan.to_json(), indent=2), encoding="utf-8")
```

```bash
uv run vibecut render-sequence ./proj sequence.json preview.mp4 --preview
uv run vibecut render-sequence ./proj sequence.json final.mp4
# --cpu 禁用 GPU 探测；--unique-suffix 保留既有输出并另取名字
```

序列随 job_id 写入工程可选 `sequences` 字段，持同一项目锁至验证/保存结束。所有来源按同一绝对 PTS 窗口裁切音画；音频统一 48kHz stereo AAC，无音轨的片段补静音，`audio=False` 明确输出无音轨。预览缓存包含不可变 payload，以源内容、工具 build、路径、cut、画幅、质量和色彩入键，命中后仍经 probe 与全部轨道解码验证，最后无覆盖提交；工程 revision 不入键。

默认动态渲染实际生成小型 H.264，分别尝试 NVDEC 解码和 NVENC 编码，记录探测结果及最终 decode/projection/encode 后端。不可用则用 CPU；实际 GPU 作业初始化失败也以**同一裁切和路径**重新 CPU 渲染。v360 始终 CPU；事件记录小样 CPU v360 时间、完整渲染时间与 EOF 解码时间，它们不是 4K 性能承诺。CPU-only CI 不要求显卡。

提交前必须同时通过媒体尺寸/像素格式/帧率/色彩/旋转/轨道检查及全部流 EOF 解码。取消、坏源、缺滤镜、写失败或解码错误均无 succeeded、有效新缓存或部分成片。错误级 stderr 即使 FFmpeg 返回 0 也按失败处理。测试只使用合成方位标记、视频阶跃、音频标记和 10bit SDR 数值斜坡。


## 本机 AI 候选分析（任务 #5）

可选 `analyze` 入口只连接显式配置的回环 HTTP 服务，不需要 SDK；模型不可用时保留人工可审阅候选并报告具体阶段，不把规则结果标为 AI 成功。先在 LM Studio 或其他兼容的本地服务中启动已安装的视觉模型；不会下载模型、修改全局配置或回退云端。

```powershell
.venv/Scripts/python.exe -m vibecut.cli init ./project
.venv/Scripts/python.exe -m vibecut.cli analyze ./project ./canonical.mp4 --projection equirect --focus "人物优先，剪出20秒，排除模糊" --endpoint http://127.0.0.1:1234 --model qwen3.8-27b@q4_k_xl --out ./analysis.json
# --json 同时在 stdout 输出结果；--scenery-priority / --person-priority 可显式指定偏好。
# 已选模型尚未加载时，只有显式 --allow-jit-load 才允许首个推理触发加载。
```

可以在 `--focus` 中明确写出成片总长，例如 `--focus "原片30分钟，每段2秒，剪出12秒"`。这里的目标是 12 秒。`1分30秒`、`一分30秒` 和 `一分半` 都表示 90 秒，`三点五秒` 和 `3秒半` 都表示 3.5 秒。可以直接写 `--focus "每段两秒，剪出十二秒的短片"`。只写原片长度、某个时间点或单段长度时，默认总长为 30 秒。例如，“原片有2小时5分30秒，只剪气球”会按 30 秒准备短片。“1分30秒视频”没有说明是原片，按 90 秒的成片处理。单段长度和排除某时段的文字仍是选片偏好，不能保证逐条执行。

时长说法不明确（如“十几秒”）、有多个冲突目标或想直接控制总秒数时，加 `--target-duration 12`。它优先于描述里的数字，接受 1 到 600 秒。实际镜头不足时会说明短缺。修改时长无需重做可复用的图像观察。

默认全片 12 个均匀区间中各选一个实际显示帧，每个时刻 14 张重叠视图（6 个赤道方向及上下各 4 个极区方向），768×432 JPEG；通常为 24 次观察 + 1 次选片。默认推理硬预算 32 次（含每批至多一次修复），每次至多 8 图、6,000,000 输入字节；观察最多 2,048 输出 token，文字选片（含其至多一次修复）独立最多 4,096 输出 token，单请求总截止时间 300 s；全部模型请求累计预算 900 s。`analyze` 和 `autocut` 都最多发出三次只读清单请求，耗时计入累计预算，次数不占用推理额度。请求数、探测数、修复数、finish_reason、token 预算、输入大小、耗时和有效采样数写入计量。`--samples`、`--max-requests`、`--timeout` 可调整 CLI 预算；预算较小时把可负担采样重新均布全片，为选择保留请求余量，而不是只看前段。达到限制输出有诊断的 partial 结果，不无限重试。

显存吃紧时可用 `--images-per-request 4 --max-requests 50`。每个采样点的 14 张图分 4 批，12 个采样点需 48 次观察。观察无需重试时，剩下 2 次请求可用于选片和修复。观察重试也会消耗这份总预算，耗尽时可能只有观察记录，没有可渲染的选片。仅调小每批图数而保持 32 次请求时，有效采样点会减少。`--images-per-request` 接受 1 到 8，默认 8。`--model-budget` 设置探测和推理的累计时限（正数秒，默认 900），不含本地视频解码时间。灰度预处理在解码完成后从临时文件逐帧读取。

风景或综合重点会在观察后检查同一时刻的不同方向。若当前候选的首尾摘要漏掉了较清晰的视图，会在剩余名额内补入对应镜头，优先兼顾相隔较远的时刻。默认上限仍为 24 个候选，保留原有窗口和编号。所有视图质量相同或没有余量时不增补。新增候选会重新做文字选片，保留原图观察。实际入选仍由模型决定，部分时刻看清目标不能证明整段都能看见。人物优先和显式采样实验保留各自的策略。

对于新补入且只有一次观察的镜头，程序在选片前从原片读取附近的画面。如果同一方向的开头或结尾疑似持续全黑，且中间连续可见细节，程序会逐帧复核整段可疑黑场。仅当覆盖横竖两种成片的视野始终为纯中性黑，且两种预览的共有区域在保留时段内持续可见细节，才向内移切点。另一端只在原片共有区域仍有连续细节时延长，最远到相邻采样点的中线，尽量保留原时长。短闪、暗场、色偏或信号不明确时保留原窗口。调整时按工程帧率核对选片依据能否实际显示。为让最后一次观察完整显示一帧，可能需要从原有时段多留一点时间。不能安全调整时保留原窗口。

用 `--source-fps` 重放保存的分析时，若原片帧率更高，末尾仍可能多显示一帧或几帧黑场。请先检查预览。若第 1 段只需去掉最后一帧，运行 `vibecut recut 工程目录 版本号 新预览.mp4 --trim 1 0 1 --preview`。按这个版本的输出帧率裁剪，保留原分析和原版本，无需重新调用模型。

每次最多检查 10 个局部窗口，单次提取最多 960 帧，含黑场复核在内累计最多 4,800 帧。帧预算不够时保留原窗口。在分析文件的 `metering.cache` 中，`edge_frames_decoded` 统计局部检查从原片实际提取的总帧数，`edge_black_frames` 是其中为复核黑场提取的帧数，均不含定位时解码器的预读。局部检查时，FFmpeg 通过 `fd:` 从程序已打开的文件定位和读取，请使用支持此协议的构建（可用 `ffmpeg -protocols` 查看）。原片复核结果通过分析结束时的源文件校验后才会写入缓存。再次分析可复用局部结果，无需额外的看图请求。这项检查不能识别所有空镜，也不跟踪主体。

**修改剪辑重点或升级后，哪些步骤需要重跑？**　画面观察与剪辑重点无关。原片、分析用的资产和工具、采样视图、模型及推理参数都相同时，只改重点或目标时长可以复用已验证的观察。分析中断后，换一个未占用的输出名在原工程重试，已通过校验的批次也能复用。

观察提示已更新为 `observe-v4-brief-scenes`。模型用简短中文词组描述场景，在主体列表中保留颜色、动作和局部入镜等信息。模型漏填人物构图，或生成的观察、选片中同一字段出现两次，程序会请求纠正，最多一次。当前提示下的缓存如果缺少人物构图，会重新分析受影响的批次。服务返回的模型清单或响应本身有重复字段时，会直接停止。升级后首次重新分析会重算旧提示下的画面观察和旧规则下的选片，可能再次花费较长时间。已保存且仍符合当前校验规则的分析可以直接用 `render-sequence --from-analysis --preview` 重放，无需重新推理。分析文件和视觉缓存的格式版本仍为 v2。

选片只能引用候选窗口内实际观察的 `img_ids`。时间、来源和机位由应用从已验证图像派生，文字阶段不能指定边界框、任意时间或主体的精确位置。输出方向取视图中心。视觉缓存 v2 隔离了旧的毫秒取帧结果，因为无法证明画面与记录时间一致。采样使用真实包 PTS 验证的 CFR，将有理数时间映射到显示帧并去重。规范资产首 PTS 可非零，输入侧 seek 后按保留的真实 PTS 精确取帧。廉价特征另按 `asset_id` 隔离。选片缓存还区分选片提示、算法版本和独立的 token 预算。

`finish_reason=length` 会报告 `output-truncated`，截断或空白内容不能视为成功。AI 草稿保留原工程、手工锁定的选择和既有结果文件。`to_edit_plan` 生成 `derived` 相机路径，导出前仍需用户确认。一个工程从探测到结果提交一直持有独占作业锁，提交前复核 revision。

离线诊断先运行 `tests/test_analysis_transport.py`、`tests/test_analysis_model.py` 和 `tests/test_analysis_service.py`：这些只使用回环假服务与合成素材，不证明真实模型语义准确。未启动/未加载/无视觉能力、结构化输出失败、超时、OOM、取消都有 stage/code；断网运行需已就绪的本地模型。提示和 JPEG 仅发往配置的回环服务，禁止外部重定向；计量不记录提示、图像或模型思维文本。结果 JSON 本身含用户重点与内容描述，应由用户保存在本机。

语义验收 AC2 尚未放行：需先在本机准备至少 3 段源片，冻结至少 12 个候选窗口的人工标签（source_id、准确起止时间、view_id、人物/风景相关性、不确定项），再分别运行人物优先/风景优先并核对两组相关率是否各 ≥80%，同时记录差异、漏检和不确定项。不得根据模型结果反写标签，也不上传用户视频；缺少这组人工数据时只能报告能力与合同测试证据。

## 选片对照实验（任务 #12）

同一来源、画幅、视角、中文重点、模型和请求预算下，比较 12 个均匀样点与 8 个均匀样点加 4 个变化邻域样点。变化线索只用于样点提名。硬切以切后首帧记录，切前和切后各保留显示帧。片长不足 12 帧时，两组选用可用的显示帧。14 个固定视角下，每组最多 168 个独立视图，修复重传计入请求预算。

使用 `vibecut.analysis.sampling.experiment_baseline` 和 `plan_sampling_with_nominations` 生成两组对照计划，再分别传给 `vibecut.analysis.service.analyze(..., sampling_plan=plan)`。计划时间以源首个显示帧起算，帧率取自实际 PTS 验证。两组使用同样的最近样点特征归集。调用方可在两个计划中传入同一组视图尺寸。默认 CLI 继续使用原分析路径。

将相邻显示帧的亮度差（0–100）和可选的音频 RMS 电平（dBFS）交给 `vibecut.analysis.nominations.nominate_changes`，以排序后的 `ChangeNomination` 生成实验组计划。硬切使用前后各最多两个帧差的局部基线，运动取局部峰值，响度只追加一个最强上升点。检测来源和门槛随提名记录。调用方也可以用其他检测器提供变化点，并记录检测方法和参数。

用 `vibecut.analysis.evaluation.compare_rounds` 比较两份同源、同规范资产、同重点的分析结果。视图、模型或请求条件有记录且不同的结果会被拒绝。报告同时标记对照条件是否已核验。在运行选片前冻结事件区间和可见视角。相邻视角或跨 ±180° 接缝的同一事件共用事件 ID。分别记录采到的正例与全部正例、已选正例与已采到正例、相关片段与全部已选片段，并报告无标签片段、空结果和未完成分析。分母为零时保留分子、分母及无可用比率状态。

经画面和时间复核的参考成片可提供正例。对这类输入报告参考镜头覆盖率。成片未选的画面仍缺少标签。GAC2 的人物和风景相关率使用预先冻结的独立语义标签。只使用合成媒体验证代码，实际模型和素材的实验报告只公开脱敏汇总。

### 无提示主角提名（实验 C）

```powershell
uv run vibecut cast-candidates ./verified-images/cast-input.json ./candidates.json --yunet ./models/yunet.onnx --sface ./models/sface.onnx
```

每份清单对应一个工程，使用 `schema_version: 1`。`windows` 包含 `source_id`、`window_id`、`start`、`end`。每条 `images` 包含对应的两个 ID、`time`、相对清单的 `file`，以及 `view`（`view_id`、`yaw_deg`、`pitch_deg`、`h_fov_deg`、`width`、`height`）。时间使用已核验的源显示时间和有理数字符串。同一源的窗口互不重叠，图片时间位于 `[start, end)`。整张图确认只含背景人物时可附 `background: true`。

每位候选至少在两个独立窗口有非背景观察，同一窗口最多计一次。同帧重叠视图同时核对球面方向和人脸特征。同框可保留多人，匹配不确定时记录待确认。输出只含本次候选编号和证据坐标，首次运行需要已有的本机 OpenCV 与两个 ONNX 文件。余弦默认保留 [0.363, 0.50) 拒识区间，可在命令行调整。此区间用于复现合成对照，真实全景需要重新校准。该命令生成独立报告，主角身份与真实全景质量另行验证。

## 单镜头主角跟踪（任务 #6）

先向工程添加源片，再提供首个显示帧上的可信主体框。种子 JSON 包含源相对 `start` 和 `end`（有理数字符串，30 秒以内）。开始时间取已核验的源显示帧，区间长度取整张工程输出帧；结束时间可落在两个源显示帧之间。种子还包含`view`（包含 `view_id`、`yaw_deg`、`pitch_deg`、`h_fov_deg` 的 16:9 透视视图）和 `bbox`（归一化 `[x, y, w, h]`）。如果种子来自观察证据，传入其中的 `asset_id`，以便检查它仍对应当前代理。可传入已有的 `manual_camera` JSON，保留全条人工相机路径并报告冲突。每个硬切后的新镜头使用独立的种子。

```powershell
uv run vibecut track-subject ./proj SOURCE_ID seed.json followed.json --aspect 9:16
uv run vibecut render-sequence ./proj followed.json preview.mp4 --preview
```

`--tracker template` 是默认选项。运行环境已有 OpenCV（如 `opencv-python-headless`）和 NumPy 时，可加 `--tracker optical-flow`，用 CPU 光流跟踪种子框内原有的特征点。光流要求足够多的点通过前后向一致性和位移检查。首次失跟记为 `lost`，之后记为 `needs-seed`。输出的 `tracking.algorithm` 记录使用的后端。

跟踪按已核验的帧 PTS 从固定透视局部取样，默认模板用首个可信框内的纹理做有界匹配。失跟或候选歧义后保持保守取景并标记 `needs_review`，直到另一个有可信种子的镜头。输出同时记录跟踪采样、安全区和角速度。横竖画幅分别生成路径。导出预览后可人工修改相机路径，成片导出自动路径时须显式传入 `--accept-derived`。

## 导入 X6 SDR 原片（任务 #3）

```powershell
uv run vibecut add-x6 ./project ./originals/sample.insv ./project/master.mp4 --sdk-demo D:/sdk/bin/MediaSDKTest.exe
```

使用用户本机已有的 MediaSDKTest 3.1.5 和模型目录。默认查找程序同目录下的 `models`，也可用 `--model-root` 指定。一个带两条视频轨的 X6 INSV 即可。输入须为明确标记的 BT.709/tv SDR，已验证的母版保存到指定输出目录，命令输出精简的 SDK 验证结果。宽度可用 `--master-width` 调整，超过 4096 时请求 HEVC。拼接后用实际 SDK 状态、帧 PTS、解码和音频检查验证母版，再登记工程并生成代理。启用 `--direction-lock` 时必须观察到 SDK 报告已启用。原文件和已有输出受保全检查。

附件模式默认为 `--accessory auto`，由 SDK 根据输入元数据识别；VibeCut 解析 SDK 在 `--log_level verbose` 下输出的 `[accessory] finally choose accessory type: N` 行，把实际类型 `accessory_type`（具体编码 0..20，0 = 裸机）和来源 `accessory_source: sdk-auto` 写进回执。自动模式下该行缺失、SDK 报告未确定（100）、非具体值（-1/越界）或多次报告互相冲突，都不能成功。确定采用裸机模式时可以指定 `--accessory bare`：SDK 不会输出自动识别行，回执记录 `accessory_type: 0, accessory_source: explicit`（明确指定值，不是检测结果）；若 SDK 仍输出了自动识别行，必须与指定值一致。缓存只在回执携带本模式的具体类型证据时复用，旧回执或被改写的类型一律视为未命中重跑。SDK 若在原有显示帧之后附加一帧，VibeCut 仅在该帧通过重复帧检查时去掉对应的视频包并重新验证母版。

工程目录（含 `.vibecut-cache`）不得位于源文件父目录树内，`add-x6` 在获取工程锁之前即拒绝。SDK 启动前先在 stderr 输出一行 `x6 preflight` 预算：母版字节数（冷缓存按帧数/fps/码率估算视频，加 512 kbit/s 音频余量和 1% 容器开销 + 1 MiB；热缓存按缓存中实际母版大小）、缓存盘需求（冷：3×母版估算 + 64 MiB 余量；热：仅 64 MiB 余量；两者都在还需渲染代理时加上代理的临时与发布两份，按 960x480 × 帧数 × 0.2 bit/像素 + 1% + 1 MiB 估算，不含音频）、输出盘需求（母版 + 64 MiB）及每个卷的实际剩余空间；热母版已有经验证的缓存代理时不再计入代理空间，缓存与输出同盘时只按一次合计比较，任一卷实际不足即提前拒绝，不会启动 SDK。`time_hint` 给出按明确假设（SDK 拼接 0.25–2× 实时、代理 5–20× 实时，均为未实测默认值）估算的 SDK + 代理 + 校验 IO 整体耗时区间，仅供排期参考，不作为拒绝依据；真实约束仍是 `--timeout` 总期限，代理也使用全部剩余时限而非固定 300 秒。源指纹、母版探测、缓存和输出复制均按块检查取消与总期限；普通命令的 `probe_source` 未显式传 timeout 时，每个 ffprobe 步骤各自保留 30 秒，指纹哈希只检查取消、不受总上限约束，只有 X6 的显式期限才覆盖整段 IO。
