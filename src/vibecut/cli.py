"""VibeCut CLI.

Commands:
  init        create a project directory
  inspect     probe a source and print its MediaSource contract
  add-source  ingest a probed source into a project (fingerprint baseline)
  relink      list sources or reconnect a relocated copy
  export      run the static fixed-view export and record job events
  autocut     analyze a panorama and create an editable preview
  shots       list versions and inspect their shots
  recut       re-render or edit a saved version
  assemble    combine shots from saved versions

Exit codes:
  0 success | 2 usage/unsupported source | 3 ffmpeg/ffprobe missing
  4 render/validation failure | 5 conflict (output exists / source changed / lock)

Heavy layers (media, render) are imported inside command handlers so the CLI
core stays dependency-free.
"""

from __future__ import annotations

import argparse
import json
import math
import signal
import sys
import threading
from fractions import Fraction
from pathlib import Path
from typing import Callable, Optional, Sequence

EXIT_OK = 0
EXIT_USAGE = 2
EXIT_TOOLS = 3
EXIT_RENDER = 4
EXIT_CONFLICT = 5


def _parse_time(text: str) -> Fraction:
    """Parse exact decimal or rational input, reporting malformed values as ValueError."""
    try:
        return Fraction(text)
    except ZeroDivisionError as exc:
        raise ValueError(f"zero denominator in {text!r}") from exc


def _parse_fps(text: str) -> Fraction:
    fps = _parse_time(text)
    if fps <= 0:
        raise argparse.ArgumentTypeError(f"fps must be > 0, got {text!r}")
    return fps


def _analysis_arguments(parser: argparse.ArgumentParser, *, autocut: bool = False) -> None:
    parser.add_argument("project", type=Path, help="工程目录或已有的 vibecut.project.json")
    parser.add_argument("input", type=Path, help="标准单目全景原片（SDR）")
    focus = parser.add_argument_group("剪辑重点与原片")
    focus.add_argument("--focus", required=True, help="用中文描述要保留和排除的内容，可包含目标时长")
    focus.add_argument("--projection", choices=["equirect"], default=None,
                       help="确认是等距柱状全景时使用。缺少投影元数据时必填")
    focus.add_argument("--coverage", choices=("auto", "focus", "thirds", *map(str, range(2, 9))), default="auto",
                       help="按已选证据覆盖时段。auto 识别明确要求，focus 常规选片，thirds 首中尾，2 到 8 指定不同时刻数")
    focus.add_argument("--person-priority", action="store_true", help="人物优先")
    focus.add_argument("--scenery-priority", action="store_true", help="风景优先")
    focus.add_argument("--target-duration", type=_parse_time, default=None, metavar="SEC",
                       help="覆盖描述里的目标时长（秒），选片允许相差 1 秒")

    model = parser.add_argument_group("本地视觉模型")
    model.add_argument("--endpoint", default="http://127.0.0.1:1234",
                       help="回环服务地址，默认 http://127.0.0.1:1234")
    model.add_argument("--model", help="模型实例 ID，默认仅选择唯一确认已加载的视觉实例" if autocut
                       else "模型 ID（默认 qwen3.8-27b@q4_k_xl，探测核实）")
    model.add_argument("--allow-jit-load", action="store_true",
                       help="允许首次推理加载未就绪的模型，默认关闭")

    budget = parser.add_argument_group("采样与请求预算")
    budget.add_argument("--samples", type=int, default=12, help="全片采样点数上限（1..64），默认 12")
    budget.add_argument("--at", action="append", metavar="TIME",
                        help="优先观察原片时刻（秒数或时:分:秒，可重复）。占用已有采样点，不保证入选")
    budget.add_argument("--max-requests", type=int, default=32, help="模型请求总数上限（含重试），默认 32")
    budget.add_argument("--images-per-request", type=int, default=8, help="每次请求的图片上限（1..8），默认 8")
    budget.add_argument("--model-budget", type=float, default=900.0, help="模型探测与推理累计限时，默认 900 秒")
    budget.add_argument("--timeout", type=float, default=300.0, help="单次模型请求限时，默认 300 秒")


def _cli_command() -> str:
    """Keep examples runnable from the shell outside uv's project environment."""
    import os

    return "uv run vibecut" if os.environ.get("UV") else "vibecut"


def _build_parser() -> argparse.ArgumentParser:
    command = _cli_command()
    example = f'{command} autocut trip pano.mp4 draft.mp4 --projection equirect --focus "剪出12秒"'
    parser = argparse.ArgumentParser(
        prog="vibecut", usage="%(prog)s 命令 [选项]",
        description="VibeCut 从长全景视频剪出平面短片\n\n"
                    "先启动本地视觉模型。以等距柱状全景为例，生成预览并查看版本\n"
                    f"  {example}\n"
                    f"  {command} shots trip\n\n"
                    f"竖版预览加 --aspect 9:16。用 {command} autocut --help 查看模型设置，"
                    f"用 {command} recut --help 查看离线重剪方法。",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"vibecut {__import__('vibecut').__version__}")
    sub = parser.add_subparsers(prog=parser.prog, dest="command", required=True)

    p_init = sub.add_parser("init", help="create a project")
    p_init.add_argument("directory", type=Path)
    p_init.add_argument("--fps", type=_parse_fps, default=Fraction(30000, 1001))

    p_inspect = sub.add_parser("inspect", help="probe a source file")
    p_inspect.add_argument("input", type=Path)
    p_inspect.add_argument("--projection", choices=["equirect"], default=None,
                           help="declare the projection if the file carries no spherical metadata")
    p_inspect.add_argument("--json", action="store_true", help="print the raw MediaSource JSON")

    p_add = sub.add_parser("add-source", help="ingest a probed source into a project")
    p_add.add_argument("project", type=Path, help="path to vibecut.project.json (or its directory)")
    p_add.add_argument("input", type=Path)
    p_add.add_argument("--projection", choices=["equirect"], default=None)
    p_add.add_argument("--make-proxy", action="store_true", help="also build the cached proxy")

    p_relink = sub.add_parser("relink", help="列出原片，或为已改名、换盘的原片重新指定位置",
                              description="只给工程路径可查看原片编号和位置。重连时还需提供编号和新位置。")
    p_relink.add_argument("project", type=Path)
    p_relink.add_argument("source_id", nargs="?", help="原片的完整编号，包含 v1: 前缀")
    p_relink.add_argument("input", nargs="?", type=Path, help="原片完整副本的位置")

    p_rebuild = sub.add_parser("rebuild-proxy", help="从登记原片重建一份代理，保留旧代理和已有版本")
    p_rebuild.add_argument("project", type=Path)
    p_rebuild.add_argument("source_id", help="需要恢复的原片完整编号")
    p_rebuild.add_argument("--timeout", type=float, default=300, help="代理重建总时限，单位为秒")

    p_export = sub.add_parser("export", help="static fixed-view export")
    p_export.add_argument("project", type=Path)
    p_export.add_argument("input", type=Path, help="source file (must be ingested or will be probed on the fly)")
    p_export.add_argument("output", type=Path, help="target .mp4 (never overwritten)")
    p_export.add_argument("--in", dest="cut_in", type=_parse_time, default=Fraction(0), metavar="SEC",
                          help="source-relative cut-in seconds (0 = first displayed frame)")
    p_export.add_argument("--out", dest="cut_out", type=_parse_time, default=None, metavar="SEC",
                          help="source-relative cut-out seconds (default: whole source)")
    p_export.add_argument("--yaw", type=float, default=0.0, help="canonical yaw degrees (0=equirect centre, +right)")
    p_export.add_argument("--pitch", type=float, default=0.0, help="canonical pitch degrees (+up)")
    p_export.add_argument("--roll", type=float, default=0.0, help="canonical roll degrees (+clockwise)")
    p_export.add_argument("--hfov", type=float, default=90.0, help="horizontal FOV degrees")
    p_export.add_argument("--fps", type=_parse_fps, default=None, help="project fps override (default: project fps)")
    p_export.add_argument("--no-audio", action="store_true")
    p_export.add_argument("--projection", choices=["equirect"], default=None)
    p_export.add_argument("--unique-suffix", action="store_true",
                          help="on output collision create output-N.mp4 instead of failing")
    p_export.add_argument("--timeout", type=float, default=600.0, help="render timeout seconds")
    p_sequence = sub.add_parser("render-sequence", help="render a bound dynamic sequence JSON")
    p_sequence.add_argument("project", type=Path)
    p_sequence.add_argument("sequence", type=Path, help="sequence JSON, or analyze --out JSON with --from-analysis")
    p_sequence.add_argument("--from-analysis", action="store_true", help="直接渲染已登记素材的 AI 选片草稿")
    p_sequence.add_argument("--aspect", choices=["16:9", "9:16"], help="分析草稿输出画幅，默认 16:9")
    p_sequence.add_argument("--source-fps", action="store_true", help="分析草稿按原片帧率输出，保留工程设置")
    p_sequence.add_argument("--pick", action="append", nargs=2, metavar=("IMAGE", "SECONDS"),
                            help="按 observations 的完整编号和秒数取一段，重复使用按顺序拼接，保留所选方向")
    p_observations = sub.add_parser("observations", help="离线查找已保存的分析画面，包括未入选的时刻",
                                    epilog=f"示例  {command} observations my-project draft.json --find 帆船")
    p_observations.add_argument("project", type=Path)
    p_observations.add_argument("analysis", type=Path, help="analyze 或 autocut 保存的标准分析 JSON")
    p_observations.add_argument("--find", metavar="TEXT", help="只显示主体或描述中含这段文字的画面")
    p_shots = sub.add_parser("shots", help="查看最近的镜头版本或指定版本逐镜头信息",
                             epilog=f"示例  {command} shots my-project 8d46f21a")
    p_shots.add_argument("project", type=Path)
    p_shots.add_argument("--keys", type=int, action="append", metavar="SHOT",
                         help="在指定版本中查看一个镜头的实际首末机位、关键帧和跳切，每次只能指定一次")
    p_shots.add_argument("job", nargs="?", help="完整任务编号或至少 8 位的唯一前缀")
    p_recut = sub.add_parser("recut", help="从已保存的镜头版本重剪或重新输出，无需模型",
                             epilog=f"示例  {command} recut my-project 8d46f21a edit.mp4 "
                                    "--keep 3 1 --trim 1 5 0 --preview")
    p_recut.add_argument("project", type=Path)
    p_recut.add_argument("job", help="shots 所列的完整任务编号或至少 8 位的唯一前缀")
    p_recut.add_argument("--keep", type=int, nargs="+", action="extend", metavar="SHOT",
                         help="依次保留的原镜头编号，从 1 开始，默认全部")
    p_recut.add_argument("--trim", type=int, nargs=3, action="append", metavar=("SHOT", "HEAD", "TAIL"),
                         help="从原编号镜头的开头、结尾分别去掉多少个输出帧。不同镜头可重复指定此选项")
    p_recut.add_argument("--view", nargs=4, action="append", metavar=("SHOT", "YAW", "PITCH", "HFOV"),
                         help="将原编号镜头整段替换成固定机位，依次为水平角、俯仰角、水平视野，单位为度")
    p_recut.add_argument("--keyframe", nargs=5, action="append",
                         metavar=("SHOT", "FRAME", "YAW", "PITCH", "HFOV"),
                         help="添加或修改原编号镜头的机位，按本次裁剪后的段内帧号从 0 起算，可重复")
    p_recut.add_argument("--move-keyframe", nargs=3, type=int, action="append", metavar=("SHOT", "FROM", "TO"),
                         help="把已存手工关键帧移到空帧，两个帧号均从本次裁剪后该段的第 0 帧算起")
    p_assemble = sub.add_parser(
        "assemble", help="从同一工程的多个版本挑镜头，按指定顺序混剪，无需模型",
        description="用 shots 查看版本和各自的镜头编号。请选择画幅和输出帧率相同的版本。",
        epilog=f"示例\n  {command} assemble trip mix.mp4 --preview --take 8d46f21a 2 --take eb45ad70 1",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p_assemble.add_argument("project", type=Path)
    p_assemble.add_argument("--take", nargs=2, action="append", required=True, metavar=("VERSION", "SHOT"),
                            help="版本号（或至少 8 位的唯一前缀）及原镜头编号（从 1 开始）。可重复选择")
    p_assemble.add_argument("--mute", action="store_true", help="整片静音。混用静音与保声版本时必须明确指定")
    for p_render in (p_sequence, p_recut, p_assemble):
        p_render.add_argument("output", type=Path, help="新 .mp4 文件，不覆盖已有成片")
        p_render.add_argument("--preview", action="store_true", help="输出 640×360 或 360×640 的预览")
        p_render.add_argument("--cpu", action="store_true", help="只用 CPU，跳过硬件加速探测")
        p_render.add_argument("--unique-suffix", action="store_true", help="重名时在文件名后自动加编号")
        p_render.add_argument("--timeout", type=float, default=600.0)
        p_render.add_argument("--accept-derived", action="store_true",
                              help="确认自动选段或自动机位后输出成片")
    p_track = sub.add_parser("track-subject", help="track one seeded subject on a canonical shot")
    p_track.add_argument("project", type=Path)
    p_track.add_argument("source_id")
    p_track.add_argument("seed", type=Path, help="JSON with shot boundaries, perspective view and normalized subject box")
    p_track.add_argument("output", type=Path, help="new sequence JSON with tracking diagnostics")
    p_track.add_argument("--aspect", choices=["16:9", "9:16"], default="16:9")
    p_track.add_argument("--tracker", choices=["template", "optical-flow"], default="template",
                         help="subject tracker (optical-flow requires local OpenCV and NumPy)")
    p_track.add_argument("--no-audio", action="store_true")
    p_track.add_argument("--timeout", type=float, default=90)
    p_an = sub.add_parser("analyze", help="AI candidate analysis (local loopback model only, task #5)")
    _analysis_arguments(p_an)
    p_an.add_argument("--json", action="store_true", help="stdout 输出完整 JSON 结果")
    p_an.add_argument("--out", type=Path, default=None,
                      help="把完整 JSON 写入一个新文件（原子写入，绝不覆盖已有文件）")
    p_auto = sub.add_parser(
        "autocut", help="从全景原片和中文重点直接生成可重剪的平面预览",
        usage="%(prog)s 工程 全景原片 预览.mp4 --focus 重点 [选项]",
        description=f'{example}\n\n'
                    '先启动本地视觉模型。竖版加 --aspect 9:16。只生成预览，确认机位后再导出成片。',
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    preview = p_auto.add_argument_group("平面预览")
    _analysis_arguments(p_auto, autocut=True)
    p_auto.add_argument("output", type=Path, help="新预览 .mp4，旁边同时保存同名 .analysis.json")
    preview.add_argument("--aspect", choices=("16:9", "9:16"), default="16:9", help="预览画幅，默认 16:9")
    preview.add_argument("--source-fps", action="store_true", help="按原片帧率预览，保留既有工程帧率设置")
    for draft in (preview, p_sequence):
        draft.add_argument("--portrait-framing", choices=("auto", "center", "wide", "motion"),
                           help="仅限从分析新建的 9:16。auto 默认保留原构图，空画面尝试取侧景。"
                                "center 固定原中心，wide 保留横向视野，motion 还可给侧边运动留白")
    preview.add_argument("--cpu", action="store_true", help="只用 CPU 预览")
    preview.add_argument("--render-timeout", type=float, default=600.0, help="预览渲染限时，默认 600 秒")
    p_auto.set_defaults(preview=True, accept_derived=False, unique_suffix=False, json=False)
    check = sub.add_parser("check-model", help="只查询本机模型清单，无需视频或工程")
    check.add_argument("--endpoint", default="http://127.0.0.1:1234", help="本机回环地址")
    check.add_argument("--model", help="明确选择的模型 ID，默认仅接受唯一确认已加载的视觉模型")
    check.add_argument("--allow-jit-load", action="store_true", help="模拟试剪时允许按需加载，本命令不加载")
    check.add_argument("--timeout", type=float, default=10, help="全部查询限时，默认 10 秒")
    check.add_argument("--json", action="store_true", help="输出清单检查结果")

    p_cast = sub.add_parser("cast-candidates", help="experiment: infer recurring subjects from local perspective images")
    p_cast.add_argument("manifest", type=Path, help="verified image and window manifest")
    p_cast.add_argument("output", type=Path, help="new candidate evidence JSON")
    p_cast.add_argument("--yunet", required=True, type=Path, help="local YuNet ONNX file")
    p_cast.add_argument("--sface", required=True, type=Path, help="local SFace ONNX file")
    p_cast.add_argument("--same-threshold", type=float, default=0.50)
    p_cast.add_argument("--different-threshold", type=float, default=0.363)
    p_x6 = sub.add_parser("add-x6", help="normalize one X6 INSV through a locally installed Media SDK")
    p_x6.add_argument("project", type=Path)
    p_x6.add_argument("input", type=Path)
    p_x6.add_argument("output", type=Path, help="new 2:1 SDR MP4 canonical master")
    p_x6.add_argument("--sdk-demo", required=True, type=Path, help="locally installed MediaSDKTest.exe 3.1.5")
    p_x6.add_argument("--model-root", type=Path, help="default: models directory next to MediaSDKTest")
    p_x6.add_argument("--master-width", type=int, default=3840)
    p_x6.add_argument("--bitrate", type=int, default=24_000_000)
    p_x6.add_argument("--direction-lock", action="store_true")
    p_x6.add_argument("--accessory", choices=("auto", "bare"), default="auto",
                      help="detect the lens accessory from X6 metadata, or explicitly select a bare camera")
    p_x6.add_argument("--timeout", type=float, default=1800)
    return parser


def _load_project(args, *, path: Path | None = None):
    from vibecut.core.project import PROJECT_FILENAME, Project, ProjectError

    # Anchor cache hits before their paths are saved for later CLI sessions.
    path = Path(args.project if path is None else path).absolute()
    if path.is_dir():
        path = path / PROJECT_FILENAME
    try:
        project = Project.load(path)
    except ProjectError as exc:
        print(f"error: {exc}", file=sys.stderr)
        raise SystemExit(EXIT_USAGE)
    expected = args.expected_project
    if expected is not None and (project.project_id, str(project.revision)) != expected:
        raise ProjectError("此工程已更新，请重新打开后再操作")
    return project


def _resolve_tools():
    from vibecut.media.ffmpeg import FFmpegMissingError, FFmpegTools

    try:
        return FFmpegTools.discover()
    except FFmpegMissingError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return None


def _cmd_init(args: argparse.Namespace) -> int:
    from vibecut.core.project import Project, ProjectError

    try:
        project = Project.create(args.directory, fps=args.fps)
        revision = project.save()
    except ProjectError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_CONFLICT
    print(f"created {project.path} (project_id={project.project_id[:8]}, revision={revision})")
    return EXIT_OK


def _probe_or_exit(input_path: Path, tools, projection: Optional[str]):
    """Returns (source, None) or (None, exit_code) - never raises SystemExit."""
    from vibecut.media.probe import ProbeError, UnsupportedSourceError, probe_source

    try:
        return probe_source(input_path, tools, declared_projection=projection), None
    except UnsupportedSourceError as exc:
        print(f"unsupported source: {exc}", file=sys.stderr)
        return None, EXIT_USAGE
    except ProbeError as exc:
        print(f"probe failed: {exc}", file=sys.stderr)
        return None, EXIT_RENDER


def _stdout_json(payload: dict, *, indent: Optional[int] = None) -> str:
    # Console replacement escapes for human messages (e.g. \\x or \\U)
    # would break JSON. Let the serializer escape for narrower streams.
    encoding = getattr(sys.stdout, "encoding", None) or "utf-8"
    ascii_only = encoding.lower() not in ("utf-8", "utf8")
    return json.dumps(payload, ensure_ascii=ascii_only, indent=indent, sort_keys=True)


def _cmd_inspect(args: argparse.Namespace) -> int:
    tools = _resolve_tools()
    if tools is None:
        return EXIT_TOOLS
    source, code = _probe_or_exit(args.input, tools, args.projection)
    if source is None:
        return code
    payload = source.to_json()
    print(_stdout_json(payload, indent=1) if args.json else _summarize(payload))
    return EXIT_OK


def _summarize(payload: dict) -> str:
    v = payload["video"]
    a = payload.get("audio")
    color = payload["color"]
    audio_txt = f", audio {a['codec']} {a['sample_rate']}Hz start_pts={a['start_pts']}" if a else ", no audio"
    return (
        f"{payload['source_id']} {Path(payload['path']).name}\n"
        f"  {payload['projection']} {payload['stereo']} {payload['container']}, {v['codec']} "
        f"{v['width']}x{v['height']} @ {v['fps']} fps (tbn {v['time_base']}, start_pts {v['start_pts']}){audio_txt}\n"
        f"  color: {color['primaries']}/{color['transfer']}/{color['matrix']} {color['range']} {color['bit_depth']}bit, "
        f"fingerprint {payload['content_fingerprint'][:16]}"
    )


def _proxy_help(source_id):
    print("请先确认原片和磁盘可用。若代理缺失、损坏或画面有误，可运行 "
          f"rebuild-proxy PROJECT {source_id}，请把 PROJECT 换成工程路径。", file=sys.stderr)


def _cmd_rebuild_proxy(args):
    from subprocess import TimeoutExpired

    from vibecut.analysis.errors import AnalysisError
    from vibecut.core.cache import CacheError
    from vibecut.core.proc import ProcessError
    from vibecut.media.probe import ArtifactValidationError, ProbeError
    from vibecut.media.recovery import rebuild_proxy
    from vibecut.render.static import ExportError

    tools = _resolve_tools()
    if tools is None:
        return EXIT_TOOLS
    project = _load_project(args)
    with _RenderInterrupt() as cancel:
        try:
            asset = rebuild_proxy(project, args.source_id, tools, timeout_s=args.timeout, cancel_event=cancel,
                                  warn=lambda message: print(message, file=sys.stderr))
        except (AnalysisError, ArtifactValidationError, CacheError, ExportError, ProbeError,
                ProcessError, TimeoutExpired) as exc:
            print(f"代理重建失败  {exc}", file=sys.stderr)
            return EXIT_RENDER
    print(f"已重建代理  {asset.source_id}  {asset.path}")
    print("首次分析会重新观察这份原片。旧分析和镜头版本仍可查看。")
    return EXIT_OK


def _cmd_add_source(args: argparse.Namespace) -> int:
    from vibecut.core.cache import CacheError
    from vibecut.media.probe import ArtifactValidationError, ProbeError
    from vibecut.media.proxy import ensure_proxy
    from vibecut.media.recovery import proxy_inputs
    from vibecut.render.static import ExportError, SourceChangedError

    tools = _resolve_tools()
    if tools is None:
        return EXIT_TOOLS
    project = _load_project(args)
    with project.exclusive_lock(timeout_s=0):
        project.check_revision()
        source, code = _probe_or_exit(args.input, tools, args.projection)
        if source is None:
            return code
        registered = source.source_id in project.sources
        project.add_source(source)
        source = project.sources[source.source_id]
        if args.make_proxy:
            cache, proxy = proxy_inputs(project, source.source_id)
            try:
                asset = ensure_proxy(source, tools, cache, registered=proxy)
            except SourceChangedError as exc:
                print(f"error: {exc}", file=sys.stderr)
                return EXIT_CONFLICT
            except (CacheError, ExportError, ArtifactValidationError, ProbeError, OSError) as exc:
                print(f"proxy failed: {exc}", file=sys.stderr)
                if registered:
                    _proxy_help(source.source_id)
                return EXIT_RENDER
            project.assets = [a for a in project.assets if (a.source_id, a.kind) != (source.source_id, "proxy")] + [asset]
        revision = project.save()
    print(f"added {source.source_id} (project revision {revision})")
    return EXIT_OK


def _cmd_add_x6(args: argparse.Namespace) -> int:
    import math
    import os
    import tempfile
    import time
    from dataclasses import replace

    from vibecut.core.cache import Cache
    from vibecut.core.contracts import CONTRACT_VERSION, NormalizedAsset, TimeMap
    from vibecut.media.ffmpeg import FFmpegMissingError
    from vibecut.media.insta360 import X6ImportError, ensure_x6_master
    from vibecut.media.probe import ArtifactValidationError, ProbeError, UnsupportedSourceError
    from vibecut.media.proxy import ensure_proxy
    from vibecut.render.static import ExportError

    tools = _resolve_tools()
    if tools is None:
        return EXIT_TOOLS
    output = args.output.resolve()
    if output.suffix.lower() != ".mp4":
        raise ValueError("canonical master output must be a new .mp4 file")
    if output.is_relative_to(args.input.resolve().parent):
        raise ValueError("write the canonical master outside the original source directory")
    if output.exists():
        print(f"error: output already exists (never overwritten): {output}", file=sys.stderr)
        return EXIT_CONFLICT
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        raise ValueError("timeout must be finite and positive")
    deadline = time.monotonic() + args.timeout
    cancel_event = threading.Event()

    def remaining():
        if cancel_event.is_set():
            raise X6ImportError("X6 import cancelled")
        available = deadline - time.monotonic()
        if available <= 0:
            raise X6ImportError("X6 import timed out")
        return available

    project = _load_project(args)
    # Refuse before taking the project lock: the cache lives in the project
    # directory and must stay outside the original source directory tree.
    if project.path.parent.resolve().is_relative_to(args.input.resolve().parent):
        raise ValueError("put the project directory outside the original source directory tree")
    with project.exclusive_lock(timeout_s=0):
        project.check_revision()
        if any(Path(source.path).resolve() == output for source in project.sources.values()):
            print(f"error: output path is already registered in the project: {output}", file=sys.stderr)
            return EXIT_CONFLICT
        cache = Cache(project.path.parent / ".vibecut-cache")
        try:
            master, receipt = ensure_x6_master(
                args.input, args.sdk_demo, args.model_root or args.sdk_demo.parent / "models", tools, cache,
                width=args.master_width, bitrate=args.bitrate, direction_lock=args.direction_lock,
                accessory=args.accessory, timeout_s=remaining(), cancel_event=cancel_event,
                output_path=output, build_proxy=True, report=lambda plan: print(
                    "x6 preflight: " + json.dumps(plan, ensure_ascii=False, sort_keys=True), file=sys.stderr),
            )
            if master.source_id in project.sources:
                print(f"error: this canonical source already exists in the project: {master.source_id}", file=sys.stderr)
                return EXIT_CONFLICT
            # Validate the registration before publishing any new output.
            source = replace(master, path=str(output))
            project.add_source(source)
            proxy = ensure_proxy(master, tools, cache, timeout_s=remaining(), cancel_event=cancel_event)  # the whole remaining budget
            project.assets.extend((
                NormalizedAsset(CONTRACT_VERSION, source.source_id, "canonical", source.source_id, str(output),
                                TimeMap(Fraction(0), source.video.fps), source.color, source.stabilization_provenance),
                proxy,
            ))
            remaining()
            output.parent.mkdir(parents=True, exist_ok=True)
            fd, temp_path = tempfile.mkstemp(prefix=f".{output.name}.tmp-", dir=output.parent)
            temp = Path(temp_path)
            try:
                with os.fdopen(fd, "wb") as target, open(master.path, "rb") as stored:
                    while chunk := stored.read(1024 * 1024):
                        remaining()
                        target.write(chunk)
                    target.flush()
                    os.fsync(target.fileno())
                project.check_revision()
                remaining()
                try:
                    try:
                        os.link(temp, output)
                    except FileExistsError:
                        print(f"error: output already exists (never overwritten): {output}", file=sys.stderr)
                        return EXIT_CONFLICT
                    revision = project.save()
                except BaseException as exc:
                    # Ctrl+C may arrive on either side of the atomic project replace.
                    persisted = type(project).load(project.path)
                    if persisted.sources.get(source.source_id) != source:
                        try:
                            if temp.samefile(output):
                                output.unlink()
                        except FileNotFoundError:
                            pass
                        raise
                    if not isinstance(exc, KeyboardInterrupt):
                        raise
                    revision = persisted.revision
            finally:
                temp.unlink(missing_ok=True)
        except KeyboardInterrupt:
            cancel_event.set()
            print("X6 import cancelled", file=sys.stderr)
            return EXIT_RENDER
        except (X6ImportError, FFmpegMissingError, ExportError, ArtifactValidationError, ProbeError,
                UnsupportedSourceError) as exc:
            print(f"X6 import failed: {exc}", file=sys.stderr)
            return EXIT_RENDER

    print(f"added {source.source_id} (project revision {revision})")
    print(_stdout_json(receipt))
    return EXIT_OK


class _RenderInterrupt:
    """Cooperate with the renderer from registration through the terminal save.

    Only the CLI's normal Ctrl+C handler is ours to replace. A signal can
    arrive inside a lock, including Event.set(), so only set a plain flag.
    """

    def __enter__(self):
        self._requested = False
        self._installed = (threading.current_thread() is threading.main_thread()
                           and signal.getsignal(signal.SIGINT) is signal.default_int_handler)
        if self._installed:
            signal.signal(signal.SIGINT, self._request)
        return self

    def _request(self, signum, frame):
        self._requested = True

    def is_set(self):
        return self._requested

    def __exit__(self, *exc):
        if self._installed and signal.getsignal(signal.SIGINT) == self._request:
            signal.signal(signal.SIGINT, signal.default_int_handler)


def _cmd_export(args: argparse.Namespace) -> int:
    for name in ("yaw", "pitch", "roll"):
        if not math.isfinite(getattr(args, name)):
            raise ValueError(f"--{name} must be finite")
    if not 0 < args.hfov < 180:
        raise ValueError("--hfov must be in (0, 180) degrees")
    tools = _resolve_tools()
    if tools is None:
        return EXIT_TOOLS
    project = _load_project(args)
    with project.exclusive_lock(timeout_s=0):
        project.check_revision()
        return _export_locked(args, project, tools)


def _cmd_relink(args):
    from vibecut.media.probe import ProbeCancelledError
    from vibecut.media.relink import relink_source, source_file_present

    project = _load_project(args)
    if args.source_id is None:
        if not project.sources:
            print("工程还没有登记原片")
            return EXIT_OK
        for source in project.sources.values():
            state = "文件在位" if source_file_present(source.path) else "文件缺失"
            print(f"{source.source_id}  {state}  {source.path!r}")
        print("原片已移动时，请用 relink PROJECT 原片编号 新位置 重新关联。")
        return EXIT_OK
    if args.input is None:
        raise ValueError("请在原片编号后提供新位置，或只给工程路径查看原片清单")
    with _RenderInterrupt() as cancel:
        try:
            changed = relink_source(project, args.source_id, args.input, cancel_event=cancel)
        except ProbeCancelledError:
            print("已取消原片重连，原记录保留", file=sys.stderr)
            return EXIT_RENDER
    status = "已重新关联" if changed else "原片位置未变"
    print(f"{status}  {args.source_id}  工程修订 {project.revision}  {project.sources[args.source_id].path}")
    return EXIT_OK


def _project_media_paths(project) -> tuple[Path, ...]:
    # An unplugged drive must not make a registered path available for reuse.
    return tuple(Path(item.path) for item in (*project.sources.values(), *project.media_assets()))


def _export_locked(args, project, tools) -> int:
    import vibecut.core.jobs as jobs
    from vibecut.core.cache import Cache
    from vibecut.core.contracts import CONTRACT_VERSION, CameraPath, CameraView, EditPlan
    from vibecut.core.project import ProjectError, StaleRevisionError
    from vibecut.render.static import StaticRenderConfig, render_static

    source, code = _probe_or_exit(args.input, tools, args.projection)
    if source is None:
        return code
    project.add_source(source)
    source = project.sources[source.source_id]

    cut_out = args.cut_out
    if cut_out is None:
        nb = source.video.nb_frames
        cut_out = Fraction(nb) / source.video.fps if nb else Fraction(1)
    plan = EditPlan(
        schema_version=CONTRACT_VERSION,
        source_id=source.source_id,
        cut_in_rel=args.cut_in,
        cut_out_rel=cut_out,
        project_fps=args.fps or project.fps,
        camera=CameraPath(schema_version=CONTRACT_VERSION, keys=((Fraction(0), CameraView(
            yaw_deg=args.yaw, pitch_deg=args.pitch, roll_deg=args.roll, h_fov_deg=args.hfov,
        )),)),
        audio=not args.no_audio,
    )

    with _RenderInterrupt() as cancel_event:
        job_id = jobs.new_job_id()
        project.plans[job_id] = plan
        project.save()
        project.add_job_event(jobs.make_event(job_id, project.revision, "queued"))
        project.add_job_event(jobs.make_event(job_id, project.revision, "running"))
        config = StaticRenderConfig(timeout_s=args.timeout)
        cache = Cache(project.path.parent / ".vibecut-cache")
        result = render_static(
            plan, source, tools, args.output, config,
            on_exists="unique" if args.unique_suffix else "fail",
            protected_paths=_project_media_paths(project),
            cache=cache, cancel_event=cancel_event, job_id=job_id,
        )
        return _record_result(project, result, job_id)


def _sequence_seconds(value: Fraction) -> str:
    try:
        return f"{float(value):.3f}s"
    except OverflowError as exc:
        raise ValueError("镜头时长超出显示范围，请检查工程中的时间和帧率") from exc


def _show_camera_keys(clip, fps):
    keys = {t for t, _ in clip.explicit_keys if clip.cut_in_rel <= t < clip.cut_out_rel}
    last = clip.cut_out_rel - 1 / fps
    for t in sorted(keys | {clip.cut_in_rel, last}):
        local = (t - clip.cut_in_rel) * fps
        view = clip.path.evaluate(t)
        label = "跳切" if t in clip.path.cuts else "关键帧" if t in keys else "实际机位"
        if local.denominator != 1:
            label += "（帧间）"
        yaw = _display_yaw(view.yaw_deg)
        print(f"    帧 {local}  {label}  yaw {yaw:.12g}° pitch {view.pitch_deg:.12g}° "
              f"roll {view.roll_deg:.12g}° hFOV {view.h_fov_deg:.12g}°")


def _display_yaw(yaw):
    return yaw if -180 <= yaw <= 180 else (yaw + 180) % 360 - 180


def _cmd_observations(args):
    from vibecut.analysis.picks import example_pick, matching_images, observation_caption, saved_observations

    project = _load_project(args)
    draft = saved_observations(args.analysis, project)
    matches = list(matching_images(draft, args.find))
    print(f"原片 {Path(draft.source.path).name!r}  找到 {len(matches)}/{len(draft.images)} 张观察画面。"
          "文字由模型描述，可能有误。请用预览核对实际画面。")
    for name, row in matches:
        view = draft.views[row["view_id"]]
        when = Fraction(row["time_rel"])
        selected = "已入选" if name in draft.selected else "未入选"
        print(f"  {name}  {float(when):.3f} 秒  原片帧 {int(when * draft.source.video.fps)}（从 0 开始）  "
              f"yaw {_display_yaw(view.yaw_deg):g}° pitch {view.pitch_deg:g}°  {selected}  "
              f"{observation_caption(row)}")
    if matches:
        name, _ = matches[0]
        example = example_pick(draft, name, project.fps)
        if example is None:
            print("无法为第一项生成取景示例，请调整时长或改选其他画面。")
            return EXIT_OK
        size, use_source_fps = example
        rate = " --source-fps" if use_source_fps else ""
        root = _example_path(project.path, "PROJECT")
        analysis = _example_path(args.analysis, "ANALYSIS")
        print(f"取第一项附近画面的示例  {_cli_command()} render-sequence {root} {analysis} PREVIEW.mp4 "
              f"--pick {name} {size} --preview{rate}")
    else:
        print("可去掉 --find 查看全部观察。")
    return EXIT_OK


def _cmd_shots(args):
    from vibecut.editing import resolve_sequence
    from vibecut.media.relink import source_file_present

    if args.keys and len(args.keys) > 1:
        raise ValueError("--keys 只能指定一次，请每次查看一个镜头")
    key_shot = args.keys[0] if args.keys else None
    if key_shot is not None and args.job is None:
        raise ValueError("查看机位时请先指定 shots 列出的版本编号")
    project = _load_project(args)
    # Job events are chronological, but the project stores sequences by
    # sorted ID. A saved version can outlive its last event.
    recent = {event.job_id: i for i, event in enumerate(project.jobs)}
    if args.job is None:
        if not project.sequences:
            print("还没有保存的镜头版本，请先用 render-sequence 生成一次预览")
            return EXIT_OK
        versions = sorted(project.sequences.items(), key=lambda item: recent.get(item[0], -1), reverse=True)
    else:
        versions = [resolve_sequence(project.sequences, args.job)]
        if key_shot is not None and not 1 <= key_shot <= len(versions[0][1].clips):
            raise ValueError(f"镜头编号须为 1 到 {len(versions[0][1].clips)} 的整数")

    for job_id, plan in versions:
        event = project.jobs[recent[job_id]] if job_id in recent else None
        status = event.status if event else "状态未知"
        artifact = event.artifact if event else None
        filename = f"  {Path(artifact).name!r}" if isinstance(artifact, str) and artifact else ""
        label = job_id if job_id.isalnum() else repr(job_id)
        audio = "保留声音" if plan.audio else "静音"
        print(f"{label}  {status}  {len(plan.clips)} 段  {_sequence_seconds(plan.duration_rel)}  "
              f"{plan.project_fps} fps  {plan.aspect}  {audio}{filename}")
        if args.job is None:
            continue
        start = 0
        for number, clip in enumerate(plan.clips, 1):
            stop = start + int(clip.duration_rel * plan.project_fps)
            camera = clip.path.evaluate(clip.cut_in_rel)
            origin = "自动" if clip.path.camera.provenance == "derived" else "手动机位已锁定"
            if clip.redirected_auto:
                origin = "自动选段，手动机位已锁定"
            source = project.sources.get(clip.source_id)
            name = f"{Path(source.path).name!r} " if source else ""
            if source and not source_file_present(source.path):
                print(f"  原片缺失  {source.path!r}，可用 relink PROJECT {source.source_id} NEW_FILE")
            print(f"  {number}  输出帧 [{start}, {stop})  共 {stop - start} 帧  "
                  f"{_sequence_seconds(start / plan.project_fps)}–{_sequence_seconds(stop / plan.project_fps)}  "
                  f"原片 {name}{clip.source_id!r} "
                  f"[{clip.cut_in_rel}, {clip.cut_out_rel}) 秒  {origin}  "
                  f"起始 yaw {_display_yaw(camera.yaw_deg):g}° pitch {camera.pitch_deg:g}° "
                  f"roll {camera.roll_deg:g}° hFOV {camera.h_fov_deg:g}°")
            if key_shot == number:
                _show_camera_keys(clip, plan.project_fps)
            start = stop
    return EXIT_OK


def _sequence_input(args, project):
    from vibecut.core.sequence import SequencePlan

    if args.command in ("recut", "assemble"):
        from vibecut.editing import assemble_sequence, recut_sequence, resolve_sequence

        if args.command == "assemble":
            takes = []
            for position, (version, shot) in enumerate(args.take, 1):
                if not shot.isdecimal():
                    raise ValueError(f"第 {position} 个 --take 需要版本号和从 1 开始的镜头编号，请用 shots 核对")
                takes.append((version, int(shot)))
            edited = assemble_sequence(project.sequences, takes, mute=args.mute)
            audio = "保留声音" if edited.audio else "静音"
            heading = f"混剪计划  {audio}  {len(edited.clips)} 段  "
        else:
            _, original = resolve_sequence(project.sequences, args.job)
            edited = recut_sequence(original, keep=args.keep, trims=args.trim, views=args.view,
                                    keyframes=args.keyframe, move_keys=args.move_keyframe)
            heading = (f"重剪计划  {len(original.clips)} 段 → {len(edited.clips)} 段  "
                       f"{_sequence_seconds(original.duration_rel)} → ")
        summary = (
            f"{heading}{_sequence_seconds(edited.duration_rel)}  "
            f"{int(edited.duration_rel * edited.project_fps)} 帧  {edited.project_fps} fps  {edited.aspect}"
        )
        try:
            print(summary)
        except ValueError as exc:
            # A closed text stream fails before this command registers a job.
            raise OSError(str(exc)) from exc
        return edited

    if args.pick:
        from vibecut.analysis.picks import picked_sequence, saved_observations

        draft = saved_observations(args.sequence, project)
        fps = draft.source.video.fps if args.source_fps else project.fps
        plan = picked_sequence(draft, args.pick, fps, args.aspect or "16:9")
        print(f"按所选方向取景  {len(plan.clips)} 段  {plan.aspect}  {fps} fps  "
              f"{int(plan.duration_rel * fps)} 帧  {_sequence_seconds(plan.duration_rel)}")
        for (name, _), clip in zip(args.pick, plan.clips, strict=True):
            print(f"  {name}  原片 [{clip.cut_in_rel}, {clip.cut_out_rel}) 秒  "
                  f"{int((clip.cut_out_rel - clip.cut_in_rel) * fps)} 帧")
        return plan

    if args.from_analysis and args.analysis_reader is not None:
        data = args.analysis_reader(project, args.sequence)
    else:
        data = json.loads(args.sequence.read_text(encoding="utf-8"))
    if not args.from_analysis:
        if args.aspect or args.source_fps:
            raise ValueError("--aspect 和 --source-fps 仅适用于 --from-analysis，已有序列使用自身画幅和帧率")
        if isinstance(data, dict) and "plan_status" in data and "clips" not in data:
            raise ValueError("请添加 --from-analysis 以渲染 analyze 的选片结果")
        try:
            return SequencePlan.from_json(data)
        except (KeyError, TypeError, OverflowError) as exc:
            raise ValueError(f"invalid sequence JSON: {exc}") from exc

    return _analysis_sequence(args, project, data)


def _analysis_sequence(args, project, data):
    from vibecut.analysis.draft import sequence_from_analysis
    from vibecut.media.relink import source_file_present

    plan = sequence_from_analysis(data, project.sources, project.fps, args.aspect or "16:9",
                                  use_source_fps=args.source_fps)
    if not source_file_present(project.sources[plan.clips[0].source_id].path):
        raise ValueError(f"分析所用的原片不存在，请恢复已登记的素材，或使用 "
                         f"relink PROJECT {plan.clips[0].source_id} NEW_FILE")
    target = Fraction(data["plan"]["target_duration_s"])
    print(f"分析 {data['status']}，选片 {data['plan_status']}，{len(plan.clips)} 段，{plan.aspect}，{plan.project_fps} fps，"
          f"实际 {float(plan.duration_rel):.3f}s，目标 {float(target):.3f}s，"
          f"短缺 {float(target - plan.duration_rel):.3f}s")
    return plan


def _cmd_sequence(args):
    tools = _resolve_tools()
    if tools is None:
        return EXIT_TOOLS
    project = _load_project(args)
    with project.exclusive_lock(timeout_s=0):
        project.check_revision()
        plan = _sequence_input(args, project)
        return _render_plan_locked(args, project, tools, plan)


def _report_portrait(plan, reasons):
    advice = {
        "center": "沿用原视角中心",
        "wide": "保留横向视野，边缘可能变形",
        "side": "原竖版取景没有可见细节，移向单一侧边区域",
        "motion": "为持续的侧边运动留出空间，运动也可能来自背景",
        "unchanged": "缺少可靠的改向依据，保留原构图",
        "limit": "镜头长度超出检测范围，保留原构图",
        "locked": "沿用既有机位",
    }
    print("竖版构图  每段使用固定机位，请预览检查主体是否入镜。")
    for index, (clip, reason) in enumerate(zip(plan.clips, reasons, strict=True), 1):
        view = clip.path.evaluate(clip.cut_in_rel)
        print(f"  第 {index} 段  {advice[reason]}  水平方向 {view.yaw_deg:.1f}°  "
              f"俯仰 {view.pitch_deg:.1f}°  水平视野 {view.h_fov_deg:.1f}°")
    if any(reason != "center" for reason in reasons):
        print("可在竖版离线预览命令中使用 --portrait-framing center 恢复原中心构图。", flush=True)


def _render_plan_locked(args, project, tools, plan, *, output_folder=None):
    import vibecut.core.jobs as jobs
    from vibecut.core.cache import Cache
    from vibecut.media.relink import source_file_present
    from vibecut.render.dynamic import render_sequence
    from vibecut.render.static import PortraitRequest, StaticRenderConfig

    if not (args.preview or args.accept_derived) and any(
        clip.selected_automatically for clip in plan.clips
    ):
        raise ValueError("包含自动选段或自动机位，请用 --preview 预览。确认后加 --accept-derived 输出成片")
    plan.validate_sources(project.sources)
    job_id = jobs.new_job_id()

    def register(actual=plan, reasons=()):
        if reasons:
            _report_portrait(actual, reasons)
        project.sequences[job_id] = actual
        project.save()
        for status in ("queued", "running"):
            project.add_job_event(jobs.make_event(job_id, project.revision, status))

    # Check the media before saving a new draft or revision. Reuse the
    # renderer's source check without another full read of the panorama.
    with _RenderInterrupt() as cancel_event:
        new_draft = args.command == "autocut" or getattr(args, "from_analysis", False)
        defer_registration = new_draft or args.command in ("recut", "assemble")
        portrait = None
        if new_draft and plan.aspect == "9:16" and not getattr(args, "pick", None):
            portrait = PortraitRequest(args.portrait_framing or "auto", register)
        if not defer_registration:
            register()
        width, height = (640, 360) if args.preview else (1920, 1080)
        if plan.aspect == "9:16":
            width, height = height, width
        config = StaticRenderConfig(out_width=width, out_height=height, crf=26 if args.preview else 18,
                                    timeout_s=getattr(args, "render_timeout", args.timeout),
                                    backend="cpu" if args.cpu else "auto", preview=args.preview)
        result = render_sequence(plan, project.sources, tools, args.output, config,
                                 on_exists="unique" if args.unique_suffix else "fail",
                                 protected_paths=_project_media_paths(project), output_folder=output_folder,
                                 cache=Cache(project.path.parent / ".vibecut-cache"), job_id=job_id,
                                 cancel_event=cancel_event,
                                 accept_derived=args.accept_derived, portrait=portrait,
                                 on_ready=register if defer_registration and not portrait else None)
        if job_id not in project.sequences:
            _report_render_events(result)
            if result.status == "failed":
                for source_id in dict.fromkeys(c.source_id for c in plan.clips):
                    if not source_file_present(project.sources[source_id].path):
                        print(f"原片缺失，请恢复原文件或使用 relink PROJECT {source_id} NEW_FILE", file=sys.stderr)
            return _render_failure(result)
        code = _record_result(project, result, job_id, show_events=True)
    if code == EXIT_OK and args.command == "assemble":
        print(f"混剪版本  {job_id}")
    if (code == EXIT_OK and args.preview
            and (args.command == "autocut" or portrait is not None or getattr(args, "pick", None))):
        project_arg = _example_path(project.path, "PROJECT")
        command = _cli_command()
        print(f"预览版本  {job_id}")
        if args.command == "autocut":
            print(f"查看镜头  {command} shots {project_arg} {job_id}")
            print(f"重剪预览  {command} recut {project_arg} {job_id} {_preview_target(args)}")
        if portrait is not None:
            cpu = " --cpu" if args.cpu else ""
            if project_arg == "PROJECT":
                print("请把 PROJECT 换成实际工程路径。")
            print("检查整段预览后，把 FINAL.mp4 换成成片路径。")
            print(f"确认此版机位后导出  {command} recut {project_arg} {job_id} "
                  f"FINAL.mp4 --accept-derived --unique-suffix{cpu}")
        else:
            print("请先看过预览，确认自动机位后再将 --preview 换成 --accept-derived 导出成片。")
    return code


def _report_render_events(result):
    for status, note in result.events:
        print(f"{status}: {note}")


def _record_result(project, result, job_id, *, show_events=False):
    import vibecut.core.jobs as jobs
    from vibecut.core.project import ProjectError

    succeeded = result.status == "succeeded"
    event = jobs.make_event(job_id, project.revision, result.status,
                            artifact=str(result.artifact) if succeeded else None, error=result.error)
    try:
        project.add_job_event(event)
        project.save()
    except (ProjectError, OSError) as exc:
        print(f"could not save job {job_id[:8]} to {project.path}: {exc}", file=sys.stderr)
        if succeeded:
            print(f"output committed: {result.artifact}", file=sys.stderr)
            return EXIT_RENDER
    else:
        try:
            if show_events:
                _report_render_events(result)
            if succeeded:
                print(f"succeeded: {result.artifact} (job {job_id[:8]})", flush=True)
                return EXIT_OK
        except (OSError, ValueError) as exc:
            # An embedded caller can supply a closed or strictly encoded
            # text stream. Never reconfigure or close the caller's stream.
            print(f"I/O failed: {exc}", file=sys.stderr)
            if succeeded:
                print(f"output committed: {result.artifact}", file=sys.stderr)
                return EXIT_RENDER

    return _render_failure(result)


def _render_failure(result):
    if result.status == "cancelled":
        print("cancelled　渲染已取消，本次未提交视频。可重试，已有同名文件会保留。", file=sys.stderr)
        return EXIT_RENDER
    err = result.error or "unknown failure"
    print(f"render failed: {err}", file=sys.stderr)
    if isinstance_source_changed(err) or isinstance_output_exists(err):
        return EXIT_CONFLICT
    return EXIT_RENDER


def isinstance_source_changed(err: str) -> bool:
    return err.startswith("SourceChangedError")


def isinstance_output_exists(err: str) -> bool:
    return err.startswith("OutputExistsError")


def _write_result_noclobber(out: Path, payload: dict, *, before_publish: Callable[[], None] | None = None,
                            check_output: Callable[[], None] | None = None) -> bool:
    """Publish a result JSON atomically without ever overwriting.

    Write to a unique temp file in the target directory, fsync it, then
    publish via ``os.link`` (an atomic no-clobber create): readers either see
    the previous file or the complete new one - never a half-written JSON.
    Returns False when the target already exists. Temp-file cleanup failures
    are reported separately from publication errors.
    """
    import os
    import tempfile

    from vibecut.core.output_paths import StagedFile, temporary_label
    from vibecut.core.project import ProjectError

    if check_output is None:
        out.parent.mkdir(parents=True, exist_ok=True)
    else:
        # Autocut already created the directory. Never silently recreate it.
        check_output()
    fd, tmp_name = tempfile.mkstemp(prefix=f".{temporary_label(out)}.", suffix=".tmp", dir=str(out.parent))
    tmp = Path(tmp_name)
    staged = None
    try:
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                staged = StagedFile(fh.fileno())
                json.dump(payload, fh, ensure_ascii=False, indent=1, sort_keys=True)
                fh.flush()
                os.fsync(fh.fileno())
        finally:
            if staged is not None:
                staged.record_write(tmp)
        if before_publish is not None:
            before_publish()
        if check_output is not None:
            check_output()
        if not staged.unchanged(tmp, exclusive=True):
            raise ProjectError(f"分析临时文件已变动，请检查输出目录后重试  {tmp}")
        try:
            os.link(tmp, out)
        except FileExistsError:
            return False
    finally:
        try:
            if check_output is not None:
                check_output()
            if staged is not None and staged.unchanged(tmp):
                tmp.unlink(missing_ok=True)
        except (OSError, ProjectError) as exc:
            print(f"warning: could not remove temporary file {tmp}: {exc}", file=sys.stderr)
        finally:
            if staged is not None:
                staged.close()
    if not staged.unchanged(out):
        raise ProjectError(f"已提交的分析文件已变动，请检查原位置  {out}")
    return True


def _cmd_cast_candidates(args: argparse.Namespace) -> int:
    from vibecut.analysis.cast_experiment import run_cast_experiment

    if args.output.exists():
        print(f"error: output already exists (never overwritten): {args.output}", file=sys.stderr)
        return EXIT_CONFLICT
    result = run_cast_experiment(args.manifest, args.yunet, args.sface,
                                 same_threshold=args.same_threshold, different_threshold=args.different_threshold)
    if not _write_result_noclobber(args.output, result):
        print(f"error: output already exists (never overwritten): {args.output}", file=sys.stderr)
        return EXIT_CONFLICT
    print(f"Cast candidates: {len(result['candidates'])}; unresolved matches: {len(result['unresolved'])}")
    return EXIT_OK


def _autocut_project(args):
    """Reject name collisions before creating a project or starting media work."""
    import os
    from vibecut.core.output_paths import OutputDirectory, blocked_parent, location_key, output_name_error
    from vibecut.core.project import PROJECT_FILENAME, Project, ProjectError

    if not math.isfinite(args.render_timeout) or args.render_timeout <= 0:
        raise ValueError("--render-timeout 需要大于 0 的有限秒数")
    if args.output.suffix.lower() != ".mp4":
        raise ValueError("请为预览指定新的 .mp4 文件")
    if not args.input.is_file():
        raise ValueError("找不到全景原片")
    if parent := blocked_parent(args.output):
        raise ProjectError(f"上级路径无法用作目录  {parent}")
    # Do not let mkdir(parents=True) create an unused directory before
    # a ".." component that was absent from the collision checks.
    if ".." in args.output.parts:
        if issue := output_name_error(args.output):
            raise ProjectError(issue)
        args.output = args.output.parent.resolve() / args.output.name
    draft = args.output.with_suffix(".analysis.json")
    for target in (args.project, args.output, draft):
        if issue := output_name_error(target):
            raise ProjectError(issue)

    def check_names():
        if os.path.lexists(args.output):
            raise ProjectError(f"预览目标已存在，请更换文件名  {args.output}")
        if os.path.lexists(draft):
            raise ProjectError(f"分析记录已存在，请更换预览文件名  {draft}。"
                               "如其中有有效选片，可用 render-sequence 的 --from-analysis --preview 继续。")

    check_names()
    location = args.project
    input_location = location_key(args.input.resolve())
    if location_key(location.resolve()) == input_location:
        raise ProjectError("原片不能用作工程文件")
    if location.is_file() and location.suffix.lower() != ".json":
        raise ValueError("请指定工程目录或已有工程 JSON")
    if location.is_file() or (location.name == PROJECT_FILENAME and not location.is_dir()):
        path = location
    else:
        if not location.is_dir() and location.suffix.lower() == ".json":
            raise ValueError(f"新建工程请指定目录或 {PROJECT_FILENAME}")
        path = location / PROJECT_FILENAME

    if parent := blocked_parent(path):
        raise ProjectError(f"上级路径无法用作目录  {parent}")
    # The lock creates missing ancestors. Resolve parent steps before
    # that mkdir, keeping the final symlink check intact.
    if ".." in path.parts:
        path = path.parent.resolve() / path.name
    if path.is_symlink() or path.is_junction():
        raise ProjectError("请直接指定工程文件所在目录，不要使用指向工程文件的链接")
    record = path.resolve()
    if location_key(record) == input_location:
        raise ProjectError("原片不能用作工程文件")
    folder = OutputDirectory(args.output.parent)
    directory = folder.resolved
    targets = (location_key(directory / args.output.name), location_key(directory / draft.name))

    def conflicts(other):
        # A file cannot later be restored where we have made a directory
        # (or where we have taken the name of its parent directory).
        other = location_key(other)
        return any(other.is_relative_to(t) or t.is_relative_to(other) for t in targets)

    if conflicts(record):
        raise ProjectError("工程路径与预览或分析文件冲突")
    new_project = not path.is_file()
    if new_project and os.path.lexists(path):
        raise ProjectError("工程文件位置被目录占用")
    if new_project and args.expected_project is not None:
        raise ProjectError("工程文件已移动，请重新打开后再操作")
    project = Project.create(path.parent) if new_project else _load_project(args, path=path)
    lock = project.lock_path
    if os.path.lexists(lock) and not lock.is_file():
        raise ProjectError(f"工程锁位置不可用，请检查工程目录  {lock}")
    if conflicts(lock.resolve()):
        raise ProjectError("输出路径与工程锁冲突，请更换预览位置")
    if lock.is_file() and lock.samefile(args.input):
        raise ProjectError("原片与工程锁指向同一文件，请更换工程目录")

    def check_output(*, before_analysis=False):
        if any(conflicts(media.resolve()) for media in _project_media_paths(project)):
            raise ProjectError("输出路径与已登记的工程素材冲突，请选择其他位置")
        # After inference, a competing MP4 must not cost us a usable analysis.
        if before_analysis:
            check_names()
        # Resolving offline sources may block. Recheck the folder last.
        if not folder.unchanged():
            raise ProjectError(f"预览目录已变动，请检查原位置后重试  {folder.requested}")

    check_output()
    return project, draft, new_project, folder, check_output


def _stage_autocut_source(project, source, new_project):
    if new_project:
        project.fps = source.video.fps
    previous = project.sources.get(source.source_id)
    project.add_source(source)
    registered = project.sources[source.source_id]
    return registered, registered != previous


def _can_print(text):
    encoding = getattr(sys.stdout, "encoding", None)
    return not encoding or text.encode(encoding, "replace").decode(encoding) == text


def _example_path(path, placeholder):
    """Quote ordinary paths literally in both PowerShell and POSIX examples."""
    name = str(path.absolute())
    if not name.isprintable() or any(mark in name for mark in "'‘’‚‛") or not _can_print(name):
        return placeholder
    return f"'{name}'"


def _preview_target(args):
    output = _example_path(args.output, "PREVIEW.mp4")
    cpu = " --cpu" if args.cpu else ""
    return f"{output} --preview --unique-suffix{cpu}"


def _preview_analysis_locked(args, project, tools, payload, draft, folder):
    if payload.get("plan_status") not in ("short", "complete"):
        print("没有可预览的选片。请检查分析记录、重点与请求预算，用新的输出名重试。", file=sys.stderr)
        return EXIT_RENDER
    plan = _analysis_sequence(args, project, payload)
    project_arg = _example_path(project.path, "PROJECT")
    draft_arg = _example_path(draft, "ANALYSIS.json")
    target = _preview_target(args)
    if not all(arg.startswith("'") for arg in (project_arg, draft_arg, target)):
        tip = "示例中的 PROJECT、ANALYSIS.json 和 PREVIEW.mp4 是占位符，请换成实际路径。"
        print(tip if _can_print(tip) else "Replace PROJECT, ANALYSIS.json and PREVIEW.mp4 with the actual paths.")
    fps = " --source-fps" if args.source_fps else ""
    framing = f" --portrait-framing {args.portrait_framing}" if args.portrait_framing else ""
    print("以下示例在预览目录生成新文件，重名时自动编号。")
    print(f"离线重试或换画幅  {_cli_command()} render-sequence {project_arg} {draft_arg} "
          f"{target} --from-analysis --aspect {args.aspect}{fps}{framing}", flush=True)
    if framing:
        print("改为横版时请同时去掉 --portrait-framing 及其参数。")
    print(f"制作平面预览  {args.output}", flush=True)
    return _render_plan_locked(args, project, tools, plan, output_folder=folder)


def _check_local_model(args):
    from vibecut.analysis.errors import AnalysisError
    from vibecut.analysis.service import AnalysisConfig, model_report

    if args.model is not None and not args.model.strip():
        raise ValueError("--model 不能为空，请填写模型 ID 或省略此参数")
    config = AnalysisConfig(endpoint=args.endpoint, model_id=args.model, model_timeout_s=args.timeout,
                            total_model_budget_s=args.timeout, allow_jit_load=args.allow_jit_load)
    try:
        report = model_report(config)
    except AnalysisError as exc:
        print(str(exc), file=sys.stderr)
        return EXIT_USAGE

    if args.json:
        print(_stdout_json(report))
    elif report["ok"]:
        info = report["model"]
        state = "已加载" if info["state"] == "loaded" else ("未加载，试剪时才按需加载" if info.get("jit_load") else "加载状态未知")
        vision = "清单声明支持图像" if info["vision"] else "图像能力未知"
        print(f"选中 {info['id']!r}  {state}  {vision}")
        print("仅核对模型清单，本次未加载或推理。试剪时会重新查询。")
    else:
        print(f"清单检查未通过 [{report['code']}] {report['message']}", file=sys.stderr)
        for row in report["models"]:
            state = {"loaded": "已加载", "not-loaded": "未加载", None: "加载状态未知"}.get(row["state"], "未就绪")
            vision = {True: "支持图像", False: "不支持图像", None: "图像能力未知"}[row["vision"]]
            name = row["id"]
            option = repr(name)
            if (row["vision"] is not False and row["state"] in ("loaded", None)
                    and _can_print(name) and not any(s in name for s in "'‘’‚‛")):
                option = f"--model='{name}'"
            print(f"  {option}  {state}  {vision}", file=sys.stderr)
    return EXIT_OK if report["ok"] else EXIT_RENDER


def _pipe_write_size(fd):
    """Keep each nonblocking request within a single pipe buffer."""
    import os

    if os.name != "nt":
        import select
        return select.PIPE_BUF

    import ctypes
    import msvcrt
    from ctypes import wintypes

    info = ctypes.WinDLL("kernel32", use_last_error=True).GetNamedPipeInfo
    info.argtypes = (wintypes.HANDLE,) + (ctypes.POINTER(wintypes.DWORD),) * 4
    info.restype = wintypes.BOOL
    flags, outgoing, incoming = wintypes.DWORD(), wintypes.DWORD(), wintypes.DWORD()
    if not info(msvcrt.get_osfhandle(fd), ctypes.byref(flags), ctypes.byref(outgoing),
                ctypes.byref(incoming), None):
        raise ctypes.WinError(ctypes.get_last_error())
    # PIPE_SERVER_END writes outbound, the client end writes inbound.
    return outgoing.value if flags.value & 1 else incoming.value


def _pipe_parts(text, encoding, limit):
    # A pending short read can consume just the prefix of an oversized
    # Windows write. Split at character boundaries before submitting it.
    data = text.encode(encoding, errors="backslashreplace")
    if len(data) <= limit:
        yield data
    elif len(text) < 2:
        raise ValueError("pipe too small for one character")
    else:
        middle = len(text) // 2
        yield from _pipe_parts(text[:middle], encoding, limit)
        yield from _pipe_parts(text[middle:], encoding, limit)


class _AnalysisProgress:
    _stages = {
        "asset": "准备全景代理",
        "features": "分析画面变化",
        "probe": "确认本地模型",
        "observe": "读取画面并等待模型",
        "stored": "观察已保存",
        "reused": "已复用观察",
        "observed": "已核实的观察进度",
        "select-request": "等待模型选片",
        "select": "核对可选镜头",
        "selection-stopped": "选片已中止",
        "selection-hit": "已复用选片缓存",
        "selection-stored": "已保存选片缓存",
        "validating": "核对原片与分析结果",
    }

    def __init__(self):
        import time
        self.stream = sys.stderr
        self.pipe = None
        self.restore_blocking = False
        self.merged = False
        self.started = time.monotonic()
        self.disabled = False
        self.total = self.completed = self.hits = 0
        self.last = None
        self.last_saved = 0
        self.pipe_bytes = 0
        self.last_report = self.started
        self.waiting = False

    def __enter__(self):
        import os
        import stat

        if self.stream is None:
            return None
        if self.stream is sys.__stderr__:
            try:
                fd = self.stream.fileno()
                if stat.S_ISFIFO(os.fstat(fd).st_mode):
                    self.pipe = fd
                    self.write_size = _pipe_write_size(fd)
                    if os.get_blocking(fd):
                        # A 2>&1 redirection shares the blocking flag. Check
                        # the actual transition: distinct Windows pipes can
                        # have identical stat fields.
                        try:
                            watch = stat.S_ISFIFO(os.fstat(1).st_mode) and os.get_blocking(1)
                        except OSError:
                            watch = False
                        os.set_blocking(fd, False)
                        self.restore_blocking = True
                        if watch and not os.get_blocking(1):
                            os.set_blocking(fd, True)
                            self.restore_blocking = False
                            self.merged = True
            except (OSError, ValueError):
                # If an already busy pipe refused the mode change, skip
                # optional console output rather than trying a blocking write.
                self.disabled = True
        return self

    def __exit__(self, *exc):
        import os

        if self.restore_blocking:
            try:
                os.set_blocking(self.pipe, True)
            except OSError:
                pass  # The caller may have closed the pipe.

    def write(self, text):
        """Also carry terminal diagnostics while this CLI's stderr is a pipe."""
        import os

        if not self.disabled:
            try:
                self._write_pipe(text.replace("\n", os.linesep))
            except (OSError, ValueError):
                self.disabled = True
        return len(text)

    def flush(self):
        pass  # Direct writes are unbuffered.

    def _write_pipe(self, text):
        import os

        if self.merged:
            # Only the optional progress write may be lossy. Leave the
            # ordinary stdout stream blocking before returning to the CLI.
            try:
                os.set_blocking(self.pipe, False)
            except OSError:
                return  # Windows can refuse a switch with unread writes.
        try:
            retries = 8
            for data in _pipe_parts(text, self.stream.encoding or "utf-8", self.write_size):
                if os.name == "nt":
                    # os.write can retry a shortened byte prefix. Submit a
                    # complete piece and give an active reader a bounded turn.
                    import _winapi
                    import msvcrt
                    import time
                    while True:
                        written, _ = _winapi.WriteFile(msvcrt.get_osfhandle(self.pipe), data)
                        if written or not retries:
                            break
                        retries -= 1
                        time.sleep(0.001)
                else:
                    written = os.write(self.pipe, data)
                if written != len(data):
                    self.disabled = True
                    return
        finally:
            if self.merged:
                os.set_blocking(self.pipe, True)

    def __call__(self, stage, *, requests, **data):
        import time
        if self.disabled:
            return
        message = self._stages[stage]
        now = time.monotonic()
        if stage == "features":
            self.total = data["batches"]
            message += f'  计划 {data["planned"]} 个时刻，实际 {data["samples"]} 个，{self.total} 批'
            if "limit" in data:
                message += f'  推理上限 {data["limit"]} 次，模型总预算 {data["budget"]:g} 秒，单次上限 {data["timeout"]:g} 秒'
        if stage in ("stored", "reused", "observe", "observed"):
            self.completed, self.hits = data["completed"], data["hits"]
            current = self.completed, self.hits, requests
            if stage == "observed":
                if data["limited"]:
                    message = "观察预算已用完，" + ("仍可使用已核实的批次" if self.completed else "没有可用的观察")
                elif current == self.last:
                    return
            elif stage == "reused" and self.completed != self.total:
                return
            elif stage == "observe":
                if self.waiting:
                    return
                self.waiting = True
            elif stage == "stored" and self.completed != self.total:
                if self.pipe is not None:
                    # Spread the redirected updates over the whole clip.
                    if self.last_saved and self.completed - self.last_saved < (self.total + 11) // 12:
                        return
                elif (self.last_saved and self.completed - self.last_saved < max(1, self.total // 24)
                      and now - self.last_report < 10):
                    return
                self.last_saved = self.completed
            self.last_report = now
            self.last = current
        if stage not in ("asset", "features", "probe"):
            message += f"  观察 {self.completed}/{self.total} 批，复用 {self.hits}，推理 {requests} 次"
        self._emit(message, intermediate=stage == "stored" and self.completed < self.total)

    def _emit(self, message, *, intermediate):
        import os
        import time

        try:
            line = f"[{time.monotonic() - self.started:.1f}s] {message}"
            # A failed write through the buffered wrapper can make interpreter
            # shutdown return 120 even when the BrokenPipeError was handled.
            # Never take ownership of the caller's stream.
            if self.pipe is not None:
                data = (line + os.linesep).encode(self.stream.encoding or "utf-8", errors="backslashreplace")
                # Keep room for the final count and diagnostics in a typical
                # 4 KiB pipe. Nonblocking writes also cover smaller or busy pipes.
                if self.pipe_bytes + len(data) > (2048 if intermediate else 3072):
                    return
                self._write_pipe(line + os.linesep)
                self.pipe_bytes += len(data)
            else:
                print(line, file=self.stream, flush=True)
        except (OSError, ValueError):
            self.disabled = True


def _cmd_analyze(args: argparse.Namespace, progress) -> int:
    import threading

    from vibecut.analysis import AnalysisConfig, parse_focus
    from vibecut.analysis.errors import AnalysisError
    from vibecut.analysis.focus import FocusError
    from vibecut.analysis.sampling import parse_sample_time
    from vibecut.analysis.service import DEFAULT_MODEL, analyze, prepare_model
    from vibecut.analysis.transport import validate_endpoint
    from vibecut.media.recovery import proxy_inputs

    if args.model is not None and not args.model.strip():
        raise ValueError("--model 不能为空，请填写模型 ID 或省略此参数")
    try:
        validate_endpoint(args.endpoint)
    except AnalysisError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    priority = "person" if args.person_priority else ("scenery" if args.scenery_priority else None)
    try:
        focus = parse_focus(args.focus, priority=priority, target_duration_s=args.target_duration)
    except FocusError as exc:
        print(f"error: --focus: {exc}", file=sys.stderr)
        return EXIT_USAGE
    config = AnalysisConfig(
        endpoint=args.endpoint, model_id=args.model if args.model is not None or args.command == "autocut" else DEFAULT_MODEL,
        samples=args.samples, max_model_requests=args.max_requests, model_timeout_s=args.timeout,
        max_images_per_request=args.images_per_request, total_model_budget_s=args.model_budget,
        allow_jit_load=args.allow_jit_load,
        marked_times=tuple(parse_sample_time(t) for t in args.at or ()),
    )

    tools = _resolve_tools()
    if tools is None:
        return EXIT_TOOLS

    autocut = args.command == "autocut"
    check_output = None
    if autocut:
        project, out, new_project, folder, check_output = _autocut_project(args)
    else:
        out = args.out
        if out is not None and out.exists():
            print(f"error: output already exists (never overwritten): {out}", file=sys.stderr)
            return EXIT_CONFLICT
        project = _load_project(args)

    # Hold the project job lock from probe through revision-checked publication.
    with project.exclusive_lock(timeout_s=0):
        project.check_revision()
        if autocut:
            print(f"检查全景原片  {args.input}", flush=True)
        source, code = _probe_or_exit(args.input, tools, args.projection)
        if source is None:
            return code
        if config.marked_times:
            config.sampling_for(source)  # Check frame boundaries and capacity before registering the source.
        prepared = None
        cancel_event = threading.Event()
        if autocut:
            project.check_revision()
            check_output(before_analysis=True)
            source, changed = _stage_autocut_source(project, source, new_project)
            print("确认本机视觉模型", flush=True)
            from contextlib import closing
            from vibecut.analysis.edge_inputs import EdgeInputs
            try:
                with closing(EdgeInputs()) as inputs:
                    inputs.rewind(args.input)
                    prepared = prepare_model(config, cancel_event=cancel_event)
                    inputs.verify()
            except AnalysisError as exc:
                if exc.stage == "source":
                    print("检查模型期间原片有变化，请核对原片再试", file=sys.stderr)
                    return EXIT_CONFLICT
                print(f"试剪前检查失败 [{exc.code}] {exc}。请核对 --endpoint 和 --model，原名可重试。", file=sys.stderr)
                return EXIT_RENDER
            project.check_revision()
            check_output(before_analysis=True)
            print(f"将请求模型 {prepared.info['id']!r}", flush=True)
            args.output.parent.mkdir(parents=True, exist_ok=True)
            if changed:
                project.save()
            check_output(before_analysis=True)
            print(f"工程  {project.path}  分析重点与候选镜头", flush=True)
        else:
            project.check_source_content(source)
        cache, asset = proxy_inputs(project, source.source_id)

        try:
            clock = source.video.fps if autocut and args.source_fps else project.fps
            result = analyze(source, asset, tools, cache, config, focus, cancel_event=cancel_event,
                             project_fps=clock, coverage=args.coverage, prepared=prepared,
                             on_progress=progress)
        except KeyboardInterrupt:
            cancel_event.set()
            print("cancelled", file=sys.stderr)
            return EXIT_RENDER

        project.check_revision()
        payload = result.to_json()
        if out is not None and not _write_result_noclobber(
                out, payload, before_publish=project.check_revision, check_output=check_output):
            print(f"error: output already exists (never overwritten): {out}", file=sys.stderr)
            return EXIT_CONFLICT

        if autocut:
            check_output()
            status = result.status
            if status == "succeeded" and result.plan_status == "empty":
                status = "没有可预览的选片"
            print(f"分析状态  {status}  记录  {out}", flush=True)
        if args.json:
            print(_stdout_json(payload, indent=1))
        else:
            _print_analysis_summary(result)
        code = _analysis_exit_code(result)
        if (result.status == "failed" and source.source_id in project.sources
                and any(d.get("code") == "asset-decode" or (
                    "effective_samples" not in result.metering.budget
                    and d.get("stage") in ("asset-geometry", "extraction", "io")
                    and d.get("code") not in ("timeout", "cancelled", "incomplete")
                ) for d in result.diagnostics)):
            _proxy_help(source.source_id)
        if not autocut:
            return code
        if code != EXIT_OK:
            print("未生成预览。排除上述问题后请换一个新输出名重试。", file=sys.stderr)
            return code
        check_output()
        return _preview_analysis_locked(args, project, tools, payload, out, folder)


def _analysis_exit_code(result):
    if result.status == "ai-unavailable":
        diag = result.diagnostics[0] if result.diagnostics else {}
        print(f"AI 不可用（stage={diag.get('stage')} code={diag.get('code')}）：{diag.get('message', '')}", file=sys.stderr)
        print("可人工审阅候选窗口后手动剪辑；本工具不提供规则兑底冒充 AI。", file=sys.stderr)
        return EXIT_RENDER
    if result.status in ("cancelled", "failed"):
        for d in result.diagnostics:
            print(f"analysis {d.get('status', d.get('stage'))}: {d}", file=sys.stderr)
        return EXIT_RENDER
    return EXIT_OK


def _cmd_track_subject(args: argparse.Namespace) -> int:
    from dataclasses import replace
    from time import monotonic

    from vibecut.analysis.errors import AnalysisError
    from vibecut.analysis.views import ViewSpec
    from vibecut.core.cache import CacheError
    from vibecut.core.contracts import CameraPath
    from vibecut.director.path import follow_sequence
    from vibecut.director.service import TRACK_HEIGHT, TRACK_WIDTH, track_subject
    from vibecut.media.ffmpeg import FFmpegMissingError
    from vibecut.media.probe import ArtifactValidationError, ProbeError
    from vibecut.media.proxy import ensure_proxy
    from vibecut.media.recovery import proxy_inputs
    from vibecut.render.static import ExportError

    tools = _resolve_tools()
    if tools is None:
        return EXIT_TOOLS
    if args.output.exists():
        print(f"error: output already exists (never overwritten): {args.output}", file=sys.stderr)
        return EXIT_CONFLICT
    if not 0 < args.timeout <= 900:
        raise ValueError("--timeout must be in (0,900]")
    try:
        seed = json.loads(args.seed.read_text(encoding="utf-8"))
        start, end = _parse_time(seed["start"]), _parse_time(seed["end"])
        bbox = tuple(float(v) for v in seed["bbox"])
        view = ViewSpec.from_json(seed["view"])
        if view.width * TRACK_HEIGHT != view.height * TRACK_WIDTH:
            raise ValueError("seed view must have 16:9 aspect")
        view = replace(view, width=TRACK_WIDTH, height=TRACK_HEIGHT)
        manual = CameraPath.from_json(seed["manual_camera"]) if "manual_camera" in seed else None
    except (KeyError, TypeError, ZeroDivisionError, OverflowError) as exc:
        raise ValueError(f"invalid subject seed JSON: {exc}") from exc

    project = _load_project(args)
    with project.exclusive_lock(timeout_s=0):
        project.check_revision()
        source = project.sources.get(args.source_id)
        if source is None:
            raise ValueError("source ID is absent from the project")
        if ((end - start) * project.fps).denominator != 1:
            raise ValueError("shot duration must contain whole project output frames")
        cache, proxy = proxy_inputs(project, source.source_id)
        cancel_event = threading.Event()
        asset = None
        deadline = monotonic() + args.timeout
        try:
            asset = ensure_proxy(source, tools, cache, registered=proxy, timeout_s=args.timeout,
                                 cancel_event=cancel_event)
            declared_asset = seed.get("asset_id")
            if declared_asset is not None and declared_asset != asset.asset_id:
                raise ValueError("seed belongs to a different normalized asset")
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise AnalysisError("tracking timed out preparing the proxy", stage="director", code="timeout")
            points = track_subject(source, asset, tools, start=start, end=end, view=view, seed_bbox=bbox,
                                   tracking_method=args.tracker, timeout_s=remaining, cancel_event=cancel_event)
            plan, diagnostics = follow_sequence(source.source_id, start, end, project.fps, view, points,
                                                aspect=args.aspect, manual=manual, audio=not args.no_audio)
            plan.validate_sources(project.sources)
            if deadline - monotonic() <= 0:
                raise AnalysisError("tracking timed out before publication", stage="director", code="timeout")
        except (AnalysisError, CacheError, ExportError, ArtifactValidationError, ProbeError, FFmpegMissingError) as exc:
            print(f"tracking failed: {exc}", file=sys.stderr)
            if asset is None or getattr(exc, "stage", None) == "asset-geometry":
                _proxy_help(source.source_id)
            return EXIT_RENDER
        except KeyboardInterrupt:
            cancel_event.set()
            print("tracking cancelled", file=sys.stderr)
            return EXIT_RENDER

        project.check_revision()
        payload = plan.to_json()
        payload["tracking"] = {
            "algorithm": f"{args.tracker}-follow-v1",
            "asset_id": asset.asset_id,
            "seed_view": view.to_json(),
            "seed_bbox": bbox,
            **diagnostics,
            "observations": [
                {"time": str(p.time), "yaw": p.yaw, "pitch": p.pitch, "confidence": p.confidence, "status": p.status}
                for p in points
            ],
        }
        def check_publication():
            project.check_revision()
            if monotonic() >= deadline:
                raise TimeoutError("tracking timed out before publication")

        if not _write_result_noclobber(args.output, payload, before_publish=check_publication):
            print(f"error: output already exists (never overwritten): {args.output}", file=sys.stderr)
            return EXIT_CONFLICT
    print(f"Tracking draft saved. needs_review={diagnostics['needs_review']}")
    return EXIT_OK


def _print_analysis_summary(result) -> None:
    m = result.metering
    plan = result.plan
    if m.budget.get("marked_times"):
        from vibecut.analysis.views import default_view_set

        used = {e.time_rel for s in plan.segments for e in s.evidence} if plan else set()
        total = len(default_view_set())
        for fraction in m.budget["marked_times"]:
            t = Fraction(fraction)
            count = sum(o.time_rel == t for o in result.observations)
            status = "已作选片依据" if t in used else "未作选片依据"
            print(f"标记原片帧  {t} 秒  已观察 {count}/{total} 个方向  {status}")
    if plan is not None:
        print(f"选片状态: {plan.status}  片段 {len(plan.segments)} 段  "
              f"总时长 {float(plan.total_duration_s):.1f}s / 目标 {float(plan.target_duration_s):.1f}s")
        for note in result.diagnostics:
            if note.get("stage") == "coverage":
                print(f"  {note['message']}")
        if plan.shortfall_reason:
            print(f"  说明: {plan.shortfall_reason}")
        for s in plan.segments:
            ev = ", ".join(e.candidate_id for e in s.evidence)
            print(f"  {s.segment_id}  {float(s.cut_in_rel):.2f}s-{float(s.cut_out_rel):.2f}s  "
                  f"view={s.view_id}  相关度 {s.relevance:.2f}  证据[{ev}]  理由: {s.reason[:60]}")
    print(f"候选窗口 {len(result.candidates)} 个（供人工审阅，含非 AI 廉价特征来源）")
    print(f"计量: 推理请求 {m.request_count} 次（重试 {m.retry_count}），探测 {sum(r.get('kind') == 'probe' for r in m.requests)} 次，模型耗时 {m.model_time_s:.1f}s，"
          f"缓存 cheap={m.cache.get('cheap_features')} 观察命中={m.cache.get('observation_batches_hit', 0)} "
          f"未命中={m.cache.get('observation_batches_miss', 0)} 选片={m.cache.get('selection')}")


def main(argv: Optional[Sequence[str]] = None, *, expected_project: tuple[str, str] | None = None,
         analysis_reader: Callable | None = None) -> int:
    parser = _build_parser()
    args = parser.parse_args(argv)
    args.expected_project = expected_project
    args.analysis_reader = analysis_reader
    timeout = getattr(args, "timeout", None)
    if timeout is not None and not (math.isfinite(timeout) and timeout > 0):
        parser.error(f"{args.command} --timeout must be a positive finite number of seconds, got {timeout}")
    if args.command == "autocut" or (args.command == "analyze" and not args.json):
        with _AnalysisProgress() as progress:
            if progress is not None and progress.pipe is not None and not progress.merged:
                from contextlib import redirect_stderr

                # Keep writes nonblocking through cancellation, failure and
                # publication. A caller may wait for exit before draining stderr.
                with redirect_stderr(progress):
                    return _dispatch(args, progress)
            return _dispatch(args, progress)
    return _dispatch(args)


def _dispatch(args, progress=None):
    from vibecut.core.project import ProjectError

    handlers = {
        "init": _cmd_init,
        "inspect": _cmd_inspect,
        "add-source": _cmd_add_source,
        "relink": _cmd_relink,
        "rebuild-proxy": _cmd_rebuild_proxy,
        "add-x6": _cmd_add_x6,
        "export": _cmd_export,
        "check-model": _check_local_model,
        "cast-candidates": _cmd_cast_candidates,
        "track-subject": _cmd_track_subject,
        "render-sequence": _cmd_sequence,
        "shots": _cmd_shots,
        "observations": _cmd_observations,
        "recut": _cmd_sequence,
        "assemble": _cmd_sequence,
    }
    try:
        if getattr(args, "pick", None):
            args.from_analysis = True
            if args.portrait_framing not in (None, "center"):
                raise ValueError("--pick 使用所选画面的中心机位，请去掉 --portrait-framing")
        if getattr(args, "portrait_framing", None) and (
                args.aspect != "9:16" or (args.command != "autocut" and not args.from_analysis)):
            raise ValueError("--portrait-framing 仅适用于 autocut 或 render-sequence --from-analysis 的 --aspect 9:16")
        if args.command in ("analyze", "autocut"):
            return _cmd_analyze(args, progress)
        return handlers[args.command](args)
    except ProjectError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_CONFLICT
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    except OSError as exc:
        print(f"I/O failed: {exc}", file=sys.stderr)
        return EXIT_RENDER
    except KeyboardInterrupt:
        print("interrupted", file=sys.stderr)
        return EXIT_RENDER


def console_main() -> int:
    """Finish the CLI's own stream while we still control the exit code."""
    # Keep the caller's encoding. Redirected consoles may be unable to
    # represent a path even though the OS and project can store it.
    if (sys.stdout is sys.__stdout__ and sys.stdout is not None
            and sys.stdout.errors in ("strict", "surrogateescape")):
        sys.stdout.reconfigure(errors="backslashreplace")
    try:
        status = main()
    except OSError:
        # The diagnostic itself can fail when stderr shares a closed pipe.
        status = EXIT_RENDER
    for stream in (sys.stdout, sys.stderr):
        if stream is None:
            continue
        try:
            stream.flush()
        except OSError:
            # A second flush during interpreter shutdown would exit 120.
            # Never close an embedding application's stream in main(argv).
            try:
                stream.close()
            except OSError:
                pass
            if status == EXIT_OK:
                status = EXIT_RENDER
    return status


if __name__ == "__main__":
    sys.exit(console_main())
