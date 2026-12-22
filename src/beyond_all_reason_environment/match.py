"""Run one match, with or without graphics, and return its result."""

import functools
import json
import os
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from .engine_configuration import GraphicsConfiguration
from .flat_map import ensure_flat_map
from .game_extension import ARCHIVE_FOLDER_NAME, extension_game_name, write_game_extension
from .installation import GAME_DATA_DIRECTORY, GRAPHICAL_EXECUTABLE, HEADLESS_EXECUTABLE, REPOSITORY_ROOT
from .start_script import FRAMES_PER_SECOND, MatchConfiguration, build_start_script
from .video_recording import FRAMES_LINK, capture_interval, prepare_video_frames, start_video_recording

RUNS_DIRECTORY = REPOSITORY_ROOT / "runs"
LUA_WIDGETS_DIRECTORY = Path(__file__).parent / "lua" / "widgets"
# Written there by lua/widgets/match_result_reporter.lua, then moved to the top of the run folder.
ENGINE_RESULT_PATH = Path("LuaUI") / "Config" / "match_result.json"
RESULT_FILE_NAME = "match_result.json"
# The engine records replays into demos/<date>_<map>_<engine>.sdfz; moved to the top of the run folder.
REPLAY_FILE_NAME = "replay.sdfz"
# Everything else the engine writes in the run folder is deleted after the match, unless keep_engine_files.
KEPT_FILE_NAMES = {"script.txt", "engine_output.log", RESULT_FILE_NAME, REPLAY_FILE_NAME, "charts", "overview.png"}


@dataclass
class MatchResult:
    # "victory", "draw", "timeout" (maximum game time reached) or "crash" (no result written).
    outcome: str
    # Index of the winning player in MatchConfiguration.players, only for a victory.
    winner: int | None
    game_frames: int | None
    wall_clock_seconds: float
    run_directory: Path
    # One dictionary per player, in the order of MatchConfiguration.players: final engine statistics
    # (metalProduced, damageDealt, unitsKilled...) and units alive at the end (unitsAlive).
    team_statistics: list[dict] = field(default_factory=list)
    # One list per player: engine statistics every 16 seconds of game time, cumulative values,
    # with "time" in seconds. Used by plots.py.
    team_history: list[list[dict]] = field(default_factory=list, repr=False)
    replay_path: Path | None = None
    # One {"x": ..., "z": ...} per player (map coordinates, None if unknown), and the map size {"sizeX", "sizeZ"}.
    start_positions: list[dict | None] = field(default_factory=list)
    map_size: dict | None = None

    @property
    def game_minutes(self) -> float | None:
        return None if self.game_frames is None else self.game_frames / FRAMES_PER_SECOND / 60

    @property
    def speed_factor(self) -> float | None:
        return None if self.game_frames is None else self.game_frames / FRAMES_PER_SECOND / self.wall_clock_seconds


# Window size when GraphicsConfiguration.fullscreen is False.
WINDOW_SIZE = (1600, 900)
GRAPHICS_WIDGET = Path(__file__).parent / "lua" / "graphics_widgets" / "graphics_settings.lua"

# On laptops with hybrid graphics, render on the NVIDIA card instead of the integrated one (about 2x faster).
# Offloading goes through GLX, hence X11 (XWayland under Wayland).
NVIDIA_OFFLOAD_ENVIRONMENT = {
    "__NV_PRIME_RENDER_OFFLOAD": "1",
    "__GLX_VENDOR_LIBRARY_NAME": "nvidia",
    "__VK_LAYER_NV_optimus": "NVIDIA_only",
    "SDL_VIDEODRIVER": "x11",
}

# OpenGL driver of NixOS (NVIDIA or Mesa).
SYSTEM_OPENGL_LIBRARY_DIRECTORY = "/run/opengl-driver/lib"


@functools.cache
def graphics_library_path() -> str:
    """SDL2, X11 and OpenAL for the graphical engine, which NixOS does not expose globally.

    Inside `nix develop` they come from an environment variable; anywhere else (conda, plain Python)
    they are built once by Nix from flake.nix and then reused from the Nix store. Without Nix (another
    distribution: Debian, 2026-12-03), the system's libraries are found by the loader: nothing to add.
    """
    path = os.environ.get("BEYOND_ALL_REASON_GRAPHICS_LIBRARY_PATH")
    if path is None and shutil.which("nix") is None:
        return ""
    if path is None:
        output = subprocess.run(
            ["nix", "build", "--no-link", "--print-out-paths", f"{REPOSITORY_ROOT}#graphics-libraries"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
        path = f"{output}/lib"
    return f"{path}:{SYSTEM_OPENGL_LIBRARY_DIRECTORY}"


# An engine without a window keeps no memory pool for its images: ~0.4 GB of the ~4.2 GB of an engine.
# HangTimeout: the engine's watchdog stops an engine whose main thread waits more than this many seconds (60 by
# default). A training's engine waits for its next action through the learner's update and the checkpoint: 44 s of
# update plus ~15 s of checkpoint stopped every engine at 60 s (2026-12-02).
# WorkerThreadCount: the engine's thread pool, the main thread included. By default the engine takes one worker per
# core (19 on a 40-thread machine): with many engines side by side, hundreds of threads compete and the system spends
# a third of the CPU switching them. Measured on 40 threads (2026-12-04), random actions, agent steps per second:
# 12 engines 1811 by default, 4275 with 2 (one worker), 4185 with 1; 16 engines 1410 by default, 5024 with 2; with 2,
# 20 engines 5340, 24 5337, 28 4835, 32 3990. 2 engines (a desktop): 575 by default, 815 with 2.
HEADLESS_ENGINE_SETTINGS = {"TextureMemPoolSize": "0", "HangTimeout": "600", "WorkerThreadCount": "2"}


def engine_settings(graphics: GraphicsConfiguration) -> dict[str, str]:
    """Engine settings (springsettings.cfg) for the window and the sound."""
    if graphics.fullscreen:
        # A borderless window at the desktop's resolution (0), more reliable than exclusive full screen with
        # hybrid graphics.
        window = {"Fullscreen": "0", "WindowBorderless": "1", "WindowPosX": "0", "WindowPosY": "0"}
        window |= {"XResolutionWindowed": "0", "YResolutionWindowed": "0"}
    else:
        width, height = WINDOW_SIZE
        window = {"Fullscreen": "0", "XResolutionWindowed": str(width), "YResolutionWindowed": str(height)}
    return {
        **window,
        "Sound": "1" if graphics.sound else "0",
        # The system's cursor, out of the window's image (the videos): with the interface presets that hide things.
        "HardwareCursor": "0" if graphics.interface == "complete" else "1",
        "CamSpringLockCardinalDirections": "1" if graphics.lock_cardinal_directions else "0",
    }


def graphical_environment(write_directory: Path, graphics: GraphicsConfiguration) -> dict[str, str]:
    """Environment and window settings for the graphical engine binary, writing into ``write_directory``."""
    settings = engine_settings(graphics)
    (write_directory / "springsettings.cfg").write_text(
        "".join(f"{key} = {value}\n" for key, value in settings.items())
    )
    environment = {
        **os.environ,
        "SPRING_DATADIR": str(GAME_DATA_DIRECTORY),
        "LD_LIBRARY_PATH": ":".join(filter(None, [graphics_library_path(), os.environ.get("LD_LIBRARY_PATH")])),
    }
    if shutil.which("nvidia-smi") is not None:
        environment.update(NVIDIA_OFFLOAD_ENVIRONMENT)
    return environment


def _tidy_run_directory(run_directory: Path, keep_engine_files: bool) -> None:
    """Move the result and the replay to the top of the run folder, then delete the engine's other files."""
    engine_result = run_directory / ENGINE_RESULT_PATH
    if engine_result.exists():
        shutil.move(engine_result, run_directory / RESULT_FILE_NAME)
    replays = sorted((run_directory / "demos").glob("*.sdfz"))
    if replays:
        shutil.move(replays[-1], run_directory / REPLAY_FILE_NAME)
    if keep_engine_files:
        return
    for path in run_directory.iterdir():
        if path.name in KEPT_FILE_NAMES:
            continue
        if path.is_dir() and not path.is_symlink():  # the frames of a video: a link
            shutil.rmtree(path)
        else:
            path.unlink()


def write_graphics_widget(widgets_directory: Path, graphics: GraphicsConfiguration) -> None:
    """The widget of lua/graphics_widgets/ with the camera keys, the closing delay and the hidden widgets of
    ``graphics``."""
    text = GRAPHICS_WIDGET.read_text()
    text = text.replace('local CAMERA_KEYS = ""\n', f'local CAMERA_KEYS = "{graphics.camera_keys or ""}"\n')
    delay = -1 if graphics.close_delay_seconds is None else graphics.close_delay_seconds
    text = text.replace("local CLOSE_DELAY_SECONDS = -1\n", f"local CLOSE_DELAY_SECONDS = {delay:g}\n")
    rotation = "true" if graphics.right_button_rotation else "false"
    text = text.replace("local RIGHT_BUTTON_ROTATION = false\n", f"local RIGHT_BUTTON_ROTATION = {rotation}\n")
    text = text.replace(
        "local ROTATION_SPEED = 0.003\n", f"local ROTATION_SPEED = {graphics.camera_rotation_speed:g}\n"
    )
    for axis, inverted in (
        ("HORIZONTAL", graphics.invert_horizontal_rotation),
        ("VERTICAL", graphics.invert_vertical_rotation),
    ):
        sign = -1 if inverted else 1
        text = text.replace(f"local {axis}_ROTATION_SIGN = 1\n", f"local {axis}_ROTATION_SIGN = {sign}\n")
    hidden = ", ".join(json.dumps(name) for name in graphics.all_hidden_widgets)
    text = text.replace("local HIDDEN_WIDGETS = {}\n", f"local HIDDEN_WIDGETS = {{ {hidden} }}\n")
    text = text.replace('local INTERFACE = "complete"\n', f'local INTERFACE = "{graphics.interface}"\n')
    if graphics.video_path is not None:
        text = text.replace('local VIDEO_FRAMES = ""\n', f'local VIDEO_FRAMES = "{FRAMES_LINK}"\n')
        text = text.replace("local CAPTURE_INTERVAL = 1\n", f"local CAPTURE_INTERVAL = {capture_interval(graphics)}\n")
    (widgets_directory / GRAPHICS_WIDGET.name).write_text(text)


def dying_with_parent(command: list[str]) -> list[str]:
    """``command`` run so that it is killed when the process that starts it dies, even killed (SIGKILL).

    An engine left behind (an RLlib env runner killed by Ray when the memory is full, a training stopped by force)
    keeps ~4.3 GB until killed by hand. setpriv (util-linux) sets the Linux parent death signal, then runs the
    command; Popen's preexec_fn could set it too, but is not safe in a process with threads, like Ray's workers.
    Without setpriv the command runs as is.
    """
    setpriv = shutil.which("setpriv")
    return [setpriv, "--pdeathsig", "KILL", *command] if setpriv else command


def start_engine(
    configuration: MatchConfiguration, run_directory: Path, graphics: GraphicsConfiguration | None = None
) -> subprocess.Popen:
    """Prepare ``run_directory`` (widgets, game extension, start script) and start the engine on it without waiting.

    With ``graphics.show`` a window shows the game, recorded into ``graphics.video_path`` when it is given. The engine
    output goes to engine_output.log in the run folder.
    """
    shown = graphics is not None and graphics.show
    executable = GRAPHICAL_EXECUTABLE if shown else HEADLESS_EXECUTABLE
    if not executable.exists():
        raise FileNotFoundError("Engine missing: run scripts/download_game_data.py first.")
    run_directory.mkdir(parents=True, exist_ok=True)

    widgets_directory = run_directory / "LuaUI" / "Widgets"
    widgets_directory.mkdir(parents=True, exist_ok=True)
    for widget in LUA_WIDGETS_DIRECTORY.glob("*.lua"):
        shutil.copy(widget, widgets_directory)

    uses_game_extension = configuration.game_version == extension_game_name()
    if uses_game_extension:
        write_game_extension(run_directory, without_effect_textures=not shown and not configuration.record_replay)
    if shown:
        # In the game extension, the graphics widget is a widget of the game: Beyond All Reason lets only those
        # disable other widgets (the interface presets). Otherwise a user widget, without the presets.
        if uses_game_extension:
            graphics_widgets_directory = run_directory / "games" / ARCHIVE_FOLDER_NAME / "luaui" / "widgets"
            graphics_widgets_directory.mkdir(parents=True, exist_ok=True)
        else:
            graphics_widgets_directory = widgets_directory
        write_graphics_widget(graphics_widgets_directory, graphics)  # pyright: ignore[reportArgumentType]
    if configuration.flat_map_squares is not None:
        ensure_flat_map(configuration.map_name, *configuration.flat_map_squares)

    recording = shown and graphics.video_path is not None  # pyright: ignore[reportOptionalMemberAccess]
    frames_directory = prepare_video_frames(run_directory) if recording else None

    script_path = run_directory / "script.txt"
    script_path.write_text(build_start_script(configuration))

    # The run folder is the write directory (logs, results); the shared game_data folder is read-only.
    if shown:
        environment = graphical_environment(run_directory, graphics)  # pyright: ignore[reportArgumentType]
    else:
        environment = {**os.environ, "SPRING_DATADIR": str(GAME_DATA_DIRECTORY)}
        (run_directory / "springsettings.cfg").write_text(
            "".join(f"{key} = {value}\n" for key, value in HEADLESS_ENGINE_SETTINGS.items())
        )
    with open(run_directory / "engine_output.log", "w") as log_file:
        # The child process keeps its own handle on the log file.
        process = subprocess.Popen(
            dying_with_parent([str(executable), "--isolation", "--write-dir", str(run_directory), str(script_path)]),
            cwd=run_directory,
            env=environment,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
    if frames_directory is not None:
        start_video_recording(process, frames_directory, graphics, run_directory / "video_recording.log")  # pyright: ignore[reportArgumentType]
    return process


def run_match(
    configuration: MatchConfiguration,
    run_directory: Path | None = None,
    graphics: GraphicsConfiguration | None = None,
) -> MatchResult:
    """Run a match to the end. With ``graphics.show`` a window shows it, at ``configuration.speed``."""
    if run_directory is None:
        timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        run_directory = RUNS_DIRECTORY / f"{timestamp}_seed{configuration.seed}"
    start_time = time.monotonic()
    start_engine(configuration, run_directory, graphics).wait()
    wall_clock_seconds = time.monotonic() - start_time
    _tidy_run_directory(run_directory, configuration.keep_engine_files)
    return read_match_result(run_directory, len(configuration.players), wall_clock_seconds)


def read_match_result(run_directory: Path, number_of_players: int, wall_clock_seconds: float) -> MatchResult:
    """Build the result of a finished match from its match_result.json ("crash" when it is missing)."""
    replay_path = run_directory / REPLAY_FILE_NAME
    replay = replay_path if replay_path.exists() else None
    result_path = run_directory / RESULT_FILE_NAME
    if not result_path.exists():
        return MatchResult("crash", None, None, wall_clock_seconds, run_directory, replay_path=replay)
    result = json.loads(result_path.read_text())

    # Each player has its own team and ally team, both numbered like the players.
    teams = {int(team): values for team, values in result["teams"].items()}
    team_history = [teams[index]["history"] if index in teams else [] for index in range(number_of_players)]
    team_statistics = [
        {**(history[-1] if history else {}), "unitsAlive": teams[index]["unitsAlive"]} if index in teams else {}
        for index, history in enumerate(team_history)
    ]
    winners = result["winning_ally_teams"]
    if not result["game_over"]:
        outcome, winner = "timeout", None
    elif len(winners) == 1:
        outcome, winner = "victory", winners[0]
    else:
        outcome, winner = "draw", None
    map_information = result.get("map")  # absent from matches played before it was recorded
    return MatchResult(
        outcome,
        winner,
        result["frame"],
        wall_clock_seconds,
        run_directory,
        team_statistics,
        team_history,
        replay,
        start_positions=[teams.get(index, {}).get("startPosition") for index in range(number_of_players)],
        map_size={key: map_information[key] for key in ("sizeX", "sizeZ")} if map_information else None,
    )
