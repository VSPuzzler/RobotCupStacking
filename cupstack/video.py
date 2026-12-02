"""Render a logged comparison episode to MP4, with no API calls.

The episode is replayed in the simulator from its own log: the skills policy gets back the
choices it logged, and the agent baselines get back the replies they logged, on the same
seeded scene. The replay is checked against the logged outcome. Frames are rendered
offscreen (Drake VTK). Wherever the live run waited on the model, the video holds the
frame for the measured latency under a "waiting on <model>" banner, so the clock shows
the estimated episode time (robot motion + model wait) the paper reports.

    python -m cupstack.video results/comparison/pyramid3/skills__transfer__gpt-6-luna__random__s8.json \\
        --out videos/ours.mp4 --title "Ours: skills + Decisions (gpt-6-luna)"

Needs an EGL implementation for offscreen rendering (e.g. apt install libegl1 libegl-mesa0).
"""
import argparse
import json
from pathlib import Path
import subprocess

import numpy as np

W, H, FPS = 1280, 720, 30


# ---------------------------------------------------------------------------------------
# Replay
# ---------------------------------------------------------------------------------------
class Recorder:
    """Samples every plant position at `fps` of simulated time, plus the model-call events."""

    def __init__(self, fps=FPS):
        self.fps, self.frames, self.events, self.sim = fps, [], [], None
        self._next = 0.0

    def attach(self, sim):
        from pydrake.systems.framework import EventStatus
        self.sim = sim

        def monitor(context):
            t = context.get_time()
            if t + 1e-9 >= self._next:
                self.frames.append((t, sim.plant.GetPositions(sim.pctx).copy()))
                self._next += 1.0 / self.fps
            return EventStatus.Succeeded()
        sim.simulator.set_monitor(monitor)


def _patched_sim(recorder):
    """Context manager: every DualArmSim built inside it reports to `recorder`."""
    import contextlib
    from . import executor

    @contextlib.contextmanager
    def cm():
        original = executor.DualArmSim.__init__

        def init(self, *a, **k):
            original(self, *a, **k)
            recorder.attach(self)
        executor.DualArmSim.__init__ = init
        try:
            yield
        finally:
            executor.DualArmSim.__init__ = original
    return cm()


class ReplayDecisions:
    """Decisions client that returns the logged choices in order (skills policy)."""
    accepts_task_text = True

    def __init__(self, run, recorder):
        from .decisions import Decision
        self.rows = [r for r in run["decision_log"] if "choice" in r and not r.get("forced")]
        self.recorder, self.Decision, self.i = recorder, Decision, 0

    def next_action(self, observation, options, task_text=None):
        r = self.rows[self.i]
        self.i += 1
        if r["choice"] not in options:
            raise RuntimeError(f"replay diverged: {r['choice']} not offered ({sorted(options)})")
        arm = observation.get("active_arm")          # fixed-plan observations name the active arm
        where = f"  ({arm} arm, {observation.get('active_cup')})" if arm else ""
        self.recorder.events.append({"t": self.recorder.sim.time, "latency": r["api_latency_s"],
                                     "label": f"{pretty(r['choice'])}{where}   (p = {r['p_choice']:.2f})",
                                     "choice": r["choice"], "probabilities": r["probabilities"],
                                     "arm": arm})
        return self.Decision(r["choice"], r["p_choice"], r["api_confidence"], r["probabilities"],
                             r["api_latency_s"], r.get("response_id"), r.get("usage"))


class ReplayLLM:
    """Responses stand-in that returns the logged replies in order (agent baselines)."""

    def __init__(self, run, recorder):
        from .agent_llm import CallRecord
        self.rows = [r for r in run["decision_log"] if "reply" in r]
        self.recorder, self.CallRecord, self.model, self.i = recorder, CallRecord, run["comparison"]["model"], 0

    def complete_json(self, prompt, schema_name, schema):
        r = self.rows[self.i]
        self.i += 1
        reply = r["reply"]
        if "commands" in reply:
            label = f"{len(reply['commands'] or [])} commands: {(reply.get('note') or '')}"
        else:
            label = f"program: {(reply.get('note') or '')}"
        self.recorder.events.append({"t": self.recorder.sim.time, "latency": r["api_latency_s"],
                                     "label": label})
        return json.loads(json.dumps(reply)), self.CallRecord(self.model, 0.0)


def replay(run):
    """Re-run a logged episode offline. Returns (recorder, replayed result, task)."""
    from .compare import scene
    c = run["comparison"]
    task = scene(c["task"], c["seed"], c["starts"])
    if {k: list(v) for k, v in task.starts.items()} != c["start_xy"]:
        raise RuntimeError("seeded scene does not match the logged start positions")
    rec = Recorder()
    with _patched_sim(rec):
        if c["condition"] == "fixed_plan":
            from .decision_stack import run as run_fixed
            out = run_fixed(ReplayDecisions(run, rec), max_decisions=150, verbose=False, task=task)
        elif c["condition"] == "skills":
            from .skill_stack import load_library, run as run_skills
            from .compare import library_path
            lib = load_library(str(library_path(c["task"], c["variant"])))
            out = run_skills(ReplayDecisions(run, rec), lib, task, verbose=False,
                             obs_noise=c.get("obs_noise", 0.0), noise_seed=10_000 + c["seed"])
        else:
            from .agent_stack import run as run_agent
            out = run_agent(ReplayLLM(run, rec), task, c["condition"].removeprefix("agent_"),
                            c["variant"], verbose=False)
    if bool(out["success"]) != bool(run["metrics"]["success"]):
        raise RuntimeError(f"replay outcome {out['success']} differs from the log "
                           f"({run['metrics']['success']})")
    return rec, out, task


# ---------------------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------------------
def look_at(eye, target):
    from pydrake.all import RigidTransform, RotationMatrix
    eye, target = np.asarray(eye, float), np.asarray(target, float)
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    return RigidTransform(RotationMatrix(np.column_stack([x, np.cross(z, x), z])), eye)


class Renderer:
    def __init__(self, task, eye=(1.40, -0.34, 0.80), target=(0.28, 0.0, 0.16), width=W, height=H):
        from pydrake.all import (CameraInfo, ClippingRange, ColorRenderCamera, MakeRenderEngineVtk,
                                 RenderCameraCore, RenderEngineVtkParams, RigidTransform)
        from .scene import build_scene
        self.scene = build_scene(task.starts, None, cup_specs=task.cups, gripper=task.gripper)
        self.ctx = self.scene.diagram.CreateDefaultContext()
        sg = self.scene.scene_graph
        self.sg, self.sgc = sg, sg.GetMyMutableContextFromRoot(self.ctx)
        params = RenderEngineVtkParams()
        params.default_clear_color = [0.96, 0.96, 0.95]
        sg.AddRenderer(self.sgc, "vtk", MakeRenderEngineVtk(params))
        core = RenderCameraCore("vtk", CameraInfo(width, height, np.radians(42)), ClippingRange(0.05, 10),
                                RigidTransform())
        self.camera = ColorRenderCamera(core, False)
        self.X = look_at(eye, target)
        self.pctx = self.scene.plant.GetMyMutableContextFromRoot(self.ctx)

    def frame(self, q):
        self.scene.plant.SetPositions(self.pctx, q)
        query = self.sg.get_query_output_port().Eval(self.sgc)
        return np.array(query.RenderColorImage(self.camera, self.sg.world_frame_id(), self.X).data[:, :, :3])


def _font(size, bold=False):
    from PIL import ImageFont
    for path in (f"/usr/share/fonts/opentype/inter/Inter-{'SemiBold' if bold else 'Regular'}.otf",
                 f"/usr/share/fonts/truetype/dejavu/DejaVuSans{'-Bold' if bold else ''}.ttf"):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default(size)


def overlay(img, title, subtitle, clock, status, waiting, stats):
    from PIL import Image, ImageDraw
    im = Image.fromarray(img).convert("RGBA")
    layer = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.rectangle([0, 0, W, 78], fill=(20, 20, 20, 200))
    d.text((28, 14), title, font=_font(28, True), fill=(255, 255, 255, 255))
    d.text((28, 48), subtitle, font=_font(18), fill=(205, 205, 205, 255))
    d.text((W - 28, 14), clock, font=_font(28, True), fill=(255, 255, 255, 255), anchor="ra")
    d.text((W - 28, 48), stats, font=_font(18), fill=(205, 205, 205, 255), anchor="ra")
    if status:
        colour = (214, 120, 20, 225) if waiting else (25, 70, 130, 205)
        d.rectangle([0, H - 64, W, H], fill=colour)
        text = status if len(status) <= 92 else status[:91].rstrip() + "\u2026"
        d.text((28, H - 32), text, font=_font(24, waiting), fill=(255, 255, 255, 255), anchor="lm")
    return np.array(Image.alpha_composite(im, layer).convert("RGB"))


def end_card(img, headline, lines, good):
    from PIL import Image, ImageDraw
    im = Image.fromarray(img).convert("RGBA")
    layer = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.rectangle([0, 0, W, H], fill=(15, 15, 15, 170))
    d.text((W // 2, H // 2 - 70), headline, font=_font(52, True),
           fill=(110, 220, 140, 255) if good else (245, 110, 90, 255), anchor="mm")
    for i, line in enumerate(lines):
        d.text((W // 2, H // 2 + 5 + 40 * i), line, font=_font(26), fill=(240, 240, 240, 255), anchor="mm")
    return np.array(Image.alpha_composite(im, layer).convert("RGB"))


def timeline(frames, events, speed, t0, fps=FPS, show_hold=0.0, t_end=None):
    """Output frames as (index into frames, real elapsed seconds, event index or None, phase, progress).

    Motion advances at `speed` x real time; a model call holds the frame for latency / speed
    (phase "wait"). With show_hold > 0, events that carry option probabilities are then held
    for show_hold seconds of video with the clock stopped (phase "show"), so the decision can
    be read; that pause is not part of the episode time. After t_end (the end of the timed
    episode) the clock stops (phase "settle": the untimed settle check). progress runs 0 -> 1
    within a phase."""
    out, k, waited = [], 0, 0.0
    events = sorted(events, key=lambda e: e["t"])
    step = max(1, int(round(speed)))
    current = None
    for i in range(0, len(frames), step):
        t = frames[i][0]
        if t < t0 - 1e-9:
            continue
        while k < len(events) and events[k]["t"] <= t + 1e-9:
            hold = int(round(events[k]["latency"] * fps / speed))
            for j in range(hold):
                out.append((i, (t - t0) + waited + (j + 1) * speed / fps, k, "wait", (j + 1) / hold))
            waited += events[k]["latency"]
            if show_hold and events[k].get("probabilities"):
                n = int(round(show_hold * fps))
                for j in range(n):
                    out.append((i, (t - t0) + waited, k, "show", (j + 1) / n))
            current = k
            k += 1
        if t_end is not None and t > t_end + 1e-9:
            out.append((i, (t_end - t0) + waited, current, "settle", 0.0))
        else:
            out.append((i, (t - t0) + waited, current, "move", 0.0))
    return out


def pretty(choice):
    """place_free_cup(left,cup_top,s1_0) -> "left arm: cup_top -> s1_0"."""
    name, _, args = choice.partition("(")
    parts = [a.strip() for a in args.rstrip(")").split(",") if a.strip()]
    if len(parts) == 3:
        return f"{parts[0]} arm: {parts[1]} \u2192 slot {parts[2]}"
    return choice if not parts else f"{name} ({', '.join(parts)})"


# Every action the fixed-plan policy can be offered, in a stable display order.
FIXED_PLAN_OPTIONS = ("approach", "lower", "grasp", "lift", "transport", "release", "retreat", "park",
                      "align_x", "align_y", "reobserve")


def decision_panel(img, event, model, progress, reveal, top=6, universe=None, column=None):
    """Probability bars over the offered options; the chosen one highlighted once revealed.

    With `universe`, every action in it is listed in that fixed order; actions not offered at
    this step are drawn greyed at 0.00 (display only: the model never scored them)."""
    from PIL import Image, ImageDraw
    offered = event["probabilities"]
    if universe:
        probs = [(k, offered.get(k, 0.0)) for k in universe] + \
                [(k, p) for k, p in offered.items() if k not in universe]
    else:
        probs = sorted(offered.items(), key=lambda kv: -kv[1])[:top]
    arm = event.get("arm") or event["choice"].partition("(")[2].split(",")[0]
    pw, rh = (column - 40 if column else 560), (32 if universe else 40)
    ph = 70 + rh * len(probs) + (40 if universe else 14)
    # In a side column the panel stays put; otherwise it sits over the acting arm.
    x0 = W - column + 20 if column else (28 if arm != "right" else W - 28 - pw)
    y0 = 96
    im = Image.fromarray(img).convert("RGBA")
    layer = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    d.rounded_rectangle([x0, y0, x0 + pw, y0 + ph], radius=14, fill=(18, 18, 22, 215))
    d.text((x0 + 18, y0 + 14), f"{model} via Decisions API", font=_font(20, True), fill=(255, 255, 255, 255))
    sub = (f"chose 1 of {len(offered)} offered options" if reveal
           else f"scoring {len(offered)} offered options ...")
    d.text((x0 + 18, y0 + 40), sub, font=_font(16), fill=(190, 190, 190, 255))
    label_w = 170 if column else 300
    bar_x, bar_w = x0 + label_w, pw - label_w - 70
    for r, (key, p) in enumerate(probs):
        y = y0 + 70 + r * rh
        chosen = reveal and key == event["choice"]
        greyed = key not in offered
        text_fill = (120, 120, 128, 255) if greyed else (255, 255, 255, 255)
        if chosen:
            d.rounded_rectangle([x0 + 8, y - 4, x0 + pw - 8, y + rh - 8], radius=8, fill=(40, 150, 90, 235))
        d.text((x0 + 18, y + 14), pretty(key), font=_font(17, chosen), fill=text_fill, anchor="lm")
        d.rounded_rectangle([bar_x, y + 6, bar_x + bar_w, y + 22], radius=6, fill=(70, 70, 78, 255))
        fill = int(bar_w * p * min(1.0, progress))
        if fill > 2:
            d.rounded_rectangle([bar_x, y + 6, bar_x + fill, y + 22], radius=6,
                                fill=(255, 255, 255, 255) if chosen else (120, 170, 235, 255))
        d.text((x0 + pw - 18, y + 14), f"{p * min(1.0, progress):.2f}", font=_font(17, chosen),
               fill=text_fill, anchor="rm")
    if universe:
        d.text((x0 + 18, y0 + ph - 22), "grey = not offered at this step (filtered by state)",
               font=_font(15), fill=(150, 150, 158, 255), anchor="lm")
    return np.array(Image.alpha_composite(im, layer).convert("RGB"))


def render(run_path, out_path, title, subtitle=None, speed=2.0, end_hold=3.0, verbose=True,
           show_hold=0.0, panel_after=1.5, all_options=False, panel_column=0):
    run = json.loads(Path(run_path).read_text())
    rec, out, task = replay(run)
    c, m = run["comparison"], run["metrics"]
    model = c["model"]
    t0 = 1.0                                           # after the initial settle, as in the metrics
    # The timed episode ends after the robot's last motion; the final settle check is not timed.
    tl = timeline(rec.frames, rec.events, speed, t0, show_hold=show_hold, t_end=t0 + m["robot_motion_s"])
    # panel_column > 0: the 3D view is rendered narrower and the right `panel_column` pixels
    # are a plain column for the decision panel, so it never covers the robot.
    renderer = (Renderer(task, eye=(1.62, -0.40, 0.92), target=(0.26, 0.0, 0.14), width=W - panel_column)
                if panel_column else Renderer(task))
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{W}x{H}",
           "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20",
           "-movflags", "+faststart", str(out_path)]
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    cache, last = {}, None
    calls_so_far, since = 0, 0
    for n, (i, elapsed, ev, phase, progress) in enumerate(tl):
        waiting = phase == "wait"
        since = 0 if phase not in ("move", "settle") else since + 1
        if i not in cache:
            view = renderer.frame(rec.frames[i][1])
            if panel_column:
                canvas = np.full((H, W, 3), 245, np.uint8)
                canvas[:, :W - panel_column] = view
                view = canvas
            cache = {i: view}
        if ev is not None:
            calls_so_far = ev + 1
        wait_total = sum(e["latency"] for e in rec.events[:calls_so_far]) - (
            rec.events[ev]["latency"] if waiting and ev is not None else 0)
        status = None
        if ev is not None:
            e = rec.events[ev]
            status = (f"Waiting on {model} ...  {e['latency']:.1f} s" if waiting
                      else f"Decision shown (clock paused): {e['label']}" if phase == "show"
                      else "Settle check: cups must stay put (not timed)" if phase == "settle"
                      else f"Executing: {e['label']}")
        stats = f"model calls {calls_so_far}   ·   waited {wait_total:.1f} s   ·   {speed:g}x speed"
        frame = overlay(cache[i], title, subtitle or f"pyramid3, seed {c['seed']}  ·  per-step model {model}",
                        f"{elapsed:5.1f} s", status, waiting, stats)
        if ev is not None and rec.events[ev].get("probabilities") and (
                phase in ("wait", "show") or panel_column   # in a column it never covers the scene
                or (phase == "move" and since < panel_after * FPS)):
            frame = decision_panel(frame, rec.events[ev], model,
                                   progress if phase == "wait" else 1.0,
                                   reveal=phase != "wait" and (phase == "move" or progress > 0.35),
                                   universe=FIXED_PLAN_OPTIONS if all_options and c["condition"] == "fixed_plan"
                                   else None, column=panel_column or None)
        proc.stdin.write(frame.tobytes())
        last = frame
        if verbose and n % 300 == 0:
            print(f"  frame {n}/{len(tl)}", flush=True)
    ok = bool(m["success"])
    if ok:
        headline = f"Stacked in {m['episode_time_s']:.1f} s"
        lines = [f"{m['calls']} model calls  ·  {m['api_time_s']:.1f} s waiting on the model",
                 f"robot motion {m['robot_motion_s']:.1f} s"]
    else:
        from .failures import MODES, classify, terminal
        mode, _ = classify({**run, "_file": str(run_path)})
        headline = "Failed"
        lines = [MODES[mode].capitalize(), f"ended by: {terminal(run)}",
                 f"{m['calls']} model calls  ·  {m['api_time_s']:.1f} s waiting on the model"]
    card = end_card(last, headline, lines, ok)
    for _ in range(int(end_hold * FPS)):
        proc.stdin.write(card.tobytes())
    proc.stdin.close()
    if proc.wait() != 0:
        raise RuntimeError("ffmpeg failed")
    return {"out": str(out_path), "frames": len(tl) + int(end_hold * FPS),
            "seconds": round((len(tl) + end_hold * FPS) / FPS, 1), "replayed_success": bool(out["success"])}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("episode", help="a results/comparison/<task>/*.json episode")
    ap.add_argument("--out", required=True)
    ap.add_argument("--title", required=True)
    ap.add_argument("--subtitle")
    ap.add_argument("--speed", type=float, default=2.0, help="playback speed (integer steps)")
    ap.add_argument("--show-decisions", type=float, default=0.0, metavar="SECONDS",
                    help="pause this long (clock stopped) after each Decisions call to show the options")
    ap.add_argument("--panel-column", type=int, default=0, metavar="PX",
                    help="reserve this many pixels on the right for the decision panel (e.g. 420)")
    ap.add_argument("--all-options", action="store_true",
                    help="fixed-plan episodes: list every action each step, greying the ones not offered")
    args = ap.parse_args()
    print(json.dumps(render(args.episode, args.out, args.title, args.subtitle, args.speed,
                            show_hold=args.show_decisions, all_options=args.all_options,
                            panel_column=args.panel_column), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
