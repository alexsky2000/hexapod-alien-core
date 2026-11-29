import http.server, json, pathlib, re, shutil, socketserver, subprocess, sys, threading, time, urllib.parse, webbrowser

PORT = 8765
ROOT = pathlib.Path(__file__).resolve().parents[1]
RUNS_DIR = ROOT / "runs"
RUNS_DIR.mkdir(parents=True, exist_ok=True)
LOG_PATH = RUNS_DIR / "dashboard_live.log"
STATS_PATH = RUNS_DIR / "bench_history.json"
BEST_MODEL_PATH = RUNS_DIR / "best_champion.zip"
CYCLE_HISTORY_PATH = RUNS_DIR / "continuous_history.json"
HTML_PATH = ROOT / "tools" / "dashboard.html"

CURRENT_PROC = None
CURRENT_LABEL = "Inactif"
LOCK = threading.Lock()
STOP_EVENT = threading.Event()


def next_omni_name():
    nums = []
    for path in RUNS_DIR.rglob("*"):
        if any(part.startswith("_archive") for part in path.relative_to(RUNS_DIR).parts):
            continue
        match = re.match(r"omni_v(\d+)", path.name)
        if match:
            nums.append(int(match.group(1)))
    return f"omni_v{max(nums, default=0) + 1}"

def load_stats():
    if STATS_PATH.exists():
        try:
            return json.loads(STATS_PATH.read_text(encoding="utf-8"))
        except Exception:
            pass
    return {"runs": []}

def save_run_stat(workers, steps, duration_s, fps, model_name):
    data = load_stats()
    data["runs"].append({
        "ts": time.strftime("%H:%M:%S"),
        "workers": int(workers),
        "steps": int(steps),
        "duration_s": round(duration_s, 1),
        "fps": round(fps, 1),
        "model": model_name,
    })
    data["runs"] = data["runs"][-40:]
    STATS_PATH.write_text(json.dumps(data, indent=2), encoding="utf-8")

def _judge_path(model_path):
    return model_path.with_suffix(".judge.json")

def _wave_model_names(base_name, waves):
    if waves == 1:
        return [base_name]
    match = re.fullmatch(r"(.+)_v(\d+)", base_name)
    if match:
        prefix, first_version = match.group(1), int(match.group(2))
        return [f"{prefix}_v{first_version + offset}" for offset in range(waves)]
    return [f"{base_name}_v{wave}" for wave in range(1, waves + 1)]

def _set_process(proc, label):
    global CURRENT_PROC, CURRENT_LABEL
    with LOCK:
        CURRENT_PROC = proc
        CURRENT_LABEL = label

def _run_judge(model_path, label):
    global CURRENT_PROC
    cmd = [
        sys.executable, "-m", "src.hexapod_core.sim.omni_judge", str(model_path)
    ]
    proc = subprocess.Popen(
        cmd, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True
    )
    _set_process(proc, label)
    if STOP_EVENT.is_set():
        proc.terminate()
    output, _ = proc.communicate()
    with LOCK:
        if CURRENT_PROC is proc:
            CURRENT_PROC = None
    if proc.returncode:
        raise RuntimeError(
            f"omni_judge failed for {model_path} (code={proc.returncode}):\n{output}"
        )
    try:
        results = json.loads(output)
    except json.JSONDecodeError as error:
        raise RuntimeError(
            f"omni_judge returned invalid JSON for {model_path}:\n{output}"
        ) from error
    if not isinstance(results, list) or not results:
        raise RuntimeError(f"omni_judge returned no trial results for {model_path}.")
    _judge_path(model_path).write_text(
        json.dumps(results, indent=2) + "\n", encoding="utf-8"
    )
    return results

def _summarize_judge(model_path, results):
    if not isinstance(results, list) or not results:
        raise ValueError(f"Judge results are empty for {model_path}.")
    error_keys = ("mean_abs_vx_error", "mean_abs_vy_error", "mean_abs_wz_error")
    try:
        trial_errors = [
            (
                row.get("trial", f"trial_{index + 1}"),
                sum(float(row[key]) for key in error_keys) / len(error_keys),
            )
            for index, row in enumerate(results)
        ]
        tracking_error = sum(error for _, error in trial_errors) / len(trial_errors)
        mean_torque = sum(float(row["mean_torque_pct"]) for row in results) / len(results)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError(f"Judge results have invalid metrics for {model_path}.") from error
    terminated = any(row.get("terminated") is not False for row in results)
    worst_trial, worst_trial_error = max(trial_errors, key=lambda item: item[1])
    return {
        "model": model_path.relative_to(ROOT).as_posix(),
        "tracking_error": tracking_error,
        "mean_torque_pct": mean_torque,
        "terminated": terminated,
        "eligible": not terminated and mean_torque < 65.0,
        "worst_trial": worst_trial,
        "worst_trial_error": worst_trial_error,
    }

def _verified_champion():
    if BEST_MODEL_PATH.is_file():
        judge_path = _judge_path(BEST_MODEL_PATH)
        if judge_path.is_file():
            summary = _summarize_judge(
                BEST_MODEL_PATH,
                json.loads(judge_path.read_text(encoding="utf-8")),
            )
            if summary["eligible"]:
                return summary
    verified = []
    for model_path in RUNS_DIR.rglob("omni_v*.zip"):
        if any(
            part.startswith("_archive")
            for part in model_path.relative_to(RUNS_DIR).parts
        ):
            continue
        judge_path = _judge_path(model_path)
        if not judge_path.is_file():
            continue
        results = json.loads(judge_path.read_text(encoding="utf-8"))
        summary = _summarize_judge(model_path, results)
        if summary["eligible"]:
            verified.append(summary)
    return min(verified, key=lambda item: item["tracking_error"]) if verified else None

def _champion_snapshot():
    summary = _verified_champion()
    if summary is None:
        return None
    model_path = ROOT / summary["model"]
    return {
        **summary,
        "trials": json.loads(_judge_path(model_path).read_text(encoding="utf-8")),
    }

def _load_cycle_history():
    if not CYCLE_HISTORY_PATH.is_file():
        return []
    history = json.loads(CYCLE_HISTORY_PATH.read_text(encoding="utf-8"))
    if not isinstance(history, list):
        raise ValueError(f"Continuous history must be a list: {CYCLE_HISTORY_PATH}")
    return history

def _append_cycle_history(entry):
    history = _load_cycle_history()
    history.append(entry)
    CYCLE_HISTORY_PATH.write_text(
        json.dumps(history, indent=2) + "\n", encoding="utf-8"
    )

def _promote_champion(model_path):
    shutil.copy2(model_path, BEST_MODEL_PATH)
    shutil.copy2(_judge_path(model_path), _judge_path(BEST_MODEL_PATH))
    model_vecnormalize = model_path.with_suffix(".vecnormalize.pkl")
    champion_vecnormalize = BEST_MODEL_PATH.with_suffix(".vecnormalize.pkl")
    if model_vecnormalize.is_file():
        shutil.copy2(model_vecnormalize, champion_vecnormalize)
    elif champion_vecnormalize.exists():
        champion_vecnormalize.unlink()

def _ranked_summary(evaluate_missing=False, output=None):
    output = sys.stdout if output is None else output
    lines = []

    def report(line=""):
        lines.append(line)
        print(line, file=output, flush=True)

    models = sorted(RUNS_DIR.rglob("*.zip"))
    if evaluate_missing:
        missing = [model for model in models if not _judge_path(model).is_file()]
        for index, model_path in enumerate(missing, start=1):
            report(
                f">>> Evaluation {index}/{len(missing)}: {model_path.relative_to(ROOT)}",
            )
            _run_judge(model_path, f"Evaluation {index}/{len(missing)}")

    summaries = []
    for model_path in models:
        judge_path = _judge_path(model_path)
        if judge_path.is_file():
            results = json.loads(judge_path.read_text(encoding="utf-8"))
            summaries.append(_summarize_judge(model_path, results))
    summaries.sort(key=lambda result: result["tracking_error"])

    report("\n=== Classement des modeles omni ===")
    if not summaries:
        report("Aucun modele evalue.")
        rendered = "\n".join(lines)
        (RUNS_DIR / "omni_ranked_summary.txt").write_text(
            rendered + "\n", encoding="utf-8"
        )
        return rendered
    for rank, result in enumerate(summaries, start=1):
        state = "ELIGIBLE" if result["eligible"] else "non eligible"
        report(
            f"{rank}. {result['model']} | erreur moyenne={result['tracking_error']:.6f} "
            f"| couple moyen={result['mean_torque_pct']:.2f}% "
            f"| terminated={result['terminated']} | {state}"
        )
    champions = [result for result in summaries if result["eligible"]]
    if champions:
        best = min(champions, key=lambda result: result["tracking_error"])
        report(
            f"Meilleur champion: {best['model']} | erreur moyenne="
            f"{best['tracking_error']:.6f} | couple moyen="
            f"{best['mean_torque_pct']:.2f}% | terminated=False"
        )
    else:
        report(
            "Meilleur champion: aucun modele ne respecte terminated=False "
            "et couple moyen < 65%."
        )
    rendered = "\n".join(lines)
    (RUNS_DIR / "omni_ranked_summary.txt").write_text(
        rendered + "\n", encoding="utf-8"
    )
    return rendered

def _run_training_waves(workers, steps, base_name, waves):
    global CURRENT_PROC, CURRENT_LABEL
    start = time.perf_counter()
    names = _wave_model_names(base_name, waves)
    previous_model = None
    try:
        with open(LOG_PATH, "w", encoding="utf-8") as logf:
            logf.write(f">>> Demarrage: {waves} vague(s) pour {base_name}\n\n")
            for index, model_name in enumerate(names, start=1):
                if STOP_EVENT.is_set():
                    logf.write(">>> Arret demande avant la prochaine vague.\n")
                    break
                model_path = RUNS_DIR / model_name / f"{model_name}.zip"
                cmd = [
                    sys.executable, "tools/train_omni_sanity.py",
                    "--steps", str(steps), "--workers", str(workers),
                    "--model", str(model_path.relative_to(ROOT)),
                ]
                if previous_model is not None:
                    cmd.extend(["--resume", str(previous_model.relative_to(ROOT))])
                label = f"Entrainement vague {index}/{waves}: {model_name}"
                logf.write(f">>> {label}\n")
                logf.flush()
                wave_started = time.perf_counter()
                proc = subprocess.Popen(
                    cmd, cwd=ROOT, stdout=logf, stderr=subprocess.STDOUT, text=True
                )
                _set_process(proc, label)
                proc.wait()
                training_duration = max(0.1, time.perf_counter() - wave_started)
                with LOCK:
                    CURRENT_PROC = None
                if STOP_EVENT.is_set():
                    logf.write(">>> Entrainement interrompu par l'utilisateur.\n")
                    break
                if proc.returncode:
                    raise RuntimeError(
                        f"Training wave {index} failed with code {proc.returncode}."
                    )

                _run_judge(model_path, f"Evaluation vague {index}/{waves}: {model_name}")
                save_run_stat(
                    workers, steps, training_duration,
                    steps / training_duration, model_name,
                )
                logf.write(f">>> Resultats du juge sauvegardes: {_judge_path(model_path)}\n")
                if STOP_EVENT.is_set():
                    logf.write(">>> Evaluation interrompue par l'utilisateur.\n")
                    break
                _ranked_summary(output=logf)
                previous_model = model_path
            duration = max(0.1, time.perf_counter() - start)
            logf.write(f"\n>>> Termine en {duration:.1f}s: {waves} vague(s)\n")
    except Exception as error:
        with open(LOG_PATH, "a", encoding="utf-8") as logf:
            if STOP_EVENT.is_set():
                logf.write("\n>>> Entrainement arrete a la demande de l'utilisateur.\n")
            else:
                logf.write(f"\n>>> ERREUR: {error}\n")
    finally:
        with LOCK:
            CURRENT_PROC = None
            CURRENT_LABEL = "Inactif"

def _run_continuous_loop(workers, steps, waves, infinite):
    global CURRENT_PROC, CURRENT_LABEL
    completed = 0
    try:
        with open(LOG_PATH, "w", encoding="utf-8") as logf:
            mode = "continuously until Stop" if infinite else f"{waves} cycle(s)"
            logf.write(f">>> Boucle continue: {mode}\n\n")
            while infinite or completed < waves:
                if STOP_EVENT.is_set():
                    break
                champion = _verified_champion()
                model_name = next_omni_name()
                model_path = RUNS_DIR / model_name / f"{model_name}.zip"
                cmd = [
                    sys.executable, "tools/train_omni_sanity.py",
                    "--steps", str(steps), "--workers", str(workers),
                    "--model", str(model_path.relative_to(ROOT)),
                ]
                if champion is not None:
                    cmd.extend(["--resume", champion["model"]])
                cycle = completed + 1
                label = (
                    f"Cycle {cycle}: entrainement {model_name}"
                    if infinite else f"Cycle {cycle}/{waves}: entrainement {model_name}"
                )
                logf.write(f">>> {label}\n")
                if champion is not None:
                    logf.write(
                        f">>> Reprise du champion verifie: {champion['model']} "
                        f"(erreur={champion['tracking_error']:.6f})\n"
                    )
                else:
                    logf.write(">>> Aucun champion verifie; entrainement sans reprise.\n")
                logf.flush()
                wave_started = time.perf_counter()
                proc = subprocess.Popen(
                    cmd, cwd=ROOT, stdout=logf, stderr=subprocess.STDOUT, text=True
                )
                _set_process(proc, label)
                proc.wait()
                with LOCK:
                    if CURRENT_PROC is proc:
                        CURRENT_PROC = None
                if STOP_EVENT.is_set():
                    logf.write(">>> Entrainement interrompu par l'utilisateur.\n")
                    break
                if proc.returncode:
                    raise RuntimeError(
                        f"Training cycle {cycle} failed with code {proc.returncode}."
                    )

                training_duration = max(0.1, time.perf_counter() - wave_started)
                results = _run_judge(
                    model_path, f"Evaluation cycle {cycle}: {model_name}"
                )
                candidate = _summarize_judge(model_path, results)
                improved = (
                    champion is None
                    or candidate["tracking_error"] < champion["tracking_error"]
                )
                promoted = candidate["eligible"] and improved
                if promoted:
                    _promote_champion(model_path)
                    reason = "nouveau record verifie"
                elif not candidate["eligible"]:
                    reason = "rejete: terminated ou couple moyen >= 65%"
                else:
                    reason = "rejete: erreur de suivi non amelioree"

                completed += 1
                worst_line = (
                    f">>> Pire essai: {candidate['worst_trial']} "
                    f"(erreur={candidate['worst_trial_error']:.6f})\n"
                )
                status_line = (
                    f">>> Cycle {completed}: {model_name} | "
                    f"erreur={candidate['tracking_error']:.6f} | "
                    f"couple={candidate['mean_torque_pct']:.2f}% | "
                    f"terminated={candidate['terminated']} | "
                    f"{'PROMU' if promoted else 'NON PROMU'} ({reason})\n"
                )
                logf.write(status_line + worst_line)
                _append_cycle_history({
                    "ts": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "cycle": completed,
                    "model": model_name,
                    "tracking_error": candidate["tracking_error"],
                    "mean_torque_pct": candidate["mean_torque_pct"],
                    "terminated": candidate["terminated"],
                    "eligible": candidate["eligible"],
                    "promoted": promoted,
                    "worst_trial": candidate["worst_trial"],
                    "worst_trial_error": candidate["worst_trial_error"],
                    "reason": reason,
                })
                save_run_stat(
                    workers, steps, training_duration,
                    steps / training_duration, model_name,
                )
                _ranked_summary(output=logf)
                logf.flush()
            if STOP_EVENT.is_set():
                logf.write(f"\n>>> Boucle arretee apres {completed} cycle(s).\n")
            else:
                logf.write(f"\n>>> Boucle terminee apres {completed} cycle(s).\n")
    except Exception as error:
        with open(LOG_PATH, "a", encoding="utf-8") as logf:
            if STOP_EVENT.is_set():
                logf.write("\n>>> Boucle arretee a la demande de l'utilisateur.\n")
            else:
                logf.write(f"\n>>> ERREUR: {error}\n")
    finally:
        with LOCK:
            CURRENT_PROC = None
            CURRENT_LABEL = "Inactif"

def _evaluate_all_models():
    global CURRENT_PROC, CURRENT_LABEL
    try:
        with open(LOG_PATH, "w", encoding="utf-8") as logf:
            logf.write(">>> Evaluation de tous les modeles non evalues\n\n")
        with open(LOG_PATH, "a", encoding="utf-8") as logf:
            _ranked_summary(evaluate_missing=True, output=logf)
            logf.write("\n>>> Evaluation et classement termines.\n")
    except Exception as error:
        with open(LOG_PATH, "a", encoding="utf-8") as logf:
            logf.write(f"\n>>> ERREUR: {error}\n")
    finally:
        with LOCK:
            CURRENT_PROC = None
            CURRENT_LABEL = "Inactif"

def _run_background(label, cmd, meta=None):
    global CURRENT_PROC, CURRENT_LABEL
    t0 = time.perf_counter()
    try:
        with open(LOG_PATH, "w", encoding="utf-8") as logf:
            logf.write(f">>> Demarrage: {label}\n\n")
            logf.flush()
            proc = subprocess.Popen(cmd, cwd=ROOT, stdout=logf, stderr=subprocess.STDOUT, text=True)
            _set_process(proc, label)
            proc.wait()
        dt = max(0.1, time.perf_counter() - t0)
        with open(LOG_PATH, "a", encoding="utf-8") as logf:
            logf.write(f"\n>>> Termine en {dt:.1f}s (code={proc.returncode}): {label}\n")
        if meta and proc.returncode == 0 and meta.get("steps"):
            fps = meta["steps"] / dt
            save_run_stat(meta["workers"], meta["steps"], dt, fps, meta.get("model", "custom"))
            with open(LOG_PATH, "a", encoding="utf-8") as logf:
                logf.write(f">>> Vitesse moyenne mesuree: {fps:.1f} pas/sec ({meta['workers']} workers)\n")
    except Exception as error:
        with open(LOG_PATH, "a", encoding="utf-8") as logf:
            logf.write(f"\n>>> ERREUR: {error}\n")
    finally:
        with LOCK:
            CURRENT_PROC = None
            CURRENT_LABEL = "Inactif"

class Handler(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args): pass
    def do_GET(self):
        if self.path == "/":
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(HTML_PATH.read_bytes())
        elif self.path == "/api/status":
            with LOCK:
                st = CURRENT_LABEL
            log_txt = LOG_PATH.read_text(encoding="utf-8")[-12000:] if LOG_PATH.exists() else "Pret."
            steps = []
            rm_path = ROOT / "ROADMAP.json"
            if rm_path.exists():
                steps = json.loads(rm_path.read_text(encoding="utf-8")).get("steps", [])
            summary_path = RUNS_DIR / "omni_ranked_summary.txt"
            summary = summary_path.read_text(encoding="utf-8") if summary_path.exists() else ""
            payload = json.dumps({
                "status": st,
                "log": log_txt,
                "summary": summary,
                "steps": steps,
                "stats": load_stats()["runs"],
                "next_model": next_omni_name(),
                "champion": _champion_snapshot(),
                "cycle_history": _load_cycle_history(),
            }).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.end_headers()
            self.wfile.write(payload)
    def do_POST(self):
        global CURRENT_PROC, CURRENT_LABEL
        parsed = urllib.parse.urlparse(self.path)
        qs = urllib.parse.parse_qs(parsed.query)
        with LOCK:
            if parsed.path == "/api/stop":
                STOP_EVENT.set()
                if CURRENT_PROC:
                    CURRENT_PROC.terminate()
                    CURRENT_LABEL = "Arrete par utilisateur"
            elif CURRENT_PROC is None and CURRENT_LABEL == "Inactif" and parsed.path == "/api/train":
                w = max(1, min(16, int(qs.get("workers", ["10"])[0])))
                s = max(10000, int(qs.get("steps", ["3000000"])[0]))
                waves = max(1, int(qs.get("waves", ["3"])[0]))
                m = re.sub(r"[^a-zA-Z0-9_-]", "_", qs.get("model", ["omni_custom"])[0])
                STOP_EVENT.clear()
                CURRENT_LABEL = f"Demarrage entrainement ({waves} vague(s))"
                threading.Thread(
                    target=_run_training_waves,
                    args=(w, s, m, waves),
                    daemon=True,
                ).start()
            elif CURRENT_PROC is None and CURRENT_LABEL == "Inactif" and parsed.path == "/api/continuous":
                w = max(1, min(16, int(qs.get("workers", ["10"])[0])))
                s = max(10000, int(qs.get("steps", ["3000000"])[0]))
                waves = max(1, int(qs.get("waves", ["3"])[0]))
                infinite = qs.get("infinite", ["0"])[0] == "1"
                STOP_EVENT.clear()
                mode = "sans limite" if infinite else f"{waves} cycle(s)"
                CURRENT_LABEL = f"Demarrage boucle continue ({mode})"
                threading.Thread(
                    target=_run_continuous_loop,
                    args=(w, s, waves, infinite),
                    daemon=True,
                ).start()
            elif CURRENT_PROC is None and CURRENT_LABEL == "Inactif" and parsed.path == "/api/preset":
                name = qs.get("name", [""])[0]
                presets = {
                    "roadmap": ("Feuille de route IA", [sys.executable, "tools/autonomous_loop.py", "--run-all", "--max-tokens", "60000"]),
                    "daily": ("Sauvegarde Quotidienne", [sys.executable, "tools/daily_release.py"]),
                    "tests": ("Tests Unitaires", [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"]),
                }
                if name == "judge":
                    STOP_EVENT.clear()
                    CURRENT_LABEL = "Demarrage evaluation des modeles"
                    threading.Thread(target=_evaluate_all_models, daemon=True).start()
                elif name in presets:
                    STOP_EVENT.clear()
                    lbl, cmd = presets[name]
                    CURRENT_LABEL = f"Demarrage: {lbl}"
                    threading.Thread(target=_run_background, args=(lbl, cmd), daemon=True).start()
        self.send_response(200)
        self.end_headers()

if __name__ == "__main__":
    print(f"Poste de commande ouvert sur http://127.0.0.1:{PORT}")
    webbrowser.open(f"http://127.0.0.1:{PORT}")
    with socketserver.ThreadingTCPServer(("127.0.0.1", PORT), Handler) as httpd:
        httpd.serve_forever()
