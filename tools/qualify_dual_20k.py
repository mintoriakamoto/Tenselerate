#!/usr/bin/env python3
"""Inspect two physical Voltas. With --run, qualify each independently via llama-server."""
import argparse
import ctypes as ct
import hashlib
import http.client
import json
import math
import os
from pathlib import Path
import re
import socket
import struct
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Dict, List
import uuid
import xml.etree.ElementTree as ET

BDFS = ("0000:01:00.0", "0000:05:00.0")
REVISION = "ee44ca773b9f9028e8d790837d92d225c5892c4f"
PROMPT, GENERATE, CONTEXT = 19936, 64, 20480


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def file_digest(path):
    with path.open("rb") as f:
        h = hashlib.sha256()
        for block in iter(lambda: f.read(4 << 20), b""):
            h.update(block)
        return h.hexdigest()


def bdf(value):
    match = re.fullmatch(r"(?:0000)?(0000:[0-9a-f]{2}:[0-9a-f]{2}\.[0-7])", value.lower())
    if match is None:
        raise ValueError("invalid PCI address")
    return match[1]


def quantity(node, key, unit):
    found = re.fullmatch(r"(\d+)\s*" + unit, node.findtext(key, "").strip())
    require(found, "missing or invalid " + key)
    return int(found[1])


def inspect_card(bus):
    path = Path("/sys/bus/pci/devices") / bus
    require(path.exists(), bus + " absent from sysfs")
    require((path / "vendor").read_text().strip() == "0x10de" and
            (path / "device").read_text().strip() == "0x1df4" and
            (path / "driver").resolve().name == "nvidia", "PCI device or driver mismatch")
    run = subprocess.run(["nvidia-smi", "-i", bus, "-q", "-x"], timeout=5, capture_output=True)
    require(run.returncode == 0, "NVML query failed")
    root = ET.fromstring(run.stdout)
    cards = root.findall("gpu")
    require(len(cards) == 1 and bdf(cards[0].findtext("pci/pci_bus_id", "")) == bus,
            "NVML PCI address mismatch")
    gpu = cards[0]
    uid = gpu.findtext("uuid", "")
    require(uid.startswith("GPU-") and str(uuid.UUID(uid[4:])) == uid[4:], "invalid GPU UUID")
    procs = gpu.find("processes")
    if procs is None or (procs.text or "").strip():
        raise ValueError("missing process telemetry")
    apps = [{"pid": int(p.findtext("pid", "")), "mib": quantity(p, "used_memory", "MiB")}
            for p in procs.findall("process_info") if "C" in p.findtext("type", "")]
    return dict(uuid=uid, driver=root.findtext("driver_version"), compute=apps,
                core_c=quantity(gpu, "temperature/gpu_temp", "C"),
                memory_c=quantity(gpu, "temperature/memory_temp", "C"),
                util=quantity(gpu, "utilization/gpu_util", "%"),
                recovery=gpu.findtext("gpu_recovery_action", "unreported"),
                sm_clock=gpu.findtext("clocks/sm_clock", "unreported"))


def fault_count(bus):
    try:
        journal = subprocess.run(["journalctl", "-k", "-b", "-q", "--no-pager", "-o", "cat"],
                                 capture_output=True, timeout=5)
        if journal.returncode or journal.stderr or not journal.stdout.strip():
            return None
        pattern = r"NVRM: Xid \(PCI:" + re.escape(bus[:-2]) + r"(?:\.0)?\)"
        return len(re.findall(pattern, journal.stdout.decode(errors="replace"), re.I))
    except (OSError, subprocess.TimeoutExpired):
        return None


def check_faults(result):
    initial = result["xids_at_start"]
    if initial is not None:
        current = fault_count(result["bdf"])
        result["current_boot_xids"] = current
        require(current is None or current <= initial, "new Xid on active GPU")


def guard(card, uid, pid=None, loaded=False):
    require(card["uuid"] == uid, "GPU identity changed")
    # Preserve more than 3 C margin below these cards' recorded 83/85 C limits.
    require(card["core_c"] < 80 and card["memory_c"] < 82, "insufficient thermal margin")
    require(card["recovery"].lower() in ("none", "n/a", "unreported"), "GPU recovery action required")
    require(0 <= card["util"] <= 100, "invalid utilization")
    if pid is None:
        require(not card["compute"], "another compute workload is active")
    elif loaded or card["compute"]:
        apps = card["compute"]
        require(len(apps) == 1 and apps[0]["pid"] == pid and (not loaded or apps[0]["mib"] > 0),
                "unexpected GPU process or missing server VRAM allocation")


def cuda_identity():
    # Called in an isolated process with exactly one GPU visible by full UUID.
    lib = ct.CDLL("libcuda.so.1")

    def call(name, *args):
        status = getattr(lib, name)(*args)
        require(status == 0, name + " failed with code " + str(status))

    call("cuInit", 0)
    count, dev, major, minor = (ct.c_int() for _ in range(4))
    call("cuDeviceGetCount", ct.byref(count))
    require(count.value == 1, "CUDA must enumerate exactly the isolated GPU")
    addr, uid = ct.create_string_buffer(32), ct.create_string_buffer(16)
    call("cuDeviceGet", ct.byref(dev), 0)
    call("cuDeviceGetPCIBusId", addr, len(addr), dev)
    call("cuDeviceGetUuid", uid, dev)
    call("cuDeviceComputeCapability", ct.byref(major), ct.byref(minor), dev)
    return dict(bdf=bdf(addr.value.decode()), uuid="GPU-" + str(uuid.UUID(bytes=uid.raw)),
                sm=10 * major.value + minor.value)


def request(sock, pid, route, payload=None):
    data = None if payload is None else json.dumps(payload, ensure_ascii=False).encode()
    conn = http.client.HTTPConnection("localhost")
    with socket.socket(socket.AF_UNIX) as client:
        client.settimeout(1800)
        client.connect(str(sock))
        peer = struct.unpack("3i", client.getsockopt(socket.SOL_SOCKET, socket.SO_PEERCRED, 12))
        require(peer[0] == pid, "unexpected server peer")
        conn.sock = client
        conn.request("GET" if data is None else "POST", route, data, {"Content-Type": "application/json"})
        response = conn.getresponse()
        if route == "/health" and response.status == 503:
            return None
        require(response.status == 200, route + " HTTP " + str(response.status))
        raw = response.read(8 << 20)
        require(len(raw) < 8 << 20, "oversized server response")
        return json.loads(raw)


def check_completion(reply):
    timing = reply["timings"]
    require(reply["stop"] is True and reply["stop_type"] == "limit" and reply["truncated"] is False,
            "generation incomplete or truncated")
    counts = [reply["tokens_evaluated"], reply["tokens_predicted"], timing["prompt_n"],
              timing["predicted_n"], timing["cache_n"]]
    require(all(type(v) is int for v in counts) and counts == [PROMPT, GENERATE, PROMPT, GENERATE, 0],
            "expected 19,936 uncached prompt tokens and 64 generated tokens")
    output = reply["tokens"]
    require(isinstance(output, list) and len(output) == GENERATE and
            all(type(x) is int and x >= 0 for x in output), "missing generated token IDs")
    times = {key: timing[key] for key in ("prompt_ms", "predicted_ms")}
    require(all(math.isfinite(v) and v > 0 for v in times.values()), "invalid timings")
    return dict(prompt=counts[0], generated=counts[1], total=sum(counts[:2]), cache_n=0,
                output_sha256=digest(json.dumps(output).encode()), **times)


def check_model_files(logs):
    # The loader can follow additional GGUFs even when only one path was supplied.
    # The recorded model digest covers the single file provided to this tool.
    require(not re.search(r"\badditional [1-9]\d* GGUFs metadata loaded\.", logs),
            "additional GGUF files loaded outside the model digest")


def do_work(proc, sock, log, args, result, computing, cancel):
    def ask(route, data=None):
        return request(sock, proc.pid, route, data)

    while not cancel.wait(0.2):
        if sock.exists():
            try:
                if (ask("/health") or {}).get("status") == "ok":
                    break
            except ConnectionRefusedError:
                pass
    require(not cancel.is_set(), "server startup cancelled")
    props = ask("/props")
    build = props["build_info"]
    commit = re.fullmatch(r"b[0-9]+-([a-f0-9]{7,40})", build)
    require(re.fullmatch("[a-f0-9]{40}", args.revision) and commit and args.revision.startswith(commit[1]),
            "server build_info does not identify the requested revision")
    require(props["total_slots"] == 1 and props["default_generation_settings"]["n_ctx"] >= CONTEXT
            and Path(props["model_path"]).resolve() == args.model, "unexpected model or context")
    logs = log.read_text(errors="replace")
    check_model_files(logs)
    layers = re.findall(r"offloaded (\d+)/(\d+) layers to GPU", logs)
    memory = re.findall(r"\bCUDA0\s+model buffer size\s*=\s*([0-9.]+) MiB", logs)
    require(re.search(r"found 1 CUDA devices?\b", logs) and
            re.search(r"Device 0: .*compute capability 7\.0\b", logs), "no isolated SM70 CUDA backend")
    require(len(layers) == 1 and layers[0][0] == layers[0][1] and int(layers[0][0]) > 0 and
            memory and sum(map(float, memory)) > 0, "full model-layer offload not confirmed")
    result.update(build=build, layers=int(layers[0][0]), cuda_model_mib=sum(map(float, memory)))
    tokens = ask("/tokenize", {"content": args.text, "add_special": True, "parse_special": False})["tokens"]
    require(isinstance(tokens, list) and len(tokens) >= PROMPT and
            all(type(t) is int and t >= 0 for t in tokens), "insufficient real text or invalid token IDs")
    prompt = tokens[:PROMPT]
    blocks = [tuple(prompt[i:i + 256]) for i in range(0, PROMPT - 255, 256)]
    require(len(blocks) == len(set(blocks)), "repeated document blocks")
    result.update(prompt_sha256=digest(json.dumps(prompt).encode()), document_tokens=len(tokens))
    guard(inspect_card(result["bdf"]), result["initial"]["uuid"], proc.pid, True)
    computing.set()
    try:
        reply = ask("/completion", dict(prompt=prompt, n_predict=GENERATE, return_tokens=True,
                    cache_prompt=False, ignore_eos=True, stream=False, temperature=0, seed=17))
    finally:
        computing.clear()
    result.update(check_completion(reply))


def launch(args, result, env, folder):
    sock, log = folder / "server.sock", folder / "server.log"
    # Backend INFO maps to trace level 4. Set it before parsing --device,
    # which can initialize CUDA and emit the device inventory immediately.
    command = [str(args.server), "--verbosity", "4", "-m", str(args.model),
               "--host", str(sock), "--parallel", "1",
               "--ctx-size", str(CONTEXT), "--no-context-shift", "--cache-ram", "0",
               "--no-warmup", "--no-webui", "--log-colors", "off", "--fit", "off",
               "--device", "CUDA0", "--split-mode", "none", "--gpu-layers", "all"]
    computing, cancel = threading.Event(), threading.Event()
    errors = []

    def work():
        try:
            do_work(proc, sock, log, args, result, computing, cancel)
        except Exception as exc:
            errors.append(exc)

    with log.open("wb") as output:
        proc = subprocess.Popen(command, env=env, stdout=output, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, cwd=folder)
        result.update(pid=proc.pid, samples=0, busy_samples=0, peak_util=0, peak_vram_mib=0,
                      peak_core_c=0, peak_memory_c=0)
        worker = threading.Thread(target=work, daemon=True)
        try:
            deadline = time.monotonic() + 1800
            next_fault_check = time.monotonic() + 10
            worker.start()
            while worker.is_alive():
                require(proc.poll() is None, "server exited before completion")
                require(time.monotonic() < deadline, "server deadline exceeded")
                active = computing.is_set()
                card = inspect_card(result["bdf"])
                guard(card, env["CUDA_VISIBLE_DEVICES"], proc.pid, active)
                result["peak_core_c"] = max(result["peak_core_c"], card["core_c"])
                result["peak_memory_c"] = max(result["peak_memory_c"], card["memory_c"])
                if active and computing.is_set():
                    result["samples"] += 1
                    result["busy_samples"] += int(card["util"] > 0)
                    result["peak_util"] = max(result["peak_util"], card["util"])
                    result["peak_vram_mib"] = max(result["peak_vram_mib"], card["compute"][0]["mib"])
                if time.monotonic() > next_fault_check:
                    check_faults(result)
                    next_fault_check = time.monotonic() + 10
                worker.join(0.5)
            if errors:
                raise errors[0]
            require(result["busy_samples"] and result.get("total") == 20000,
                    "no observed in-request CUDA activity or incomplete response")
            require(proc.poll() is None, "server exited abnormally")
        finally:
            cancel.set()
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=5)
            worker.join(2)
            result["log_sha256"] = file_digest(log)


def qualify(args, result):
    bus = result["bdf"]
    card = result["initial"] = inspect_card(bus)
    result["xids_at_start"] = fault_count(bus)
    result["advisories"] = []
    if result["xids_at_start"] is None:
        result["advisories"].append("kernel log unavailable")
    elif result["xids_at_start"]:
        result["advisories"].append("earlier Xid events in this boot")
    if not (card["driver"] or "").startswith("580."):
        result["advisories"].append("driver differs from prior R580 installation")
    if not args.run:
        result["status"] = "INVENTORY_ONLY"
        return
    guard(card, card["uuid"])
    env = {k: v for k, v in os.environ.items() if not k.startswith(("LLAMA_", "GGML_"))}
    env.update(CUDA_VISIBLE_DEVICES=card["uuid"], CUDA_DEVICE_ORDER="PCI_BUS_ID")
    check = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--cuda-identity"],
                           capture_output=True, timeout=30, env=env)
    require(check.returncode == 0, "isolated cuInit or device query failed")
    result["cuda"] = json.loads(check.stdout)
    require(result["cuda"] == dict(bdf=bus, uuid=card["uuid"], sm=70), "CUDA identity mismatch")
    require(args.server and args.model and args.document, "--server, --model and --document required")
    if not hasattr(args, "hashes"):
        args.server = args.server.resolve(strict=True)
        args.model = args.model.resolve(strict=True)
        require(args.document.stat().st_size <= 2 << 20, "document larger than 2 MiB")
        raw = args.document.read_bytes()
        args.text = raw.decode()
        require(args.text.strip(), "empty document")
        with args.model.open("rb") as model:
            require(model.read(4) == b"GGUF", "expected a single GGUF")
        args.hashes = dict(server=file_digest(args.server), model=file_digest(args.model), document=digest(raw))
    require(args.hashes["server"] == file_digest(args.server) and
            args.hashes["model"] == file_digest(args.model), "server or model changed between runs")
    result["sha256"] = args.hashes
    guard(inspect_card(bus), card["uuid"])
    with tempfile.TemporaryDirectory(prefix="llama-20k-") as tmp:
        launch(args, result, env, Path(tmp))
    check_faults(result)
    final = result["final"] = inspect_card(bus)
    guard(final, card["uuid"])
    result["status"] = "PASS"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", action="store_true", help="start real inference after device checks")
    parser.add_argument("--server", type=Path)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--document", type=Path)
    parser.add_argument("--revision", default=REVISION)
    parser.add_argument("--bdf", choices=BDFS, help="select one card instead of both")
    args = parser.parse_args()
    args.text = None
    rows: List[Dict[str, Any]] = []
    report: Dict[str, Any] = dict(status="BLOCKED", revision=args.revision, context=CONTEXT, cards=rows)
    for bus in ([args.bdf] if args.bdf else BDFS):
        row: Dict[str, Any] = dict(bdf=bus, status="BLOCKED")
        rows.append(row)
        try:
            qualify(args, row)
        except Exception as exc:
            row.update(status="FAILED" if "pid" in row else "BLOCKED", reason=str(exc)[:256])
    if all(row["status"] == "INVENTORY_ONLY" for row in rows):
        report["status"] = "INVENTORY_ONLY"
    if all(row["status"] == "PASS" for row in rows):
        if len(rows) == 1:
            report["status"] = "SINGLE_PASS"
        elif (rows[0]["initial"]["uuid"] != rows[1]["initial"]["uuid"] and
              rows[0]["prompt_sha256"] == rows[1]["prompt_sha256"] and
              rows[0]["build"] == rows[1]["build"]):
            report["status"] = "BOTH_SEQUENTIAL_PASS"
            report["generated_token_ids_equal"] = rows[0]["output_sha256"] == rows[1]["output_sha256"]
        else:
            report["status"] = "IDENTITY_OR_INPUT_MISMATCH"
    elif any(row["status"] == "PASS" for row in rows):
        report["status"] = "PARTIAL"
    print(json.dumps(report, indent=2))
    return 0 if report["status"] in ("BOTH_SEQUENTIAL_PASS", "SINGLE_PASS", "INVENTORY_ONLY") else 2


if __name__ == "__main__":
    if sys.argv[1:] == ["--cuda-identity"]:
        print(json.dumps(cuda_identity()))
    else:
        sys.exit(main())
