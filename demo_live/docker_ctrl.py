"""Quản lý 1 hoặc 2 cụm container Firewall chạy song song thật trên Docker + giao tiếp LB & Traffic Generator."""
from __future__ import annotations

import concurrent.futures
import json
import subprocess
import threading
import time
import urllib.parse
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path

DEMO_DIR = Path(__file__).resolve().parent
COMPOSE_FILE = DEMO_DIR / "docker-compose.yml"
NETWORK_NAME = "nfv-demo-live-net"
FW_IMAGE = "nfvscale-demo-fw:latest"
LB_API = "http://127.0.0.1:18090"
GEN_API = "http://127.0.0.1:18091"

MAX_LIVE_LANES = 2
INFRA_CONTAINERS = ("nfv-demo-backend", "nfv-demo-lb", "nfv-demo-gen")

# Khớp chính xác 0.25 vCPU (profile fw_cnf_quarter), chu kỳ CFS 10 ms để tránh jitter 75 ms.
CPU_PERIOD_US = 10000
CPU_QUOTA_US = 2500
CPU_FRACTION = CPU_QUOTA_US / CPU_PERIOD_US   # 0.25 vCPU


def _http_json(url: str, payload: dict | None = None, timeout: float = 5.0) -> dict:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _docker(*args: str, check: bool = True, timeout: float = 60.0) -> str:
    proc = subprocess.run(
        ["docker", *args],
        capture_output=True,
        text=True,
        timeout=timeout,
        encoding="utf-8",
        errors="replace",
    )
    if check and proc.returncode != 0:
        msg = (proc.stderr or proc.stdout).strip()
        raise RuntimeError(f"Lệnh docker {' '.join(args[:4])} lỗi: {msg}")
    return proc.stdout.strip()


@dataclass
class FirewallInstance:
    lane: int
    slot: int
    name: str
    ip: str = ""
    mode: str = "l4"
    state: str = "starting"      # starting | ready
    created_at: float = 0.0
    ready_at: float | None = None
    fw_engine: str = "loading"
    rules_count: int = 0
    cpu_pct_raw: float = 0.0     # % theo 1 vCPU của Docker (tối đa ~25% khi cap 0.25 vCPU)
    cpu_util: float = 0.0        # % theo hạn mức 0.25 vCPU (0.0 .. 1.0+)
    mem_usage: str = ""
    allowed: int = 0
    blocked: int = 0
    kernel_packets: int = 0
    lb_forwarded: int = 0
    cpu_ns: int = 0              # tổng thời gian CPU container đã dùng (đọc từ cgroup)
    cpu_at_ns: int = 0           # thời điểm đọc cpu_ns

    def to_dict(self) -> dict:
        d = asdict(self)
        d["age_s"] = round(max(0.0, time.time() - self.created_at), 1)
        d["startup_s"] = round(self.ready_at - self.created_at, 2) if self.ready_at else None
        return d


class DockerFirewallController:
    """Bật/tắt tối đa 2 cụm container Firewall song song thật (--cpu-quota 0.25 vCPU), đồng bộ LB và đo metric thật."""

    def __init__(self, mode: str = "l4", fw_rules: int = 1200, max_containers: int = 16):
        self.mode = mode
        self.fw_rules = int(fw_rules)
        self.max_containers = int(max_containers)   # giới hạn mỗi làn
        self.cpusets: dict[int, str] = {}           # lõi CPU riêng của từng làn, đặt trong ensure_infra
        self._lock = threading.RLock()
        self._lanes: dict[int, dict[int, FirewallInstance]] = {i: {} for i in range(MAX_LIVE_LANES)}
        self._next_slot: dict[int, int] = {i: 1 for i in range(MAX_LIVE_LANES)}

    # ------------------------------------------------------------------ hạ tầng
    def check_docker(self) -> str:
        return _docker("info", "--format", "{{.ServerVersion}} ({{.NCPU}} CPUs)")

    def build_images(self) -> None:
        # Build tuần tự từng image để tránh lỗi BuildKit concurrent snapshot trên Docker Desktop Windows
        for svc in ("demo-backend", "demo-lb", "demo-gen", "demo-fw-image"):
            _docker("compose", "-f", str(COMPOSE_FILE), "--profile", "build-only", "build", svc, timeout=600.0)

    def ensure_infra(self, rebuild: bool = False) -> None:
        self.check_docker()
        img_exists = bool(_docker("images", "-q", FW_IMAGE, check=False))
        if rebuild or not img_exists:
            self.build_images()
        _docker("compose", "-f", str(COMPOSE_FILE), "up", "-d", timeout=180.0)
        self._pin_cpus()
        deadline = time.time() + 25.0
        while time.time() < deadline:
            try:
                _http_json(f"{LB_API}/healthz", timeout=1.0)
                _http_json(f"{GEN_API}/healthz", timeout=1.0)
                return
            except Exception:
                time.sleep(0.3)
        raise RuntimeError("Hạ tầng demo-lb / demo-gen chưa sẵn sàng sau 25 giây.")

    def _pin_cpus(self) -> None:
        """Tách lõi CPU: 1/4 cho mỗi làn firewall, 1/2 cho bộ bơm tải + LB + backend, để hai làn ít làm nhiễu nhau."""
        n = int(_docker("info", "--format", "{{.NCPU}}"))
        if n < 8:
            return
        q = n // 4
        self.cpusets = {ln: f"{ln * q}-{(ln + 1) * q - 1}" for ln in range(MAX_LIVE_LANES)}
        _docker("update", "--cpuset-cpus", f"{2 * q}-{n - 1}", *INFRA_CONTAINERS)

    def down_all(self) -> None:
        self.cleanup_firewalls()
        _docker("compose", "-f", str(COMPOSE_FILE), "down", "--remove-orphans", check=False, timeout=60.0)

    def cleanup_firewalls(self, lane: int | None = None) -> None:
        lanes_to_clean = [lane] if lane is not None else list(range(MAX_LIVE_LANES))
        with self._lock:
            for ln in lanes_to_clean:
                self._lanes[ln].clear()
                self._next_slot[ln] = 1

        if lane is None:
            ids = _docker("ps", "-aq", "--filter", "label=nfvscale.live=true", check=False)
        else:
            ids = _docker(
                "ps", "-aq",
                "--filter", "label=nfvscale.live=true",
                "--filter", f"label=nfvscale.lane={lane}",
                check=False,
            )
        if ids:
            _docker("rm", "-f", *ids.split(), check=False, timeout=30.0)
        for ln in lanes_to_clean:
            try:
                _http_json(f"{LB_API}/backends", {"lane": ln, "backends": []}, timeout=2.0)
            except Exception:
                pass

    def set_mode(self, mode: str) -> None:
        if mode not in ("l4", "l7"):
            raise ValueError("mode phải là 'l4' hoặc 'l7'")
        if mode != self.mode:
            self.mode = mode
            self.cleanup_firewalls()

    # ------------------------------------------------------------------ trạng thái
    def instances(self, lane: int = 0) -> list[FirewallInstance]:
        with self._lock:
            return sorted(self._lanes[lane].values(), key=lambda x: x.slot)

    def ready_count(self, lane: int = 0) -> int:
        with self._lock:
            return sum(1 for x in self._lanes[lane].values() if x.state == "ready")

    def starting_count(self, lane: int = 0) -> int:
        with self._lock:
            return sum(1 for x in self._lanes[lane].values() if x.state == "starting")

    def total_count(self, lane: int = 0) -> int:
        with self._lock:
            return sum(1 for x in self._lanes[lane].values() if x.state in ("ready", "starting"))

    def pending_remaining_s(self, lane: int = 0) -> list[float]:
        """Giữa hai bước không còn container nào đang khởi động: chúng vào cụm ngay trong bước được bật."""
        return []

    # ------------------------------------------------------------------ co giãn container thật
    def _sync_lb(self, lane: int) -> None:
        with self._lock:
            backends = [
                {"name": x.name, "ip": x.ip}
                for x in sorted(self._lanes[lane].values(), key=lambda i: i.slot)
                if x.state == "ready" and x.ip
            ]
        try:
            _http_json(f"{LB_API}/backends", {"lane": lane, "backends": backends}, timeout=2.0)
        except Exception:
            pass

    def _cpuset_args(self, lane: int) -> list[str]:
        return ["--cpuset-cpus", self.cpusets[lane]] if self.cpusets else []

    def _spawn_one(self, inst: FirewallInstance) -> None:
        """Bật 1 container và đợi firewall bên trong trả lời. Container vẫn ở trạng thái `starting`, chưa nhận tải."""
        _docker(
            "run", "-d",
            "--name", inst.name,
            "--network", NETWORK_NAME,
            "--cpu-period", str(CPU_PERIOD_US),
            "--cpu-quota", str(CPU_QUOTA_US),
            *self._cpuset_args(inst.lane),
            "--memory", "128m",
            "--cap-add", "NET_ADMIN",
            "--label", "nfvscale.live=true",
            "--label", "nfvscale.role=firewall",
            "--label", f"nfvscale.lane={inst.lane}",
            "--label", f"nfvscale.mode={inst.mode}",
            "-e", f"FW_MODE={inst.mode}",
            "-e", "FW_INIT_DELAY_S=0",
            "-e", f"FW_RULES={self.fw_rules}",
            FW_IMAGE,
            timeout=30.0,
        )
        inst.ip = _docker(
            "inspect", "-f", "{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}", inst.name, timeout=10.0,
        ).strip()
        deadline = time.time() + 20.0
        while time.time() < deadline:
            if self._read_health(inst):
                inst.ready_at = time.time()
                return
            time.sleep(0.1)
        raise RuntimeError(f"Container {inst.name} không sẵn sàng sau 20 giây")

    def _activate(self, lane: int) -> None:
        """Đưa các container đang khởi động của làn vào load balancer."""
        with self._lock:
            waiting = [x for x in self._lanes[lane].values() if x.state == "starting"]
            for x in waiting:
                x.state = "ready"
        if waiting:
            self._sync_lb(lane)

    def scale_to(self, target: int, wait_ready: bool = False, lane: int = 0) -> tuple[int, int]:
        """Đưa cụm firewall của làn về đúng `target` container thật. Trả về (added, removed).

        Mọi lệnh docker run / docker rm chạy xong TRƯỚC khi hàm trả về, vì chúng làm nhiễu độ trễ của cả hai làn
        nếu chạy trong lúc bơm tải. Container mới ở trạng thái `starting` cho đến khi `run_parallel_traffic_step`
        đưa vào load balancer sau startup time; `wait_ready=True` thì đưa vào ngay.
        """
        want = max(1, min(int(target), self.max_containers))
        to_spawn: list[FirewallInstance] = []
        with self._lock:
            pool = self._lanes[lane]
            active = sorted((x for x in pool.values()), key=lambda x: (x.state != "starting", -x.slot))
            for _ in range(want - len(active)):
                slot = self._next_slot[lane]
                self._next_slot[lane] += 1
                inst = FirewallInstance(
                    lane=lane, slot=slot, name=f"nfv-fw-l{lane}-{slot}", mode=self.mode,
                    created_at=time.time(), rules_count=self.fw_rules,
                )
                pool[slot] = inst
                to_spawn.append(inst)
            to_remove = active[:max(0, len(active) - want)]
            for inst in to_remove:
                pool.pop(inst.slot)

        if to_remove:
            self._sync_lb(lane)
            time.sleep(0.3)      # chờ gói đang xử lý dở
            _docker("rm", "-f", *[x.name for x in to_remove], check=False, timeout=20.0)
        if to_spawn:
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(to_spawn)) as ex:
                futs = [(x, ex.submit(self._spawn_one, x)) for x in to_spawn]
            failed = [(x, f.exception()) for x, f in futs if f.exception()]
            if failed:
                with self._lock:
                    for x, _ in failed:
                        pool.pop(x.slot, None)
                _docker("rm", "-f", *[x.name for x, _ in failed], check=False, timeout=20.0)
                raise RuntimeError(f"Không bật được {len(failed)} container firewall: {failed[0][1]}")
        if wait_ready:
            self._activate(lane)
        return len(to_spawn), len(to_remove)

    # ------------------------------------------------------------------ đo metric thật
    def _probe(self, inst: FirewallInstance, path: str) -> dict:
        q = urllib.parse.urlencode({"ip": inst.ip, "path": path})
        return _http_json(f"{LB_API}/probe?{q}", timeout=1.5)

    def _read_health(self, inst: FirewallInstance) -> bool:
        """Đọc CPU/RAM từ cgroup và bộ đếm của firewall qua /healthz (vài ms, thay cho `docker stats` ~2 s)."""
        try:
            m = self._probe(inst, "/healthz")
        except Exception:
            return False
        if not m.get("ready"):
            return False
        inst.fw_engine = str(m["fw_engine"])
        inst.rules_count = int(m["rules"])
        inst.cpu_ns, inst.cpu_at_ns = int(m["cpu_ns"]), int(m["now_ns"])
        inst.mem_usage = f"{m['mem_bytes'] / 2**20:.1f}MiB / 128MiB"
        if inst.mode == "l4":
            inst.allowed, inst.blocked = int(m["allowed"]), int(m["blocked"])
        return True

    def _read_kernel(self, inst: FirewallInstance) -> None:
        """Đọc bộ đếm nftables. Lệnh `nft list` tốn CPU của container nên chỉ gọi ngoài lúc đo."""
        try:
            m = self._probe(inst, "/metrics")
        except Exception:
            return
        inst.allowed, inst.blocked = int(m["allowed"]), int(m["blocked"])
        inst.kernel_packets = int(m["kernel_packets"])

    def _set_cpu(self, inst: FirewallInstance, used_ns: float, window_s: float) -> None:
        cores = used_ns / 1e9 / max(1e-3, window_s)
        inst.cpu_pct_raw = round(100.0 * cores, 2)
        inst.cpu_util = round(min(1.5, cores / CPU_FRACTION), 4)

    def _each(self, fn, insts: list[FirewallInstance]) -> None:
        if insts:
            with concurrent.futures.ThreadPoolExecutor(max_workers=len(insts)) as ex:
                list(ex.map(fn, insts))

    def poll_metrics_all(self, kernel: bool = True) -> dict[int, list[dict]]:
        """Đọc bộ đếm thật của mọi container và LB. CPU giữ theo bước đo gần nhất."""
        insts = [x for ln in range(MAX_LIVE_LANES) for x in self.instances(ln)]
        if kernel:
            self._each(self._read_kernel, insts)
        try:
            lb = {b["name"]: b for b in _http_json(f"{LB_API}/stats", timeout=1.5)["backends"]}
        except Exception:
            lb = {}
        for inst in insts:
            if inst.name in lb:
                inst.lb_forwarded = int(lb[inst.name]["l4_sent" if self.mode == "l4" else "l7_req"])
        return {ln: [x.to_dict() for x in self.instances(ln)] for ln in range(MAX_LIVE_LANES)}

    def poll_metrics(self, lane: int = 0) -> list[dict]:
        return self.poll_metrics_all().get(lane, [])

    def reset_lb_stats(self) -> None:
        try:
            _http_json(f"{LB_API}/reset_stats", {}, timeout=1.5)
        except Exception:
            pass

    def run_parallel_traffic_step(
        self,
        active_lanes: list[int],
        rates: list[float],
        slice_s: float = 0.6,
        sla_ms: float = 6.0,
        max_drop: float = 0.001,
        timeout_ms: int = 250,
        startup_s: float = 0.0,
    ) -> dict[int, dict]:
        """Bơm lưu lượng thật SONG SONG vào các làn. Container đang khởi động nhận tải sau `startup_s` giây thật."""
        dur = len(rates) * slice_s
        insts = {ln: self.instances(ln) for ln in active_lanes}
        every = [x for v in insts.values() for x in v]
        late = {x.name for x in every if x.state == "starting"}
        self._each(self._read_health, every)
        before = {x.name: x.cpu_ns for x in every}

        def call_gen(ln: int) -> dict:
            return _http_json(
                f"{GEN_API}/run_step",
                {
                    "lane": int(ln),
                    "mode": self.mode,
                    "rates": [float(r) for r in rates],
                    "slice_s": float(slice_s),
                    "timeout_ms": int(timeout_ms),
                    "sla_ms": float(sla_ms),
                    "max_drop": float(max_drop),
                },
                timeout=dur + 15.0,
            )

        startup_s = min(max(0.0, startup_s), dur)
        gates = [threading.Timer(startup_s, self._activate, args=(ln,)) for ln in active_lanes]
        for g in gates:
            g.start()
        with concurrent.futures.ThreadPoolExecutor(max_workers=len(active_lanes)) as ex:
            results = dict(zip(active_lanes, ex.map(call_gen, active_lanes)))
        for g in gates:
            g.join()

        self._each(self._read_health, every)
        serving = {x.name: dur - (startup_s if x.name in late else 0.0) for x in every}
        for x in every:
            self._set_cpu(x, x.cpu_ns - before[x.name], serving[x.name])
        snap = self.poll_metrics_all()
        for ln in active_lanes:
            total_s = sum(serving[x.name] for x in insts[ln])
            used_ns = sum(x.cpu_ns - before[x.name] for x in insts[ln])
            results[ln]["c_eff"] = round(total_s / dur, 3)
            results[ln]["cpu_util"] = round(used_ns / 1e9 / max(1e-3, total_s * CPU_FRACTION), 4)
            results[ln]["containers"] = snap[ln]
        return results

    def run_traffic_step(
        self,
        rates: list[float],
        slice_s: float = 0.6,
        sla_ms: float = 6.0,
        max_drop: float = 0.001,
        timeout_ms: int = 250,
        lane: int = 0,
    ) -> dict:
        return self.run_parallel_traffic_step(
            active_lanes=[lane],
            rates=rates,
            slice_s=slice_s,
            sla_ms=sla_ms,
            max_drop=max_drop,
            timeout_ms=timeout_ms,
        )[lane]

    def run_attack_probe(self, count: int = 20, lane: int = 0) -> dict:
        res = _http_json(f"{GEN_API}/attack", {"lane": int(lane), "mode": self.mode, "count": int(count)}, timeout=10.0)
        res["containers"] = self.poll_metrics(lane)
        return res
