"""Quản lý cụm container Firewall thật trên Docker + giao tiếp Load Balancer & Traffic Generator."""
from __future__ import annotations

import json
import subprocess
import threading
import time
import urllib.error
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

# Khớp chính xác 0.25 vCPU (profile fw_cnf_quarter), dùng chu kỳ CFS 10 ms để tránh jitter 75 ms của chu kỳ 100 ms.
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
    slot: int
    name: str
    ip: str = ""
    mode: str = "l4"
    state: str = "starting"      # starting | ready | draining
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

    def to_dict(self) -> dict:
        d = asdict(self)
        d["age_s"] = round(max(0.0, time.time() - self.created_at), 1)
        d["startup_s"] = round(self.ready_at - self.created_at, 2) if self.ready_at else None
        return d


class DockerFirewallController:
    """Bật/tắt các container Firewall thật (--cpu-quota 0.25 vCPU), đồng bộ LB và đọc metric thật."""

    def __init__(self, mode: str = "l4", init_delay_s: float = 2.0, fw_rules: int = 1200, max_containers: int = 10):
        self.mode = mode
        self.init_delay_s = float(init_delay_s)
        self.fw_rules = int(fw_rules)
        self.max_containers = int(max_containers)
        self._lock = threading.RLock()
        self._instances: dict[int, FirewallInstance] = {}
        self._next_slot = 1

    # ------------------------------------------------------------------ hạ tầng
    def check_docker(self) -> str:
        return _docker("info", "--format", "{{.ServerVersion}} ({{.NCPU}} CPUs)")

    def build_images(self) -> None:
        _docker("compose", "-f", str(COMPOSE_FILE), "--profile", "build-only", "build", timeout=600.0)

    def ensure_infra(self, rebuild: bool = False) -> None:
        self.check_docker()
        img_exists = bool(_docker("images", "-q", FW_IMAGE, check=False))
        if rebuild or not img_exists:
            self.build_images()
        _docker("compose", "-f", str(COMPOSE_FILE), "up", "-d", timeout=180.0)
        # Đợi LB và Traffic Gen sẵn sàng
        deadline = time.time() + 25.0
        while time.time() < deadline:
            try:
                _http_json(f"{LB_API}/healthz", timeout=1.0)
                _http_json(f"{GEN_API}/healthz", timeout=1.0)
                return
            except Exception:
                time.sleep(0.3)
        raise RuntimeError("Hạ tầng demo-lb / demo-gen chưa sẵn sàng sau 25 giây.")

    def down_all(self) -> None:
        self.cleanup_firewalls()
        _docker("compose", "-f", str(COMPOSE_FILE), "down", "--remove-orphans", check=False, timeout=60.0)

    def cleanup_firewalls(self) -> None:
        with self._lock:
            self._instances.clear()
            self._next_slot = 1
        ids = _docker("ps", "-aq", "--filter", "label=nfvscale.live=true", check=False)
        if ids:
            _docker("rm", "-f", *ids.split(), check=False, timeout=30.0)
        try:
            _http_json(f"{LB_API}/backends", {"backends": []}, timeout=2.0)
        except Exception:
            pass

    def set_mode(self, mode: str) -> None:
        if mode not in ("l4", "l7"):
            raise ValueError("mode phải là 'l4' hoặc 'l7'")
        if mode != self.mode:
            self.mode = mode
            self.cleanup_firewalls()

    # ------------------------------------------------------------------ trạng thái
    @property
    def instances(self) -> list[FirewallInstance]:
        with self._lock:
            return sorted(self._instances.values(), key=lambda x: x.slot)

    @property
    def ready_count(self) -> int:
        with self._lock:
            return sum(1 for x in self._instances.values() if x.state == "ready")

    @property
    def starting_count(self) -> int:
        with self._lock:
            return sum(1 for x in self._instances.values() if x.state == "starting")

    @property
    def total_count(self) -> int:
        with self._lock:
            return sum(1 for x in self._instances.values() if x.state in ("ready", "starting"))

    def pending_remaining_s(self) -> list[float]:
        now = time.time()
        est = max(1.0, self.init_delay_s + 1.0)
        with self._lock:
            return [max(0.1, est - (now - x.created_at)) for x in self._instances.values() if x.state == "starting"]

    # ------------------------------------------------------------------ co giãn container thật
    def _sync_lb(self) -> None:
        with self._lock:
            backends = [
                {"name": x.name, "ip": x.ip}
                for x in sorted(self._instances.values(), key=lambda i: i.slot)
                if x.state == "ready" and x.ip
            ]
        try:
            _http_json(f"{LB_API}/backends", {"backends": backends}, timeout=2.0)
        except Exception:
            pass

    def _spawn_one(self, inst: FirewallInstance) -> None:
        try:
            _docker(
                "run", "-d",
                "--name", inst.name,
                "--network", NETWORK_NAME,
                "--cpu-period", str(CPU_PERIOD_US),
                "--cpu-quota", str(CPU_QUOTA_US),
                "--memory", "128m",
                "--cap-add", "NET_ADMIN",
                "--label", "nfvscale.live=true",
                "--label", "nfvscale.role=firewall",
                "--label", f"nfvscale.mode={inst.mode}",
                "-e", f"FW_MODE={inst.mode}",
                "-e", f"FW_INIT_DELAY_S={self.init_delay_s:.2f}",
                "-e", f"FW_RULES={self.fw_rules}",
                FW_IMAGE,
                timeout=30.0,
            )
            ip = _docker(
                "inspect", "-f", "{{range .NetworkSettings.Networks}}{{.IPAddress}}{{end}}",
                inst.name,
                timeout=10.0,
            )
            with self._lock:
                if inst.slot not in self._instances:
                    # Bị hủy trong lúc đang khởi động
                    _docker("rm", "-f", inst.name, check=False, timeout=15.0)
                    return
                inst.ip = ip.strip()
        except Exception:
            with self._lock:
                self._instances.pop(inst.slot, None)
            _docker("rm", "-f", inst.name, check=False, timeout=15.0)
            return

        # Đợi container nạp xong luật firewall (/healthz -> 200)
        deadline = time.time() + max(20.0, self.init_delay_s + 15.0)
        q = urllib.parse.urlencode({"ip": inst.ip, "path": "/healthz"})
        while time.time() < deadline:
            with self._lock:
                if inst.slot not in self._instances or inst.state == "draining":
                    return
            try:
                res = _http_json(f"{LB_API}/probe?{q}", timeout=1.0)
                if res.get("ready"):
                    with self._lock:
                        if inst.slot in self._instances and inst.state == "starting":
                            inst.state = "ready"
                            inst.ready_at = time.time()
                            inst.fw_engine = str(res.get("fw_engine", "nftables"))
                            inst.rules_count = int(res.get("rules", self.fw_rules))
                    self._sync_lb()
                    return
            except Exception:
                pass
            time.sleep(0.25)

    def scale_to(self, target: int, wait_ready: bool = False) -> tuple[int, int]:
        """Điều chỉnh cụm firewall về đúng target container thật. Trả về (added, removed)."""
        want = max(1, min(int(target), self.max_containers))
        to_spawn: list[FirewallInstance] = []
        to_remove: list[FirewallInstance] = []

        with self._lock:
            active = [x for x in self._instances.values() if x.state in ("ready", "starting")]
            cur = len(active)
            if want > cur:
                for _ in range(want - cur):
                    slot = self._next_slot
                    self._next_slot += 1
                    inst = FirewallInstance(
                        slot=slot,
                        name=f"nfv-fw-{slot}",
                        mode=self.mode,
                        state="starting",
                        created_at=time.time(),
                        rules_count=self.fw_rules,
                    )
                    self._instances[slot] = inst
                    to_spawn.append(inst)
            elif want < cur:
                # Bớt các container đang starting trước (mới nhất trước), rồi mới bớt ready
                starting = sorted([x for x in active if x.state == "starting"], key=lambda x: x.slot, reverse=True)
                ready = sorted([x for x in active if x.state == "ready"], key=lambda x: x.slot, reverse=True)
                order = starting + ready
                for inst in order[:cur - want]:
                    inst.state = "draining"
                    self._instances.pop(inst.slot, None)
                    to_remove.append(inst)

        if to_remove:
            self._sync_lb()
            threading.Thread(target=self._remove_containers, args=(to_remove,), daemon=True).start()

        threads = []
        for inst in to_spawn:
            th = threading.Thread(target=self._spawn_one, args=(inst,), daemon=True)
            th.start()
            threads.append(th)

        if wait_ready and threads:
            for th in threads:
                th.join(timeout=max(25.0, self.init_delay_s + 15.0))
            self._sync_lb()

        return len(to_spawn), len(to_remove)

    def _remove_containers(self, items: list[FirewallInstance]) -> None:
        time.sleep(0.3)   # graceful drain ngắn sau khi đã rút khỏi LB
        names = [x.name for x in items]
        if names:
            _docker("rm", "-f", *names, check=False, timeout=20.0)

    # ------------------------------------------------------------------ đo metric thật
    def poll_metrics(self) -> list[dict]:
        """Đọc CPU/RAM thật từ `docker stats`, lưu lượng từ LB và counter kernel từ từng firewall."""
        insts = self.instances
        if not insts:
            return []

        # 1. Đọc docker stats một lần cho toàn bộ firewall đang chạy
        names = [x.name for x in insts]
        raw_stats = _docker(
            "stats", "--no-stream", "--format", "{{.Name}}\t{{.CPUPerc}}\t{{.MemUsage}}",
            *names,
            check=False,
            timeout=10.0,
        )
        cpu_map: dict[str, tuple[float, str]] = {}
        for line in raw_stats.splitlines():
            parts = line.split("\t")
            if len(parts) >= 3:
                try:
                    pct = float(parts[1].strip().rstrip("%"))
                except ValueError:
                    pct = 0.0
                cpu_map[parts[0].strip()] = (pct, parts[2].strip())

        # 2. Đọc thống kê từ LB
        lb_map: dict[str, dict] = {}
        try:
            st = _http_json(f"{LB_API}/stats", timeout=1.5)
            for b in st.get("backends", []):
                lb_map[b["name"]] = b
        except Exception:
            pass

        # 3. Đọc /metrics của từng firewall (kernel nftables/iptables packets, allowed, blocked)
        for inst in insts:
            if inst.name in cpu_map:
                pct, mem = cpu_map[inst.name]
                inst.cpu_pct_raw = round(pct, 2)
                # Chuẩn hóa về hạn mức 0.25 vCPU (25% của 1 core = 100% bận của container)
                inst.cpu_util = round(min(1.5, pct / (CPU_FRACTION * 100.0)), 4)
                inst.mem_usage = mem
            if inst.name in lb_map:
                b = lb_map[inst.name]
                inst.lb_forwarded = int(b["l4_sent"] if self.mode == "l4" else b["l7_req"])
            if inst.state == "ready" and inst.ip:
                try:
                    q = urllib.parse.urlencode({"ip": inst.ip, "path": "/metrics"})
                    m = _http_json(f"{LB_API}/probe?{q}", timeout=1.0)
                    inst.allowed = int(m.get("allowed", inst.allowed))
                    inst.blocked = int(m.get("blocked", inst.blocked))
                    inst.kernel_packets = int(m.get("kernel_packets", inst.kernel_packets))
                    inst.fw_engine = str(m.get("fw_engine", inst.fw_engine))
                    inst.rules_count = int(m.get("rules", inst.rules_count))
                except Exception:
                    pass

        return [x.to_dict() for x in self.instances]

    def reset_lb_stats(self) -> None:
        try:
            _http_json(f"{LB_API}/reset_stats", {}, timeout=1.5)
        except Exception:
            pass

    def run_traffic_step(
        self,
        rates: list[float],
        slice_s: float = 1.0,
        sla_ms: float = 6.0,
        max_drop: float = 0.001,
        timeout_ms: int = 250,
    ) -> dict:
        """Bơm lưu lượng thật trong 1 bước đồng thời lấy mẫu CPU container & số container sẵn sàng giữa bước."""
        stop_sample = threading.Event()
        ready_samples: list[int] = []
        cpu_samples: list[float] = []

        def sampler():
            # Đợi 0.4s cho lưu lượng ổn định rồi đo docker stats trong lúc đang chịu tải thật!
            time.sleep(min(0.5, slice_s * 0.5))
            while not stop_sample.is_set():
                ready_samples.append(self.ready_count)
                snap = self.poll_metrics()
                active_utils = [c["cpu_util"] for c in snap if c["state"] == "ready"]
                if active_utils:
                    cpu_samples.append(sum(active_utils) / len(active_utils))
                stop_sample.wait(1.0)

        th = threading.Thread(target=sampler, daemon=True)
        th.start()
        try:
            dur = len(rates) * slice_s
            res = _http_json(
                f"{GEN_API}/run_step",
                {
                    "mode": self.mode,
                    "rates": [float(r) for r in rates],
                    "slice_s": float(slice_s),
                    "timeout_ms": int(timeout_ms),
                    "sla_ms": float(sla_ms),
                    "max_drop": float(max_drop),
                },
                timeout=max(15.0, dur + 15.0),
            )
        finally:
            stop_sample.set()
            th.join(timeout=5.0)

        # Lấy snapshot cuối bước để UI có số liệu cập nhật nhất
        containers = self.poll_metrics()
        c_eff = (sum(ready_samples) / len(ready_samples)) if ready_samples else float(max(1, self.ready_count))
        mean_cpu_util = (sum(cpu_samples) / len(cpu_samples)) if cpu_samples else (
            sum(c["cpu_util"] for c in containers if c["state"] == "ready") / max(1, self.ready_count)
        )
        res["c_eff"] = round(c_eff, 2)
        res["cpu_util"] = round(mean_cpu_util, 4)
        res["containers"] = containers
        return res

    def run_attack_probe(self, count: int = 20) -> dict:
        res = _http_json(f"{GEN_API}/attack", {"mode": self.mode, "count": int(count)}, timeout=10.0)
        res["containers"] = self.poll_metrics()
        return res
