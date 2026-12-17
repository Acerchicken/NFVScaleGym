package main

import (
	"encoding/binary"
	"encoding/json"
	"io"
	"log"
	"net"
	"net/http"
	"os"
	"os/exec"
	"regexp"
	"runtime"
	"strconv"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

const (
	magicNormal uint32 = 0x4E465631 // "NFV1"
	magicAttack uint32 = 0x42414421 // "BAD!"
)

type aclRule struct {
	srcMask uint32
	srcNet  uint32
	dstMask uint32
	dstNet  uint32
	portLo  uint16
	portHi  uint16
	proto   uint8
	deny    bool
}

type fwStats struct {
	allowed atomic.Uint64
	blocked atomic.Uint64
	errors  atomic.Uint64
}

var (
	stats     fwStats
	l4Active  atomic.Bool
	startTime = time.Now()
	fwMode    = envOr("FW_MODE", "l4")
	fwEngine  = envOr("FW_KERNEL_ENGINE", "unknown")
	readyFile = envOr("FW_READY_FILE", "/tmp/fw_ready")
	ruleCount = envInt("FW_RULES", 1200)
)

func buildRules(n int) []aclRule {
	rules := make([]aclRule, n)
	for i := 0; i < n; i++ {
		// Realistic L3/L4 ACL table: block bogons/malicious subnets/ports before final allow.
		rules[i] = aclRule{
			srcMask: 0xFFFF0000,
			srcNet:  uint32(0xC6120000) + uint32((i%250)<<16), // 198.18.0.0/16 range
			dstMask: 0xFFFF0000,
			dstNet:  uint32(0xCB000000) + uint32((i%250)<<16),
			portLo:  uint16(10000 + (i % 5000)),
			portHi:  uint16(10010 + (i % 5000)),
			proto:   17,
			deny:    true,
		}
	}
	return rules
}

// inspectPacket evaluates real L3/L4 ACL rules + FNV-1a payload inspection + flow hash.
// Runs inside the container's 0.25 vCPU cgroup so CPU load scales proportionally with packet rate.
func inspectPacket(pkt []byte, rules []aclRule, flowTable []uint64) bool {
	if len(pkt) < 24 {
		return false
	}
	magic := binary.BigEndian.Uint32(pkt[16:20])
	if magic == magicAttack {
		return false
	}
	if magic != magicNormal {
		return false
	}
	srcIP := binary.BigEndian.Uint32(pkt[20:24])
	dstIP := uint32(0x0A000001)
	if len(pkt) >= 28 {
		dstIP = binary.BigEndian.Uint32(pkt[24:28])
	}
	dstPort := uint16(9000)
	if len(pkt) >= 30 {
		dstPort = binary.BigEndian.Uint16(pkt[28:30])
	}

	// Stateful flow table hash (FNV-1a over payload)
	var h uint64 = 14695981039346656037
	for _, b := range pkt {
		h ^= uint64(b)
		h *= 1099511628211
	}

	// Evaluate ACL rule table linearly (classic iptables/nftables chain cost)
	for i := range rules {
		r := &rules[i]
		if (srcIP&r.srcMask) == r.srcNet && (dstIP&r.dstMask) == r.dstNet &&
			dstPort >= r.portLo && dstPort <= r.portHi && r.proto == 17 {
			if r.deny {
				return false
			}
			break
		}
		// Keep rule evaluation work live against payload hash
		h ^= uint64(r.srcNet ^ srcIP)
		h *= 1099511628211
	}

	flowTable[h&uint64(len(flowTable)-1)] = h
	return true
}

func runL4Firewall() {
	listenAddr := envOr("FW_LISTEN", ":9000")
	backendAddr := envOr("BACKEND_ADDR", "demo-backend:9000")
	rcvBuf := envInt("FW_RCVBUF", 65536)

	rules := buildRules(ruleCount)
	flowTable := make([]uint64, 4096)

	pc, err := net.ListenPacket("udp", listenAddr)
	if err != nil {
		log.Fatalf("[fw_l4] listen %s failed: %v", listenAddr, err)
	}
	defer pc.Close()
	if uc, ok := pc.(*net.UDPConn); ok {
		_ = uc.SetReadBuffer(rcvBuf)
		_ = uc.SetWriteBuffer(512 * 1024)
	}

	var bconn *net.UDPConn
	for i := 0; i < 30; i++ {
		raddr, err := net.ResolveUDPAddr("udp", backendAddr)
		if err == nil {
			bconn, err = net.DialUDP("udp", nil, raddr)
			if err == nil {
				break
			}
		}
		time.Sleep(200 * time.Millisecond)
	}
	if bconn == nil {
		log.Fatalf("[fw_l4] cannot connect to backend %s", backendAddr)
	}
	defer bconn.Close()
	_ = bconn.SetReadBuffer(512 * 1024)
	_ = bconn.SetWriteBuffer(512 * 1024)

	var (
		lbMu   sync.RWMutex
		lbAddr net.Addr
	)

	// Relay echoed replies from backend back to LB immediately
	go func() {
		rbuf := make([]byte, 2048)
		for {
			n, err := bconn.Read(rbuf)
			if err != nil {
				continue
			}
			lbMu.RLock()
			dst := lbAddr
			lbMu.RUnlock()
			if dst != nil {
				_, _ = pc.WriteTo(rbuf[:n], dst)
			}
		}
	}()

	log.Printf("[fw_l4] active on %s -> %s (rules=%d, rcvbuf=%d, kernel=%s)",
		listenAddr, backendAddr, ruleCount, rcvBuf, fwEngine)
	l4Active.Store(true)

	buf := make([]byte, 2048)
	for {
		n, raddr, err := pc.ReadFrom(buf)
		if err != nil {
			stats.errors.Add(1)
			continue
		}
		lbMu.RLock()
		same := lbAddr != nil && lbAddr.String() == raddr.String()
		lbMu.RUnlock()
		if !same {
			lbMu.Lock()
			lbAddr = raddr
			lbMu.Unlock()
		}

		if !inspectPacket(buf[:n], rules, flowTable) {
			stats.blocked.Add(1)
			continue
		}
		if _, err := bconn.Write(buf[:n]); err != nil {
			stats.errors.Add(1)
			continue
		}
		stats.allowed.Add(1)
	}
}

var (
	reNftCounter = regexp.MustCompile(`packets\s+(\d+)\s+bytes\s+(\d+)`)
	reIptLine    = regexp.MustCompile(`^\s*(\d+)\s+(\d+)\s+ACCEPT\s+`)
)

func readKernelCounters() (uint64, uint64) {
	if fwEngine == "nftables" {
		out, err := exec.Command("nft", "list", "table", "inet", "nfv_fw").Output()
		if err == nil {
			var pkts, bytes uint64
			for _, m := range reNftCounter.FindAllStringSubmatch(string(out), -1) {
				p, _ := strconv.ParseUint(m[1], 10, 64)
				b, _ := strconv.ParseUint(m[2], 10, 64)
				pkts += p
				bytes += b
			}
			return pkts, bytes
		}
	}
	if fwEngine == "iptables" || fwEngine == "iptables-legacy" {
		cmdName := "iptables"
		if fwEngine == "iptables-legacy" {
			cmdName = "iptables-legacy"
		}
		out, err := exec.Command(cmdName, "-L", "INPUT", "-v", "-n", "-x").Output()
		if err == nil {
			var pkts, bytes uint64
			for _, line := range strings.Split(string(out), "\n") {
				if m := reIptLine.FindStringSubmatch(line); m != nil {
					p, _ := strconv.ParseUint(m[1], 10, 64)
					b, _ := strconv.ParseUint(m[2], 10, 64)
					pkts += p
					bytes += b
				}
			}
			return pkts, bytes
		}
	}
	return 0, 0
}

func readNginxStats() (uint64, uint64) {
	client := &http.Client{Timeout: 300 * time.Millisecond}
	resp, err := client.Get("http://127.0.0.1:8081/nginx_status")
	if err != nil {
		return 0, 0
	}
	defer resp.Body.Close()
	body, _ := io.ReadAll(resp.Body)
	lines := strings.Split(string(body), "\n")
	if len(lines) >= 3 {
		fields := strings.Fields(lines[2])
		if len(fields) >= 3 {
			reqs, _ := strconv.ParseUint(fields[2], 10, 64)
			return reqs, 0
		}
	}
	return 0, 0
}

func checkL7Ready() bool {
	client := &http.Client{Timeout: 300 * time.Millisecond}
	resp, err := client.Get("http://127.0.0.1:8081/nginx_health")
	if err != nil {
		return false
	}
	resp.Body.Close()
	return resp.StatusCode == 200
}

func readUintFile(path string) (uint64, bool) {
	b, err := os.ReadFile(path)
	if err != nil {
		return 0, false
	}
	v, err := strconv.ParseUint(strings.TrimSpace(string(b)), 10, 64)
	return v, err == nil
}

// cpuUsageNs returns the CPU time used by the whole container, from its own cgroup (v1 or v2).
// This costs one small file read, unlike `docker stats`, which needs about 2 s per call.
func cpuUsageNs() uint64 {
	if v, ok := readUintFile("/sys/fs/cgroup/cpuacct/cpuacct.usage"); ok {
		return v
	}
	b, err := os.ReadFile("/sys/fs/cgroup/cpu.stat")
	if err != nil {
		return 0
	}
	for _, line := range strings.Split(string(b), "\n") {
		if f := strings.Fields(line); len(f) == 2 && f[0] == "usage_usec" {
			v, _ := strconv.ParseUint(f[1], 10, 64)
			return v * 1000
		}
	}
	return 0
}

func memUsageBytes() uint64 {
	if v, ok := readUintFile("/sys/fs/cgroup/memory/memory.usage_in_bytes"); ok {
		return v
	}
	v, _ := readUintFile("/sys/fs/cgroup/memory.current")
	return v
}

func main() {
	runtime.GOMAXPROCS(1)
	metricsAddr := envOr("METRICS_ADDR", ":9100")

	if fwMode == "l4" {
		go runL4Firewall()
	}

	mux := http.NewServeMux()
	mux.HandleFunc("/healthz", func(w http.ResponseWriter, r *http.Request) {
		if _, err := os.Stat(readyFile); err != nil {
			w.WriteHeader(http.StatusServiceUnavailable)
			w.Write([]byte(`{"ready":false,"reason":"loading_firewall_rules"}`))
			return
		}
		if fwMode == "l4" && !l4Active.Load() {
			w.WriteHeader(http.StatusServiceUnavailable)
			w.Write([]byte(`{"ready":false,"reason":"l4_initializing"}`))
			return
		}
		if fwMode == "l7" && !checkL7Ready() {
			w.WriteHeader(http.StatusServiceUnavailable)
			w.Write([]byte(`{"ready":false,"reason":"nginx_starting"}`))
			return
		}
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(map[string]any{
			"ready":     true,
			"mode":      fwMode,
			"fw_engine": fwEngine,
			"rules":     ruleCount,
			"uptime_s":  time.Since(startTime).Seconds(),
			"allowed":   stats.allowed.Load(),
			"blocked":   stats.blocked.Load(),
			"cpu_ns":    cpuUsageNs(),
			"now_ns":    time.Now().UnixNano(),
			"mem_bytes": memUsageBytes(),
		})
	})

	// /metrics also runs `nft list`, so the controller only calls it outside the traffic window.
	mux.HandleFunc("/metrics", func(w http.ResponseWriter, r *http.Request) {
		kPkts, kBytes := readKernelCounters()
		allowed := stats.allowed.Load()
		blocked := stats.blocked.Load()
		if fwMode == "l7" {
			reqs, _ := readNginxStats()
			allowed = reqs
		}
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(map[string]any{
			"mode":           fwMode,
			"fw_engine":      fwEngine,
			"rules":          ruleCount,
			"allowed":        allowed,
			"blocked":        blocked,
			"errors":         stats.errors.Load(),
			"kernel_packets": kPkts,
			"kernel_bytes":   kBytes,
			"uptime_s":       time.Since(startTime).Seconds(),
		})
	})

	log.Printf("[fw] metrics/health on %s (mode=%s, engine=%s)", metricsAddr, fwMode, fwEngine)
	if err := http.ListenAndServe(metricsAddr, mux); err != nil {
		log.Fatalf("metrics server error: %v", err)
	}
}

func envOr(k, def string) string {
	if v := os.Getenv(k); v != "" {
		return v
	}
	return def
}

func envInt(k string, def int) int {
	if v := os.Getenv(k); v != "" {
		if n, err := strconv.Atoi(v); err == nil {
			return n
		}
	}
	return def
}
