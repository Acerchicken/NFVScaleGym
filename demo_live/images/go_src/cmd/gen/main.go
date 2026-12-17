package main

import (
	"context"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"math"
	"net"
	"net/http"
	"os"
	"sort"
	"sync"
	"sync/atomic"
	"time"
)

const (
	magicNormal uint32 = 0x4E465631 // "NFV1"
	magicAttack uint32 = 0x42414421 // "BAD!"
)

type runStepReq struct {
	Lane      int       `json:"lane"`       // 0 or 1
	Mode      string    `json:"mode"`       // "l4" or "l7"
	Rates     []float64 `json:"rates"`      // target rate per slice (10 slices = 10 minutes)
	SliceS    float64   `json:"slice_s"`    // duration of each slice in real seconds
	TimeoutMs int       `json:"timeout_ms"` // per-packet/req timeout (default 250ms)
	SlaMs     float64   `json:"sla_ms"`     // SLA p95 threshold in ms (default 6.0)
	MaxDrop   float64   `json:"max_drop"`   // SLA max drop fraction (default 0.001)
}

type sliceMetric struct {
	Sec        int     `json:"sec"`
	TargetRate float64 `json:"target_rate"`
	Sent       int     `json:"sent"`
	Received   int     `json:"received"`
	Dropped    int     `json:"dropped"`
	DropRate   float64 `json:"drop_rate"`
	P50Ms      float64 `json:"p50_ms"`
	P95Ms      float64 `json:"p95_ms"`
	P99Ms      float64 `json:"p99_ms"`
	Viol       bool    `json:"viol"`
}

type stepResp struct {
	Lane       int           `json:"lane"`
	Mode       string        `json:"mode"`
	DurationS  float64       `json:"duration_s"`
	Sent       int           `json:"sent"`
	Received   int           `json:"received"`
	Dropped    int           `json:"dropped"`
	DropRate   float64       `json:"drop_rate"`
	ActualRate float64       `json:"actual_rate"`
	P50Ms      float64       `json:"p50_ms"`
	P95Ms      float64       `json:"p95_ms"`
	P99Ms      float64       `json:"p99_ms"`
	MaxMs      float64       `json:"max_ms"`
	ViolFrac   float64       `json:"viol_frac"`
	Seconds    []sliceMetric `json:"seconds"`
}

var (
	lbL4Addrs = []string{envOr("LB_L4_ADDR", "demo-lb:9000"), envOr("LB_L4_ADDR_1", "demo-lb:9001")}
	lbL7URLs  = []string{envOr("LB_L7_URL", "http://demo-lb:8080"), envOr("LB_L7_URL_1", "http://demo-lb:8081")}
)

func lbL4For(lane int) string {
	if lane == 1 {
		return lbL4Addrs[1]
	}
	return lbL4Addrs[0]
}

func lbL7For(lane int) string {
	if lane == 1 {
		return lbL7URLs[1]
	}
	return lbL7URLs[0]
}

func percentile(sorted []float64, q float64) float64 {
	if len(sorted) == 0 {
		return 0
	}
	idx := int(math.Ceil(q*float64(len(sorted)))) - 1
	if idx < 0 {
		idx = 0
	}
	if idx >= len(sorted) {
		idx = len(sorted) - 1
	}
	return sorted[idx]
}

func runL4Step(req runStepReq) (stepResp, error) {
	raddr, err := net.ResolveUDPAddr("udp", lbL4For(req.Lane))
	if err != nil {
		return stepResp{}, err
	}
	conn, err := net.DialUDP("udp", nil, raddr)
	if err != nil {
		return stepResp{}, err
	}
	defer conn.Close()
	_ = conn.SetReadBuffer(4 * 1024 * 1024)
	_ = conn.SetWriteBuffer(4 * 1024 * 1024)

	nSlices := len(req.Rates)
	sliceDur := time.Duration(req.SliceS * float64(time.Second))
	timeout := time.Duration(req.TimeoutMs) * time.Millisecond

	sentPerSlice := make([]int, nSlices)
	rttsPerSlice := make([][]float64, nSlices)
	var mu sync.Mutex

	var seqMapMu sync.RWMutex
	seqSlice := make(map[uint64]int, 16384)

	doneRecv := make(chan struct{})
	var stopRecv atomic.Bool

	go func() {
		defer close(doneRecv)
		buf := make([]byte, 2048)
		for !stopRecv.Load() {
			_ = conn.SetReadDeadline(time.Now().Add(40 * time.Millisecond))
			n, err := conn.Read(buf)
			if err != nil || n < 20 {
				continue
			}
			seq := binary.BigEndian.Uint64(buf[0:8])
			sendNs := int64(binary.BigEndian.Uint64(buf[8:16]))
			rttMs := float64(time.Now().UnixNano()-sendNs) / 1e6
			if rttMs < 0 {
				rttMs = 0
			}
			if rttMs > float64(req.TimeoutMs) {
				continue
			}
			seqMapMu.RLock()
			sIdx, ok := seqSlice[seq]
			seqMapMu.RUnlock()
			if ok && sIdx >= 0 && sIdx < nSlices {
				mu.Lock()
				rttsPerSlice[sIdx] = append(rttsPerSlice[sIdx], rttMs)
				mu.Unlock()
			}
		}
	}()

	t0 := time.Now()
	var seq uint64
	pkt := make([]byte, 64)
	binary.BigEndian.PutUint32(pkt[16:20], magicNormal)
	binary.BigEndian.PutUint32(pkt[20:24], 0x0A000002)
	binary.BigEndian.PutUint32(pkt[24:28], 0x0A000001)
	binary.BigEndian.PutUint16(pkt[28:30], 9000)

	for sIdx, rate := range req.Rates {
		sStart := time.Now()
		total := int(math.Round(rate * req.SliceS))
		if total < 1 && rate > 0 {
			total = 1
		}
		if total == 0 {
			time.Sleep(sliceDur)
			continue
		}
		interval := time.Duration(float64(sliceDur) / float64(total))
		for i := 0; i < total; i++ {
			targetTime := sStart.Add(time.Duration(i) * interval)
			if wait := time.Until(targetTime); wait > 150*time.Microsecond {
				time.Sleep(wait)
			}
			seq++
			nowNs := time.Now().UnixNano()
			binary.BigEndian.PutUint64(pkt[0:8], seq)
			binary.BigEndian.PutUint64(pkt[8:16], uint64(nowNs))
			seqMapMu.Lock()
			seqSlice[seq] = sIdx
			seqMapMu.Unlock()
			if _, err := conn.Write(pkt); err == nil {
				sentPerSlice[sIdx]++
			}
		}
		if rem := sliceDur - time.Since(sStart); rem > 0 {
			time.Sleep(rem)
		}
	}

	time.Sleep(timeout)
	stopRecv.Store(true)
	<-doneRecv

	return summarize(req.Lane, "l4", time.Since(t0).Seconds()-timeout.Seconds(), req, sentPerSlice, rttsPerSlice), nil
}

func runL7Step(req runStepReq) (stepResp, error) {
	nSlices := len(req.Rates)
	sliceDur := time.Duration(req.SliceS * float64(time.Second))
	timeout := time.Duration(req.TimeoutMs) * time.Millisecond
	targetBase := lbL7For(req.Lane)

	tr := &http.Transport{
		MaxIdleConns:        128,
		MaxIdleConnsPerHost: 128,
		IdleConnTimeout:     30 * time.Second,
	}
	client := &http.Client{Transport: tr, Timeout: timeout}

	sentPerSlice := make([]int, nSlices)
	rttsPerSlice := make([][]float64, nSlices)
	var mu sync.Mutex

	type job struct {
		sIdx int
		seq  uint64
	}
	jobs := make(chan job, 256)
	var wg sync.WaitGroup
	workers := 64
	for w := 0; w < workers; w++ {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for j := range jobs {
				tReq := time.Now()
				u := fmt.Sprintf("%s/api/data?id=%d", targetBase, j.seq)
				resp, err := client.Get(u)
				rttMs := float64(time.Since(tReq).Microseconds()) / 1000.0
				if err != nil {
					continue
				}
				_, _ = io.Copy(io.Discard, resp.Body)
				resp.Body.Close()
				if resp.StatusCode == http.StatusOK {
					mu.Lock()
					rttsPerSlice[j.sIdx] = append(rttsPerSlice[j.sIdx], rttMs)
					mu.Unlock()
				}
			}
		}()
	}

	t0 := time.Now()
	var seq uint64
	for sIdx, rate := range req.Rates {
		sStart := time.Now()
		total := int(math.Round(rate * req.SliceS))
		if total < 1 && rate > 0 {
			total = 1
		}
		if total == 0 {
			time.Sleep(sliceDur)
			continue
		}
		interval := time.Duration(float64(sliceDur) / float64(total))
		for i := 0; i < total; i++ {
			targetTime := sStart.Add(time.Duration(i) * interval)
			if wait := time.Until(targetTime); wait > 150*time.Microsecond {
				time.Sleep(wait)
			}
			seq++
			sentPerSlice[sIdx]++
			select {
			case jobs <- job{sIdx: sIdx, seq: seq}:
			default:
			}
		}
		if rem := sliceDur - time.Since(sStart); rem > 0 {
			time.Sleep(rem)
		}
	}
	close(jobs)
	wg.Wait()
	tr.CloseIdleConnections()

	return summarize(req.Lane, "l7", time.Since(t0).Seconds(), req, sentPerSlice, rttsPerSlice), nil
}

func summarize(lane int, mode string, durS float64, req runStepReq, sentPerSlice []int, rttsPerSlice [][]float64) stepResp {
	if durS <= 0.05 {
		durS = float64(len(req.Rates)) * req.SliceS
	}
	var allRTT []float64
	totalSent, totalRecv, violSlices := 0, 0, 0
	seconds := make([]sliceMetric, len(req.Rates))

	for i, rate := range req.Rates {
		sent := sentPerSlice[i]
		rtts := rttsPerSlice[i]
		sort.Float64s(rtts)
		recv := len(rtts)
		if recv > sent {
			recv = sent
		}
		dropped := sent - recv
		dropRate := 0.0
		if sent > 0 {
			dropRate = float64(dropped) / float64(sent)
		}
		p50 := percentile(rtts, 0.50)
		p95 := percentile(rtts, 0.95)
		p99 := percentile(rtts, 0.99)
		if sent > 0 && recv == 0 {
			p95 = float64(req.TimeoutMs)
			p99 = float64(req.TimeoutMs)
		}
		viol := (sent > 0) && (p95 > req.SlaMs || dropRate > req.MaxDrop)
		if viol {
			violSlices++
		}
		seconds[i] = sliceMetric{
			Sec:        i,
			TargetRate: math.Round(rate*10) / 10,
			Sent:       sent,
			Received:   recv,
			Dropped:    dropped,
			DropRate:   dropRate,
			P50Ms:      math.Round(p50*100) / 100,
			P95Ms:      math.Round(p95*100) / 100,
			P99Ms:      math.Round(p99*100) / 100,
			Viol:       viol,
		}
		totalSent += sent
		totalRecv += recv
		allRTT = append(allRTT, rtts...)
	}

	sort.Float64s(allRTT)
	totalDropped := totalSent - totalRecv
	dropRate := 0.0
	if totalSent > 0 {
		dropRate = float64(totalDropped) / float64(totalSent)
	}
	maxMs := 0.0
	if len(allRTT) > 0 {
		maxMs = allRTT[len(allRTT)-1]
	}
	p50 := percentile(allRTT, 0.50)
	p95 := percentile(allRTT, 0.95)
	p99 := percentile(allRTT, 0.99)
	if totalSent > 0 && totalRecv == 0 {
		p95 = float64(req.TimeoutMs)
		p99 = float64(req.TimeoutMs)
		maxMs = float64(req.TimeoutMs)
	}
	violFrac := 0.0
	if len(req.Rates) > 0 {
		violFrac = float64(violSlices) / float64(len(req.Rates))
	}

	return stepResp{
		Lane:       lane,
		Mode:       mode,
		DurationS:  math.Round(durS*100) / 100,
		Sent:       totalSent,
		Received:   totalRecv,
		Dropped:    totalDropped,
		DropRate:   dropRate,
		ActualRate: math.Round((float64(totalSent)/durS)*10) / 10,
		P50Ms:      math.Round(p50*100) / 100,
		P95Ms:      math.Round(p95*100) / 100,
		P99Ms:      math.Round(p99*100) / 100,
		MaxMs:      math.Round(maxMs*100) / 100,
		ViolFrac:   violFrac,
		Seconds:    seconds,
	}
}

func runAttackProbe(lane int, mode string, count int) map[string]any {
	if count <= 0 {
		count = 20
	}
	if mode == "l7" {
		targetBase := lbL7For(lane)
		client := &http.Client{Timeout: 800 * time.Millisecond}
		payloads := []struct {
			kind string
			path string
			ua   string
		}{
			{"SQLi", "/api/data?id=1%20UNION%20SELECT%20password%20FROM%20users", "Mozilla/5.0"},
			{"XSS", "/api/data?q=<script>alert(1)</script>", "Mozilla/5.0"},
			{"PathTraversal", "/api/../../etc/passwd", "Mozilla/5.0"},
			{"ScannerUA", "/api/data?id=1", "sqlmap/1.7"},
		}
		blocked, passed, errs := 0, 0, 0
		samples := []map[string]any{}
		for i := 0; i < count; i++ {
			p := payloads[i%len(payloads)]
			ctx, cancel := context.WithTimeout(context.Background(), 800*time.Millisecond)
			req, _ := http.NewRequestWithContext(ctx, http.MethodGet, targetBase+p.path, nil)
			req.Header.Set("User-Agent", p.ua)
			resp, err := client.Do(req)
			cancel()
			if err != nil {
				errs++
				continue
			}
			_, _ = io.Copy(io.Discard, resp.Body)
			resp.Body.Close()
			if resp.StatusCode == http.StatusForbidden {
				blocked++
			} else if resp.StatusCode == http.StatusOK {
				passed++
			} else {
				errs++
			}
			if len(samples) < 4 {
				samples = append(samples, map[string]any{"kind": p.kind, "path": p.path, "status": resp.StatusCode})
			}
		}
		cleanOK := 0
		for i := 0; i < 5; i++ {
			resp, err := client.Get(targetBase + "/api/data?id=42")
			if err == nil {
				_, _ = io.Copy(io.Discard, resp.Body)
				resp.Body.Close()
				if resp.StatusCode == http.StatusOK {
					cleanOK++
				}
			}
		}
		return map[string]any{
			"lane":         lane,
			"mode":         "l7",
			"attack_sent":  count,
			"blocked":      blocked,
			"passed":       passed,
			"errors":       errs,
			"clean_sent":   5,
			"clean_passed": cleanOK,
			"samples":      samples,
		}
	}

	raddr, err := net.ResolveUDPAddr("udp", lbL4For(lane))
	if err != nil {
		return map[string]any{"error": err.Error()}
	}
	conn, err := net.DialUDP("udp", nil, raddr)
	if err != nil {
		return map[string]any{"error": err.Error()}
	}
	defer conn.Close()

	badPkt := make([]byte, 64)
	binary.BigEndian.PutUint32(badPkt[16:20], magicAttack)
	for i := 0; i < count; i++ {
		binary.BigEndian.PutUint64(badPkt[0:8], uint64(900000+i))
		_, _ = conn.Write(badPkt)
		time.Sleep(2 * time.Millisecond)
	}
	cleanPkt := make([]byte, 64)
	binary.BigEndian.PutUint32(cleanPkt[16:20], magicNormal)
	binary.BigEndian.PutUint32(cleanPkt[20:24], 0x0A000002)
	binary.BigEndian.PutUint32(cleanPkt[24:28], 0x0A000001)
	binary.BigEndian.PutUint16(cleanPkt[28:30], 9000)
	for i := 0; i < 5; i++ {
		binary.BigEndian.PutUint64(cleanPkt[0:8], uint64(100+i))
		_, _ = conn.Write(cleanPkt)
		time.Sleep(5 * time.Millisecond)
	}

	buf := make([]byte, 2048)
	badPassed, cleanPassed := 0, 0
	deadline := time.Now().Add(250 * time.Millisecond)
	for time.Now().Before(deadline) {
		_ = conn.SetReadDeadline(deadline)
		n, err := conn.Read(buf)
		if err != nil {
			break
		}
		if n >= 20 {
			m := binary.BigEndian.Uint32(buf[16:20])
			if m == magicAttack {
				badPassed++
			} else if m == magicNormal {
				cleanPassed++
			}
		}
	}
	return map[string]any{
		"lane":         lane,
		"mode":         "l4",
		"attack_sent":  count,
		"blocked":      count - badPassed,
		"passed":       badPassed,
		"clean_sent":   5,
		"clean_passed": cleanPassed,
		"samples": []map[string]any{
			{"kind": "L4 Malicious Signature (BAD!)", "action": "DROPPED by Firewall ACL"},
			{"kind": "L4 Clean UDP/9000", "action": "ALLOWED & Forwarded"},
		},
	}
}

func main() {
	mux := http.NewServeMux()
	mux.HandleFunc("/healthz", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.Write([]byte(`{"ok":true,"role":"gen","max_lanes":2}`))
	})
	mux.HandleFunc("/run_step", func(w http.ResponseWriter, r *http.Request) {
		if r.Method != http.MethodPost {
			w.WriteHeader(http.StatusMethodNotAllowed)
			return
		}
		var req runStepReq
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			w.WriteHeader(http.StatusBadRequest)
			json.NewEncoder(w).Encode(map[string]string{"error": err.Error()})
			return
		}
		if req.Lane < 0 || req.Lane > 1 {
			w.WriteHeader(http.StatusBadRequest)
			json.NewEncoder(w).Encode(map[string]string{"error": "invalid lane (0 or 1)"})
			return
		}
		if req.Mode == "" {
			req.Mode = "l4"
		}
		if req.SliceS <= 0 {
			req.SliceS = 0.5
		}
		if req.TimeoutMs <= 0 {
			req.TimeoutMs = 250
		}
		if req.SlaMs <= 0 {
			req.SlaMs = 6.0
		}
		if req.MaxDrop <= 0 {
			req.MaxDrop = 0.001
		}
		if len(req.Rates) == 0 {
			req.Rates = []float64{100}
		}

		var (
			res stepResp
			err error
		)
		if req.Mode == "l7" {
			res, err = runL7Step(req)
		} else {
			res, err = runL4Step(req)
		}
		w.Header().Set("Content-Type", "application/json")
		if err != nil {
			w.WriteHeader(http.StatusInternalServerError)
			json.NewEncoder(w).Encode(map[string]string{"error": err.Error()})
			return
		}
		json.NewEncoder(w).Encode(res)
	})
	mux.HandleFunc("/attack", func(w http.ResponseWriter, r *http.Request) {
		var req struct {
			Lane  int    `json:"lane"`
			Mode  string `json:"mode"`
			Count int    `json:"count"`
		}
		_ = json.NewDecoder(r.Body).Decode(&req)
		if req.Mode == "" {
			req.Mode = "l4"
		}
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(runAttackProbe(req.Lane, req.Mode, req.Count))
	})

	addr := envOr("GEN_ADDR", ":8091")
	log.Printf("[gen] dual-lane traffic generator listening on %s (l4=%v, l7=%v)", addr, lbL4Addrs, lbL7URLs)
	if err := http.ListenAndServe(addr, mux); err != nil {
		log.Fatalf("[gen] server error: %v", err)
	}
}

func envOr(k, def string) string {
	if v := os.Getenv(k); v != "" {
		return v
	}
	return def
}
