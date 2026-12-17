package main

import (
	"context"
	"encoding/json"
	"fmt"
	"io"
	"log"
	"net"
	"net/http"
	"net/http/httputil"
	"net/url"
	"os"
	"sync"
	"sync/atomic"
	"time"
)

type backendSpec struct {
	Name string `json:"name"`
	IP   string `json:"ip"`
}

type backendEntry struct {
	name      string
	ip        string
	udpConn   *net.UDPConn
	proxy     *httputil.ReverseProxy
	stopCh    chan struct{}
	closeOnce sync.Once

	l4Sent    atomic.Uint64
	l4Recv    atomic.Uint64
	l7Req     atomic.Uint64
	l7OK      atomic.Uint64
	l7Blocked atomic.Uint64
	l7Err     atomic.Uint64
}

func (b *backendEntry) close() {
	b.closeOnce.Do(func() {
		close(b.stopCh)
		if b.udpConn != nil {
			_ = b.udpConn.Close()
		}
	})
}

type loadBalancer struct {
	mu         sync.RWMutex
	backends   []*backendEntry
	byIP       map[string]*backendEntry
	rrL4       atomic.Uint64
	rrL7       atomic.Uint64
	udpFront   *net.UDPConn
	clientMu   sync.RWMutex
	lastClient *net.UDPAddr
}

func newLB() *loadBalancer {
	return &loadBalancer{
		byIP: make(map[string]*backendEntry),
	}
}

func (lb *loadBalancer) makeEntry(spec backendSpec) (*backendEntry, error) {
	raddr, err := net.ResolveUDPAddr("udp", net.JoinHostPort(spec.IP, "9000"))
	if err != nil {
		return nil, err
	}
	uconn, err := net.DialUDP("udp", nil, raddr)
	if err != nil {
		return nil, err
	}
	_ = uconn.SetReadBuffer(1024 * 1024)
	_ = uconn.SetWriteBuffer(1024 * 1024)

	targetURL, _ := url.Parse(fmt.Sprintf("http://%s:8080", spec.IP))
	tr := &http.Transport{
		DialContext: (&net.Dialer{
			Timeout:   400 * time.Millisecond,
			KeepAlive: 30 * time.Second,
		}).DialContext,
		MaxIdleConns:          128,
		MaxIdleConnsPerHost:   128,
		IdleConnTimeout:       60 * time.Second,
		ResponseHeaderTimeout: 500 * time.Millisecond,
	}
	b := &backendEntry{
		name:    spec.Name,
		ip:      spec.IP,
		udpConn: uconn,
		stopCh:  make(chan struct{}),
	}
	rp := httputil.NewSingleHostReverseProxy(targetURL)
	rp.Transport = tr
	rp.ModifyResponse = func(resp *http.Response) error {
		switch {
		case resp.StatusCode == http.StatusForbidden:
			b.l7Blocked.Add(1)
		case resp.StatusCode >= 200 && resp.StatusCode < 400:
			b.l7OK.Add(1)
		default:
			b.l7Err.Add(1)
		}
		return nil
	}
	rp.ErrorHandler = func(w http.ResponseWriter, r *http.Request, err error) {
		b.l7Err.Add(1)
		w.WriteHeader(http.StatusBadGateway)
	}
	b.proxy = rp

	// Start reply reader for this firewall's UDP socket
	go lb.readReplies(b)
	return b, nil
}

func (lb *loadBalancer) readReplies(b *backendEntry) {
	buf := make([]byte, 2048)
	for {
		n, err := b.udpConn.Read(buf)
		if err != nil {
			select {
			case <-b.stopCh:
				return
			default:
				continue
			}
		}
		b.l4Recv.Add(1)
		lb.clientMu.RLock()
		caddr := lb.lastClient
		lb.clientMu.RUnlock()
		if caddr != nil && lb.udpFront != nil {
			_, _ = lb.udpFront.WriteToUDP(buf[:n], caddr)
		}
	}
}

func (lb *loadBalancer) setBackends(specs []backendSpec) error {
	lb.mu.Lock()
	defer lb.mu.Unlock()

	want := make(map[string]backendSpec, len(specs))
	for _, s := range specs {
		want[s.IP] = s
	}

	// Keep existing backends that are still in the list; close removed ones asynchronously
	var toClose []*backendEntry
	for ip, entry := range lb.byIP {
		if _, ok := want[ip]; !ok {
			toClose = append(toClose, entry)
			delete(lb.byIP, ip)
		}
	}

	next := make([]*backendEntry, 0, len(specs))
	for _, s := range specs {
		if existing, ok := lb.byIP[s.IP]; ok {
			existing.name = s.Name
			next = append(next, existing)
			continue
		}
		entry, err := lb.makeEntry(s)
		if err != nil {
			log.Printf("[lb] failed adding backend %s (%s): %v", s.Name, s.IP, err)
			continue
		}
		lb.byIP[s.IP] = entry
		next = append(next, entry)
	}
	lb.backends = next

	if len(toClose) > 0 {
		go func(list []*backendEntry) {
			time.Sleep(250 * time.Millisecond) // graceful drain
			for _, e := range list {
				e.close()
			}
		}(toClose)
	}
	return nil
}

func (lb *loadBalancer) pickL4() *backendEntry {
	lb.mu.RLock()
	defer lb.mu.RUnlock()
	if len(lb.backends) == 0 {
		return nil
	}
	i := lb.rrL4.Add(1) - 1
	return lb.backends[i%uint64(len(lb.backends))]
}

func (lb *loadBalancer) pickL7() *backendEntry {
	lb.mu.RLock()
	defer lb.mu.RUnlock()
	if len(lb.backends) == 0 {
		return nil
	}
	i := lb.rrL7.Add(1) - 1
	return lb.backends[i%uint64(len(lb.backends))]
}

func (lb *loadBalancer) runUDPFront(addr string) {
	uaddr, err := net.ResolveUDPAddr("udp", addr)
	if err != nil {
		log.Fatalf("[lb] resolve %s: %v", addr, err)
	}
	conn, err := net.ListenUDP("udp", uaddr)
	if err != nil {
		log.Fatalf("[lb] listen udp %s: %v", addr, err)
	}
	_ = conn.SetReadBuffer(4 * 1024 * 1024)
	_ = conn.SetWriteBuffer(4 * 1024 * 1024)
	lb.udpFront = conn

	log.Printf("[lb] L4 UDP balancer listening on %s", addr)
	buf := make([]byte, 2048)
	for {
		n, caddr, err := conn.ReadFromUDP(buf)
		if err != nil {
			continue
		}
		lb.clientMu.RLock()
		same := lb.lastClient != nil && lb.lastClient.IP.Equal(caddr.IP) && lb.lastClient.Port == caddr.Port
		lb.clientMu.RUnlock()
		if !same {
			lb.clientMu.Lock()
			lb.lastClient = caddr
			lb.clientMu.Unlock()
		}

		b := lb.pickL4()
		if b == nil {
			continue
		}
		b.l4Sent.Add(1)
		_, _ = b.udpConn.Write(buf[:n])
	}
}

func (lb *loadBalancer) runHTTPFront(addr string) {
	srv := &http.Server{
		Addr: addr,
		Handler: http.HandlerFunc(func(w http.ResponseWriter, r *http.Request) {
			b := lb.pickL7()
			if b == nil {
				w.WriteHeader(http.StatusServiceUnavailable)
				w.Write([]byte(`{"error":"no_ready_firewalls"}`))
				return
			}
			b.l7Req.Add(1)
			b.proxy.ServeHTTP(w, r)
		}),
	}
	log.Printf("[lb] L7 HTTP balancer listening on %s", addr)
	if err := srv.ListenAndServe(); err != nil {
		log.Fatalf("[lb] http front error: %v", err)
	}
}

func (lb *loadBalancer) statsJSON() []map[string]any {
	lb.mu.RLock()
	defer lb.mu.RUnlock()
	out := make([]map[string]any, 0, len(lb.backends))
	for _, b := range lb.backends {
		out = append(out, map[string]any{
			"name":       b.name,
			"ip":         b.ip,
			"l4_sent":    b.l4Sent.Load(),
			"l4_recv":    b.l4Recv.Load(),
			"l7_req":     b.l7Req.Load(),
			"l7_ok":      b.l7OK.Load(),
			"l7_blocked": b.l7Blocked.Load(),
			"l7_err":     b.l7Err.Load(),
		})
	}
	return out
}

func main() {
	lb := newLB()
	go lb.runUDPFront(envOr("LB_UDP_ADDR", ":9000"))
	go lb.runHTTPFront(envOr("LB_HTTP_ADDR", ":8080"))

	probeClient := &http.Client{Timeout: 800 * time.Millisecond}

	mux := http.NewServeMux()
	mux.HandleFunc("/healthz", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.Write([]byte(`{"ok":true,"role":"lb"}`))
	})
	mux.HandleFunc("/backends", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		if r.Method == http.MethodGet {
			json.NewEncoder(w).Encode(map[string]any{"backends": lb.statsJSON()})
			return
		}
		if r.Method != http.MethodPost {
			w.WriteHeader(http.StatusMethodNotAllowed)
			return
		}
		var req struct {
			Backends []backendSpec `json:"backends"`
		}
		if err := json.NewDecoder(r.Body).Decode(&req); err != nil {
			w.WriteHeader(http.StatusBadRequest)
			json.NewEncoder(w).Encode(map[string]string{"error": err.Error()})
			return
		}
		if err := lb.setBackends(req.Backends); err != nil {
			w.WriteHeader(http.StatusInternalServerError)
			json.NewEncoder(w).Encode(map[string]string{"error": err.Error()})
			return
		}
		json.NewEncoder(w).Encode(map[string]any{"ok": true, "backends": lb.statsJSON()})
	})
	mux.HandleFunc("/stats", func(w http.ResponseWriter, r *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		json.NewEncoder(w).Encode(map[string]any{"backends": lb.statsJSON()})
	})
	mux.HandleFunc("/reset_stats", func(w http.ResponseWriter, r *http.Request) {
		lb.mu.RLock()
		for _, b := range lb.backends {
			b.l4Sent.Store(0)
			b.l4Recv.Store(0)
			b.l7Req.Store(0)
			b.l7OK.Store(0)
			b.l7Blocked.Store(0)
			b.l7Err.Store(0)
		}
		lb.mu.RUnlock()
		w.Header().Set("Content-Type", "application/json")
		w.Write([]byte(`{"ok":true}`))
	})
	// Proxy health/metrics checks to internal firewall container IPs for host orchestrator
	mux.HandleFunc("/probe", func(w http.ResponseWriter, r *http.Request) {
		ip := r.URL.Query().Get("ip")
		path := r.URL.Query().Get("path")
		if net.ParseIP(ip) == nil || (path != "/healthz" && path != "/metrics") {
			w.WriteHeader(http.StatusBadRequest)
			w.Write([]byte(`{"error":"invalid ip or path"}`))
			return
		}
		ctx, cancel := context.WithTimeout(r.Context(), 600*time.Millisecond)
		defer cancel()
		preq, _ := http.NewRequestWithContext(ctx, http.MethodGet, fmt.Sprintf("http://%s:9100%s", ip, path), nil)
		resp, err := probeClient.Do(preq)
		if err != nil {
			w.WriteHeader(http.StatusServiceUnavailable)
			json.NewEncoder(w).Encode(map[string]any{"ready": false, "error": err.Error()})
			return
		}
		defer resp.Body.Close()
		w.Header().Set("Content-Type", "application/json")
		w.WriteHeader(resp.StatusCode)
		_, _ = io.Copy(w, resp.Body)
	})

	ctrlAddr := envOr("LB_CTRL_ADDR", ":8090")
	log.Printf("[lb] control API listening on %s", ctrlAddr)
	if err := http.ListenAndServe(ctrlAddr, mux); err != nil {
		log.Fatalf("[lb] ctrl server error: %v", err)
	}
}

func envOr(k, def string) string {
	if v := os.Getenv(k); v != "" {
		return v
	}
	return def
}
